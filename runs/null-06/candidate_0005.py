"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features are added to the raw SHIPS-style predictors (intensity
trend, distance below potential intensity, shear components, inner-core convection),
then a bagged HistGradientBoosting classifier (native NaN handling) and a regularized
logistic regression on median-imputed, standardized inputs are combined by a logistic
stacker fitted on out-of-fold predictions (folds grouped by basin and 10-day season
bin so consecutive fixes of one storm stay together), which learns both the blend
weight and the calibration. A third base model is a spline-based additive logistic
model (a GAM) on a compact set of SHIPS-RII-style predictors, which captures smooth
nonlinear responses such as the distance below potential intensity that the linear
model misses, while being far smoother than the trees.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    mpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    doy = _col(x, names, "day_of_year")
    extra = [
        v0 - v6,
        v0 - v12,
        mpi - v0,
        (mpi - v0) / np.maximum(mpi, 1.0),
        shdc * np.sin(sddc),
        shdc * np.cos(sddc),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        _col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03"),
        _col(x, names, "IRM1_p09") - _col(x, names, "IRM3_p09"),
        _col(x, names, "NSST_h+000") - _col(x, names, "XNST_h+000"),
        np.log1p(np.maximum(_col(x, names, "distance_to_land_km"), 0.0)),
    ]
    return np.column_stack([x] + extra)


def _booster(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _linear():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


_RII = (
    "SHDC_h+000", "SHRD_h+000", "D200_h+000", "RHLO_h+000", "RHMD_h+000",
    "IRM1_p03", "IRM1_p08", "IRM1_p02", "IRM1_p13", "PW01_h+000", "NOHC_h+000",
    "NSST_h+000", "EPOS_h+000", "Z850_h+000", "TWAC_h+000", "init_lat",
    "distance_to_land_km", "init_intensity_kt",
)


def _rii(x, feature_names):
    """Compact SHIPS-RII-style predictor set for the additive model."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    cols = [_col(x, names, n) for n in _RII]
    cols += [
        v0 - _col(x, names, "intensity_12h_before_kt"),
        _col(x, names, "VMPI_h+000") - v0,
        np.log1p(np.maximum(_col(x, names, "distance_to_land_km"), 0.0)),
        _col(x, names, "basin_is_al"),
    ]
    return np.column_stack(cols)


def _gam():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        LogisticRegression(C=0.05, max_iter=3000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_inputs(p_gb, p_lr, p_gam):
    return np.column_stack([_logit(p_gb), _logit(p_lr), _logit(p_gam)])


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    names = list(feature_names)
    finite = np.isfinite(X).any(axis=0)
    R = _rii(fit_x, feature_names)
    rfin = np.isfinite(R).any(axis=0)

    doy = np.nan_to_num(_col(fit_x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(fit_x, names, "basin_is_al"), nan=-1.0)
    groups = (basin + 1) * 1000 + np.floor(doy / 10.0)
    stacker = None
    n_groups = len(np.unique(groups))
    if n_groups >= 5 and 0 < y.sum() < len(y):
        oof = np.zeros((len(y), 3))
        ok = True
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                ok = False
                break
            gb = _booster(0).fit(X[tr], y[tr])
            lr = _linear().fit(X[tr][:, finite], y[tr])
            oof[te, 0] = gb.predict_proba(X[te])[:, 1]
            oof[te, 1] = lr.predict_proba(X[te][:, finite])[:, 1]
            gam = _gam().fit(R[tr][:, rfin], y[tr])
            oof[te, 2] = gam.predict_proba(R[te][:, rfin])[:, 1]
        if ok and len(np.unique(y)) == 2:
            stacker = LogisticRegression(C=1.0, max_iter=1000)
            stacker.fit(_stack_inputs(oof[:, 0], oof[:, 1], oof[:, 2]), y)

    boosters = [_booster(seed).fit(X, y) for seed in range(5)]
    linear = _linear().fit(X[:, finite], y)
    gam = _gam().fit(R[:, rfin], y)
    return {"boosters": boosters, "linear": linear, "finite": finite,
            "gam": gam, "rfin": rfin,
            "stacker": stacker, "prior": float(np.mean(y))}


def predict(model, x, feature_names):
    X = _features(x, feature_names)
    p_gb = np.mean([b.predict_proba(X)[:, 1] for b in model["boosters"]], axis=0)
    p_lr = model["linear"].predict_proba(X[:, model["finite"]])[:, 1]
    R = _rii(x, feature_names)
    p_gam = model["gam"].predict_proba(R[:, model["rfin"]])[:, 1]
    if model.get("stacker") is not None:
        p = model["stacker"].predict_proba(_stack_inputs(p_gb, p_lr, p_gam))[:, 1]
    else:
        p = 0.6 * p_gb + 0.4 * p_lr
    p = np.where(np.isfinite(p), p, model["prior"])
    return np.clip(p, 0.001, 0.999)
