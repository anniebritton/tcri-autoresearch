"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features are added to the raw SHIPS-style predictors (intensity
trend, distance below potential intensity, shear components, inner-core convection,
shear-throttled and ocean-heat-limited intensification headroom, IR eye contrast, and a
sign-fixed composite of clipped z-scores of the classic SHIPS-RII predictors),
then a bagged HistGradientBoosting classifier (native NaN handling) and a regularized
additive logistic regression (all median-imputed inputs linearly, plus cubic-spline
bases on the leading SHIPS-RII predictors so non-monotonic effects such as the
intensity and potential-intensity humps are representable) are combined by a logistic
stacker fitted on out-of-fold predictions (folds grouped by basin and 10-day season
bin so consecutive fixes of one storm stay together), which learns both the blend
weight and the calibration.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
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


# Classic SHIPS-RII predictors with the sign of their effect on rapid-intensification
# odds; their clipped z-scores are averaged into one composite score.
_RII_TERMS = (
    ("dv12", 1.0), ("pot", 1.0), ("SHDC_h+000", -1.0), ("D200_h+000", 1.0),
    ("RHLO_h+000", 1.0), ("IRM1_p03", -1.0), ("IRM1_p08", 1.0), ("NOHC_h+000", 1.0),
    ("PW19_h+000", -1.0), ("eye_contrast", 1.0),
)


def _rii_stats(X, feature_names):
    """Return (column index, sign, mean, std) for each usable composite term."""
    all_names = list(feature_names) + list(_EXTRA_NAMES[:-1])
    out = []
    for name, sign in _RII_TERMS:
        if name not in all_names:
            continue
        j = all_names.index(name)
        col = X[:, j]
        col = col[np.isfinite(col)]
        if len(col) < 50 or np.std(col) <= 0:
            continue
        out.append((j, sign, float(np.mean(col)), float(np.std(col))))
    return out


def _rii_score(X, stats):
    if not stats:
        return np.full(len(X), np.nan)
    z = [np.nan_to_num(np.clip(s * (X[:, j] - m) / sd, -3.0, 3.0), nan=0.0)
         for j, s, m, sd in stats]
    return np.mean(z, axis=0)


def _features(x, feature_names, stats=None):
    X = _base_features(x, feature_names)
    if stats is None:
        return X
    return np.column_stack([X, _rii_score(X, stats)])


def _base_features(x, feature_names):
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
        # Interactions used by SHIPS-RII-style schemes: potential-intensity headroom
        # throttled by shear, eye-versus-eyewall contrast, inner-core cold-cloud
        # coverage in a moist environment, and ocean-heat-limited headroom.
        (mpi - v0) / (1.0 + shdc / 10.0),
        _col(x, names, "IRM1_p12") - _col(x, names, "IRM1_p15"),
        _col(x, names, "IRM1_p13") - _col(x, names, "IRM1_p16"),
        _col(x, names, "IRM1_p10") * _col(x, names, "RHMD_h+000") / 100.0,
        (mpi - v0) * np.tanh(np.maximum(_col(x, names, "NOHC_h+000"), 0.0) / 50.0),
        (v0 - v12) * (mpi - v0) / np.maximum(mpi, 1.0),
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


# Names given to the extra columns appended by _features, in order.
_EXTRA_NAMES = (
    "dv6", "dv12", "pot", "pot_frac", "shear_u", "shear_v", "doy_sin", "doy_cos",
    "irsd_trend", "ircold_trend", "sst_anom", "log_land",
    "pot_shear", "eye_contrast", "core_contrast", "cold_moist", "pot_ohc", "trend_pot",
    "rii_score",
)
# Leading rapid-intensification predictors (SHIPS-RII style) whose effects are known
# to be non-monotonic or saturating; the logistic model gets a spline basis for each,
# making it an additive model instead of a purely linear one.
_SPLINE_KEYS = (
    "init_intensity_kt", "dv12", "pot", "SHDC_h+000", "SHRD_h+000", "RHLO_h+000",
    "RHMD_h+000", "D200_h+000", "IRM1_p03", "IRM1_p08", "NOHC_h+000", "NSST_h+000",
    "init_lat", "log_land", "pot_shear", "eye_contrast", "rii_score",
)


def _spline_columns(X, feature_names):
    """Return (column index, quantile knots) for each usable key predictor."""
    all_names = list(feature_names) + list(_EXTRA_NAMES)
    out = []
    for name in _SPLINE_KEYS:
        if name not in all_names:
            continue
        j = all_names.index(name)
        col = X[:, j]
        col = col[np.isfinite(col)]
        if len(col) < 50:
            continue
        knots = np.unique(np.quantile(col, [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]))
        if len(knots) >= 4:
            out.append((j, knots))
    return out


def _linear(n_cols, splines):
    parts = [("lin", "passthrough", list(range(n_cols)))]
    for j, knots in splines:
        parts.append((
            "s%d" % j,
            SplineTransformer(degree=3, knots=knots.reshape(-1, 1),
                              extrapolation="constant"),
            [j],
        ))
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ColumnTransformer(parts),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=3000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_inputs(p_gb, p_lr):
    return np.column_stack([_logit(p_gb), _logit(p_lr)])


def fit(fit_x, fit_y, feature_names):
    rii = _rii_stats(_base_features(fit_x, feature_names), feature_names)
    X = _features(fit_x, feature_names, rii)
    y = np.asarray(fit_y).astype(int)
    names = list(feature_names)
    finite = np.isfinite(X).any(axis=0)
    splines = _spline_columns(X, names)

    doy = np.nan_to_num(_col(fit_x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(fit_x, names, "basin_is_al"), nan=-1.0)
    groups = (basin + 1) * 1000 + np.floor(doy / 10.0)
    stacker = None
    n_groups = len(np.unique(groups))
    if n_groups >= 5 and 0 < y.sum() < len(y):
        oof = np.zeros((len(y), 2))
        ok = True
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                ok = False
                break
            gb = _booster(0).fit(X[tr], y[tr])
            lr = _linear(X.shape[1], splines).fit(X[tr], y[tr])
            oof[te, 0] = gb.predict_proba(X[te])[:, 1]
            oof[te, 1] = lr.predict_proba(X[te])[:, 1]
        if ok and len(np.unique(y)) == 2:
            stacker = LogisticRegression(C=1.0, max_iter=1000)
            stacker.fit(_stack_inputs(oof[:, 0], oof[:, 1]), y)

    boosters = [_booster(seed).fit(X, y) for seed in range(5)]
    linear = _linear(X.shape[1], splines).fit(X, y)
    return {"boosters": boosters, "linear": linear, "finite": finite,
            "stacker": stacker, "prior": float(np.mean(y)), "rii": rii}


def predict(model, x, feature_names):
    X = _features(x, feature_names, model["rii"])
    p_gb = np.mean([b.predict_proba(X)[:, 1] for b in model["boosters"]], axis=0)
    p_lr = model["linear"].predict_proba(X)[:, 1]
    if model.get("stacker") is not None:
        p = model["stacker"].predict_proba(_stack_inputs(p_gb, p_lr))[:, 1]
    else:
        p = 0.6 * p_gb + 0.4 * p_lr
    p = np.where(np.isfinite(p), p, model["prior"])
    return np.clip(p, 0.001, 0.999)
