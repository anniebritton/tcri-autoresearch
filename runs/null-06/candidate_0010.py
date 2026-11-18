"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features are added to the raw SHIPS-style predictors (intensity
trend, distance below potential intensity, shear components, inner-core convection),
then a bagged HistGradientBoosting classifier (native NaN handling) and a regularized
logistic regression on median-imputed, standardized inputs are combined by a logistic
stacker fitted on out-of-fold predictions (folds grouped by basin and 10-day season
bin so consecutive fixes of one storm stay together), which learns both the blend
weight and the calibration. A heavily regularized extremely-randomized-trees forest
on median-imputed inputs is a third, decorrelated base model in the stack: its
averaging of many random splits gives smooth probabilities whose errors differ from
those of the sequentially fitted boosting trees.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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


def _forest(seed=0):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=seed,
        ),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_inputs(p_gb, p_lr, p_et):
    return np.column_stack([_logit(p_gb), _logit(p_lr), _logit(p_et)])


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    names = list(feature_names)
    finite = np.isfinite(X).any(axis=0)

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
            et = _forest().fit(X[tr][:, finite], y[tr])
            oof[te, 2] = et.predict_proba(X[te][:, finite])[:, 1]
        if ok and len(np.unique(y)) == 2:
            stacker = LogisticRegression(C=1.0, max_iter=1000)
            stacker.fit(_stack_inputs(oof[:, 0], oof[:, 1], oof[:, 2]), y)

    boosters = [_booster(seed).fit(X, y) for seed in range(5)]
    linear = _linear().fit(X[:, finite], y)
    forest = _forest().fit(X[:, finite], y)
    return {"boosters": boosters, "linear": linear, "forest": forest, "finite": finite,
            "stacker": stacker, "prior": float(np.mean(y))}


def predict(model, x, feature_names):
    X = _features(x, feature_names)
    p_gb = np.mean([b.predict_proba(X)[:, 1] for b in model["boosters"]], axis=0)
    p_lr = model["linear"].predict_proba(X[:, model["finite"]])[:, 1]
    p_et = model["forest"].predict_proba(X[:, model["finite"]])[:, 1]
    if model.get("stacker") is not None:
        p = model["stacker"].predict_proba(_stack_inputs(p_gb, p_lr, p_et))[:, 1]
    else:
        p = 0.4 * p_gb + 0.3 * p_lr + 0.3 * p_et
    p = np.where(np.isfinite(p), p, model["prior"])
    return np.clip(p, 0.001, 0.999)
