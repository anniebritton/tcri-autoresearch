"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features are added to the raw SHIPS-style predictors (intensity
trend, distance below potential intensity, shear components, inner-core convection),
then a bagged HistGradientBoosting classifier (native NaN handling) and a regularized
logistic regression on median-imputed, standardized inputs are combined by a logistic
stacker fitted on out-of-fold predictions (folds grouped by basin and 10-day season
bin so consecutive fixes of one storm stay together), which learns both the blend
weight and the calibration. The same grouped folds also choose the booster's tree
size and number of rounds and the logistic-regression penalty by out-of-fold Brier
score, instead of fixing them by hand.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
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


# Candidate booster shapes (max_leaf_nodes, min_samples_leaf); the number of
# boosting rounds for each is chosen from grouped out-of-fold Brier scores.
_GB_SHAPES = ((7, 40), (15, 40), (15, 80), (31, 80))
_GB_MAX_ITER = 600
_LR_CS = (0.005, 0.02, 0.05, 0.2)


def _booster(seed, leaves=15, min_leaf=40, n_iter=300):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _linear(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_inputs(p_gb, p_lr):
    return np.column_stack([_logit(p_gb), _logit(p_lr)])


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    names = list(feature_names)
    finite = np.isfinite(X).any(axis=0)

    doy = np.nan_to_num(_col(fit_x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(fit_x, names, "basin_is_al"), nan=-1.0)
    groups = (basin + 1) * 1000 + np.floor(doy / 10.0)
    stacker = None
    shape, n_iter, c_best = (15, 40), 300, 0.05
    n_groups = len(np.unique(groups))
    if n_groups >= 5 and 0 < y.sum() < len(y):
        folds = list(GroupKFold(n_splits=5).split(X, y, groups))
        ok = all(len(np.unique(y[tr])) == 2 for tr, _ in folds)
    else:
        ok = False
    if ok:
        # Grouped out-of-fold predictions for every booster shape at every boosting
        # round, and for every logistic-regression penalty; pick each base model's
        # settings by out-of-fold Brier score, then fit the stacker on those
        # same out-of-fold predictions.
        gb_oof = np.zeros((len(_GB_SHAPES), _GB_MAX_ITER, len(y)), dtype=np.float32)
        lr_oof = np.zeros((len(_LR_CS), len(y)))
        for tr, te in folds:
            for k, (leaves, min_leaf) in enumerate(_GB_SHAPES):
                gb = _booster(0, leaves, min_leaf, _GB_MAX_ITER).fit(X[tr], y[tr])
                for i, p in enumerate(gb.staged_predict_proba(X[te])):
                    gb_oof[k, i, te] = p[:, 1]
            for k, c in enumerate(_LR_CS):
                lr = _linear(c).fit(X[tr][:, finite], y[tr])
                lr_oof[k, te] = lr.predict_proba(X[te][:, finite])[:, 1]
        gb_brier = np.mean((gb_oof - y[None, None, :]) ** 2, axis=2)
        # Ignore the first rounds so a lucky early minimum cannot be picked.
        gb_brier[:, :50] = np.inf
        k_best, i_best = np.unravel_index(np.argmin(gb_brier), gb_brier.shape)
        shape, n_iter = _GB_SHAPES[k_best], int(i_best) + 1
        j_best = int(np.argmin(np.mean((lr_oof - y[None, :]) ** 2, axis=1)))
        c_best = _LR_CS[j_best]
        stacker = LogisticRegression(C=1.0, max_iter=1000)
        stacker.fit(_stack_inputs(gb_oof[k_best, i_best], lr_oof[j_best]), y)

    boosters = [_booster(seed, shape[0], shape[1], n_iter).fit(X, y) for seed in range(5)]
    linear = _linear(c_best).fit(X[:, finite], y)
    return {"boosters": boosters, "linear": linear, "finite": finite,
            "stacker": stacker, "prior": float(np.mean(y)),
            "settings": {"shape": shape, "n_iter": n_iter, "C": c_best}}


def predict(model, x, feature_names):
    X = _features(x, feature_names)
    p_gb = np.mean([b.predict_proba(X)[:, 1] for b in model["boosters"]], axis=0)
    p_lr = model["linear"].predict_proba(X[:, model["finite"]])[:, 1]
    if model.get("stacker") is not None:
        p = model["stacker"].predict_proba(_stack_inputs(p_gb, p_lr))[:, 1]
    else:
        p = 0.6 * p_gb + 0.4 * p_lr
    p = np.where(np.isfinite(p), p, model["prior"])
    return np.clip(p, 0.001, 0.999)
