"""Rapid-intensification probability: stacked blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear and inner-core IR structure) are added to the raw SHIPS-style columns.
Out-of-fold predictions choose the gradient-boosting complexity, the logistic
regression's L2 strength and the blend weight by Brier score, and a final logistic
recalibration of the blended log-odds corrects any systematic over- or under-confidence.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_EPS = 1e-4
_GBM_GRID = [
    dict(max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_leaf_nodes=7, min_samples_leaf=60, l2_regularization=3.0),
    dict(max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0),
]
_LR_GRID = [0.01, 0.05, 0.2]
_WEIGHTS = np.linspace(0.0, 1.0, 11)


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
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v6,
        v0 - v12,
        pot,
        pot / np.maximum(vmpi, 1.0),
        v0 * v0 / 100.0,
        shdc * shrd / 10.0,
        rhlo + rhmd,
        np.log1p(np.clip(ohc, 0, None)),
        sst - 26.0,
        ir_sd,
        ir_cold,
        ir_mean - ir_mean3,
        pot * (rhmd / 100.0) / np.maximum(shdc, 2.0),
    ])
    z = np.column_stack([x, extra])
    return np.where(np.isfinite(z), z, np.nan)


def _make_gbm(params, seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=400,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        random_state=seed,
        **params,
    )


def _make_lr(c):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def _logit(p):
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


class Model:
    def __init__(self, gbm, lr, prior, weight, calib):
        self.gbm = gbm
        self.lr = lr
        self.prior = prior
        self.weight = weight
        self.calib = calib


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=int).reshape(-1)
    prior = float(np.mean(y)) if len(y) else 0.0
    if len(np.unique(y)) < 2:
        return Model(None, None, prior, 0.5, None)
    z = _features(fit_x, feature_names)

    n_splits = int(min(5, max(2, np.bincount(y).min())))
    folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0).split(z, y))
    oof_gbm = np.zeros((len(_GBM_GRID), len(y)))
    oof_lr = np.zeros((len(_LR_GRID), len(y)))
    for tr, te in folds:
        for k, params in enumerate(_GBM_GRID):
            oof_gbm[k, te] = _make_gbm(params).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        for k, c in enumerate(_LR_GRID):
            oof_lr[k, te] = _make_lr(c).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]

    best = None
    for i in range(len(_GBM_GRID)):
        for j in range(len(_LR_GRID)):
            for w in _WEIGHTS:
                score = _brier(w * oof_gbm[i] + (1.0 - w) * oof_lr[j], y)
                if best is None or score < best[0]:
                    best = (score, i, j, float(w))
    _, i, j, w = best

    blend = _logit(w * oof_gbm[i] + (1.0 - w) * oof_lr[j]).reshape(-1, 1)
    cal = LogisticRegression(C=1.0, max_iter=1000).fit(blend, y)
    calib = (float(cal.coef_[0, 0]), float(cal.intercept_[0]))
    if _brier(cal.predict_proba(blend)[:, 1], y) >= best[0]:
        calib = None

    gbm = [_make_gbm(_GBM_GRID[i], seed).fit(z, y) for seed in range(3)]
    lr = _make_lr(_LR_GRID[j]).fit(z, y)
    return Model(gbm, lr, prior, w, calib)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    p_gbm = np.mean([m.predict_proba(z)[:, 1] for m in model.gbm], axis=0)
    p_lr = model.lr.predict_proba(z)[:, 1]
    p = model.weight * p_gbm + (1.0 - model.weight) * p_lr
    if model.calib is not None:
        a, b = model.calib
        p = 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
