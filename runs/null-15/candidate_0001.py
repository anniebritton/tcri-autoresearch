"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear and inner-core IR structure) are added to the raw SHIPS-style columns.
A histogram gradient-boosting model (native NaN handling) is averaged with an
L2-regularised logistic regression on median-imputed, standardised inputs.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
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
        np.cos(2 * np.pi * (_col(x, names, "day_of_year") - 253.0) / 365.25),
        (v0 - v12) * np.clip(pot, 0, None) / 100.0,
        _col(x, names, "D200_h+000") / 10.0,
        _col(x, names, "TWAC_h+000") / 10.0,
        _col(x, names, "PENV_h+000") / 10.0,
    ])
    return np.column_stack([x, extra])


class Model:
    def __init__(self, gbm, lr, prior, weight):
        self.gbm = gbm  # list of gradient-boosting members
        self.lr = lr
        self.prior = prior
        self.weight = weight


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=int).reshape(-1)
    prior = float(np.mean(y)) if len(y) else 0.0
    if len(np.unique(y)) < 2:
        return Model(None, None, prior, 0.5)
    z = _features(fit_x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)

    gbm = [_make_gbm(seed).fit(z, y) for seed in range(5)]
    lr = _make_lr().fit(z, y)
    return Model(gbm, lr, prior, _blend_weight(z, y))


def _make_gbm(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=600,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=50,
        random_state=seed,
    )


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _blend_weight(z, y):
    """Choose the GBM share of the blend by out-of-fold Brier score."""
    if min(np.bincount(y)) < 10:
        return 0.6
    oof_g = np.zeros(len(y))
    oof_l = np.zeros(len(y))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    for k, (tr, te) in enumerate(folds.split(z, y)):
        oof_g[te] = _make_gbm(k).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        oof_l[te] = _make_lr().fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
    grid = np.linspace(0.0, 1.0, 21)
    scores = [np.mean((w * oof_g + (1 - w) * oof_l - y) ** 2) for w in grid]
    # Shrink toward an even blend to avoid overfitting the weight.
    return float(0.5 * grid[int(np.argmin(scores))] + 0.25)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    p_gbm = np.mean([g.predict_proba(z)[:, 1] for g in model.gbm], axis=0)
    p_lr = model.lr.predict_proba(z)[:, 1]
    p = model.weight * p_gbm + (1.0 - model.weight) * p_lr
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
