"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear and inner-core IR structure) are added to the raw SHIPS-style columns.
Three diverse learners are averaged: a histogram gradient-boosting model (native NaN
handling), a random forest of shallow-leafed probability trees (native NaN handling),
and an L2-regularised additive logistic regression on quadratic-spline expansions of
median-imputed, standardised inputs (smooth nonlinear per-feature effects).
The boosting member is constrained to be monotone in shear (decreasing), and in
mid-level humidity, potential-intensity gap and 12 h intensification (increasing).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import VarianceThreshold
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
    return np.column_stack([x, extra])


# Physically established RI relationships, enforced as monotonic constraints on the
# gradient-boosting member: (raw column or derived-feature index, sign).
_RAW_MONOTONE = (("SHDC_h+000", -1), ("SHRD_h+000", -1), ("RHMD_h+000", 1))
_EXTRA_MONOTONE = ((1, 1), (2, 1), (3, 1), (5, -1), (6, 1), (12, 1))


def _monotone(feature_names, n_columns):
    names = list(feature_names)
    cst = np.zeros(n_columns, dtype=int)
    for name, sign in _RAW_MONOTONE:
        if name in names:
            cst[names.index(name)] = sign
    for j, sign in _EXTRA_MONOTONE:
        cst[len(names) + j] = sign
    return cst


class Model:
    def __init__(self, gbm, rf, lr, prior, weights):
        self.gbm = gbm
        self.rf = rf
        self.lr = lr
        self.prior = prior
        self.weights = weights


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=int).reshape(-1)
    prior = float(np.mean(y)) if len(y) else 0.0
    if len(np.unique(y)) < 2:
        return Model(None, None, None, prior, None)
    z = _features(fit_x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)

    gbm = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        monotonic_cst=_monotone(feature_names, z.shape[1]),
        random_state=0,
    )
    gbm.fit(z, y)

    lr = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        VarianceThreshold(),
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=2, extrapolation="linear"),
        LogisticRegression(C=0.05, max_iter=5000),
    )
    lr.fit(z, y)

    rf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=15,
        max_features=0.3,
        max_samples=0.7,
        n_jobs=-1,
        random_state=0,
    )
    rf.fit(z, y)
    rf.n_jobs = 1
    return Model(gbm, rf, lr, prior, (0.45, 0.25, 0.30))


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    p_gbm = model.gbm.predict_proba(z)[:, 1]
    p_rf = model.rf.predict_proba(z)[:, 1]
    p_lr = model.lr.predict_proba(z)[:, 1]
    w_gbm, w_rf, w_lr = model.weights
    p = w_gbm * p_gbm + w_rf * p_rf + w_lr * p_lr
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
