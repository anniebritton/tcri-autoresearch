"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear and inner-core IR structure) are added to the raw SHIPS-style columns.
Three diverse learners are averaged: a histogram gradient-boosting model (native NaN
handling), a random forest of shallow-leafed probability trees (native NaN handling),
and an L2-regularised logistic regression on median-imputed, standardised inputs.
The three probabilities are combined by a logistic stacker fitted on out-of-fold
predictions, which learns both the blend weights and a calibration correction.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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
    ])
    return np.column_stack([x, extra])


class Model:
    def __init__(self, gbm, rf, lr, prior, weights, stacker=None):
        self.gbm = gbm
        self.rf = rf
        self.lr = lr
        self.prior = prior
        self.weights = weights
        self.stacker = stacker


def _make_gbm():
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        random_state=0,
    )


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _make_rf():
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=15,
        max_features=0.3,
        max_samples=0.7,
        n_jobs=-1,
        random_state=0,
    )


def _base_probs(gbm, rf, lr, z):
    return np.column_stack([
        gbm.predict_proba(z)[:, 1],
        rf.predict_proba(z)[:, 1],
        lr.predict_proba(z)[:, 1],
    ])


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=int).reshape(-1)
    prior = float(np.mean(y)) if len(y) else 0.0
    if len(np.unique(y)) < 2:
        return Model(None, None, None, prior, None)
    z = _features(fit_x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)

    gbm = _make_gbm().fit(z, y)
    lr = _make_lr().fit(z, y)
    rf = _make_rf().fit(z, y)
    rf.n_jobs = 1

    # Out-of-fold base predictions train a logistic stacker on their logits.
    stacker = None
    n_splits = min(5, int(np.bincount(y).min()))
    if n_splits >= 2:
        oof = np.zeros((len(y), 3))
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, te in folds.split(z, y):
            if len(np.unique(y[tr])) < 2:
                break
            f_rf = _make_rf().fit(z[tr], y[tr])
            oof[te] = _base_probs(_make_gbm().fit(z[tr], y[tr]), f_rf,
                                  _make_lr().fit(z[tr], y[tr]), z[te])
        else:
            stacker = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof), y)
    return Model(gbm, rf, lr, prior, (0.45, 0.25, 0.30), stacker)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    probs = _base_probs(model.gbm, model.rf, model.lr, z)
    if model.stacker is not None:
        stacked = model.stacker.predict_proba(_logit(probs))[:, 1]
        blend = probs @ np.asarray(model.weights)
        # Half stacked, half fixed blend, to hedge against an overfit stacker.
        p = 0.5 * stacked + 0.5 * blend
    else:
        p = probs @ np.asarray(model.weights)
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
