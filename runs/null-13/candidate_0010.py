"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features (intensification potential, recent intensity trend,
shear, moisture, ocean heat) are added to the raw SHIPS-style predictors. A bagged
histogram gradient-boosting classifier and an L2 logistic regression are fitted on
the same features, together with an extremely randomized trees forest for
decorrelated errors. Their probabilities are averaged with fixed weights, and that
blend is averaged with a non-negative logistic stacker fitted on out-of-fold member predictions.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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
    sst = _col(x, names, "NSST_h+000") / 10.0
    irsd = _col(x, names, "IRM1_p03") / 10.0
    ir50 = _col(x, names, "IRM1_p10")
    lat = _col(x, names, "init_lat")
    dland = _col(x, names, "distance_to_land_km")
    ir_mean1 = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    ir_cold1 = _col(x, names, "IRM1_p11")
    ir_cold3 = _col(x, names, "IRM3_p11")
    ir_inner = _col(x, names, "IRM1_p16") / 10.0
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw01 = _col(x, names, "PW01_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = vmpi - v0
        extra = np.column_stack([
            pot,
            pot / np.maximum(vmpi, 1.0),
            v0 - v6,
            v0 - v12,
            shdc * np.log1p(np.maximum(v0, 0.0)),
            shrd * shdc,
            pot * (rhmd / 100.0),
            pot / (1.0 + shdc / 10.0),
            np.log1p(np.maximum(ohc, 0.0)),
            sst - 26.0,
            ir50 * rhlo / 100.0,
            irsd,
            np.abs(lat),
            np.log1p(np.maximum(dland, 0.0)),
            ir_mean1 - ir_mean3,
            ir_cold1 - ir_cold3,
            ir_inner - ir_mean1,
            (v0 - v6) - (v6 - v12),
            np.exp(-(((v0 - 65.0) / 30.0) ** 2)),
            d200 * rhmd / 100.0,
            pw01 * (1.0 - shdc / 40.0),
            epos * rhmd / 100.0,
            pot * np.log1p(np.maximum(ohc, 0.0)) / (1.0 + shdc / 10.0),
        ])
    return np.column_stack([x, extra])


class _Model:
    def __init__(self, gbms, logit, forest, weights, stacker=None):
        self.gbms = gbms
        self.logit = logit
        self.forest = forest
        self.weights = weights
        self.stacker = stacker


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
        n_iter_no_change=40,
        scoring="loss",
        random_state=seed,
    )


def _make_logit():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _make_forest():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


def _logit_stack(p_gbm, p_lr, p_et):
    p = np.clip(np.column_stack([p_gbm, p_lr, p_et]), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _fit_stacker(z, y):
    """Learn blend weights and calibration from out-of-fold member predictions."""
    zf = np.where(np.isfinite(z), z, np.nan)
    oof = np.zeros((len(y), 3))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    for k, (tr, te) in enumerate(folds.split(z, y)):
        gb = [_make_gbm(100 + 10 * k + s).fit(z[tr], y[tr]) for s in range(3)]
        oof[te, 0] = np.mean([m.predict_proba(z[te])[:, 1] for m in gb], axis=0)
        oof[te, 1] = _make_logit().fit(zf[tr], y[tr]).predict_proba(zf[te])[:, 1]
        oof[te, 2] = _make_forest().fit(zf[tr], y[tr]).predict_proba(zf[te])[:, 1]
    feats = _logit_stack(oof[:, 0], oof[:, 1], oof[:, 2])
    start = np.array([0.0, 0.6, 0.25, 0.15])

    def loss(w):
        q = 1.0 / (1.0 + np.exp(-(w[0] + feats @ w[1:])))
        q = np.clip(q, 1e-6, 1.0 - 1e-6)
        ridge = 1e-3 * np.sum((w[1:] - start[1:]) ** 2)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1.0 - q)) + ridge

    res = minimize(loss, start, method="L-BFGS-B",
                   bounds=[(-5.0, 5.0)] + [(0.0, 3.0)] * 3)
    if not res.success or res.x[1:].sum() < 0.3:
        return None
    return res.x


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    zf = np.where(np.isfinite(z), z, np.nan)
    gbms = [_make_gbm(seed).fit(z, y) for seed in range(10)]
    logit = _make_logit().fit(zf, y)
    forest = _make_forest().fit(zf, y)
    try:
        stacker = _fit_stacker(z, y)
    except ValueError:
        stacker = None
    return _Model(gbms, logit, forest, (0.6, 0.25, 0.15), stacker)


def predict(model, x, feature_names):
    z = _features(x, feature_names)
    p_gbm = np.mean([m.predict_proba(z)[:, 1] for m in model.gbms], axis=0)
    zf = np.where(np.isfinite(z), z, np.nan)
    p_lr = model.logit.predict_proba(zf)[:, 1]
    p_et = model.forest.predict_proba(zf)[:, 1]
    w_gbm, w_lr, w_et = model.weights
    p = w_gbm * p_gbm + w_lr * p_lr + w_et * p_et
    if model.stacker is not None:
        w = model.stacker
        p_st = 1.0 / (1.0 + np.exp(-(w[0] + _logit_stack(p_gbm, p_lr, p_et) @ w[1:])))
        p = 0.5 * p + 0.5 * p_st
    return np.clip(p, 0.0, 1.0)
