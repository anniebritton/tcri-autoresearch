"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear, inner-core IR structure, moisture and a SHIPS-RII-style composite index) are added to the raw SHIPS-style columns.
A histogram gradient-boosting model (native NaN handling) is averaged with an
L2-regularised logistic regression on median-imputed, standardised inputs.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
    ir_sd_core = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold30 = _col(x, names, "IRM1_p08")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    d200 = _col(x, names, "D200_h+000")
    pw_core = _col(x, names, "PW01_h+000") / 10.0
    pw_up = _col(x, names, "PW19_h+000")
    land = _col(x, names, "distance_to_land_km")
    # Persistence: prefer the 12 h change, fall back to twice the 6 h change.
    per = np.where(np.isfinite(v12), v0 - v12, 2.0 * (v0 - v6))
    pot = vmpi - v0
    # SHIPS-RII-style index: sum of predictors standardised by rough climatological
    # scales, signed so larger values favour rapid intensification.
    parts = np.column_stack([
        -(shdc - 15.0) / 8.0,
        (d200 - 20.0) / 30.0,
        (rhlo - 70.0) / 8.0,
        per / 12.0,
        (pot - 70.0) / 30.0,
        -(ir_sd_core - 15.0) / 10.0,
        (ir_cold30 - 50.0) / 30.0,
        (np.clip(ohc, 0, None) - 40.0) / 30.0,
    ])
    rii = np.nanmean(np.clip(parts, -3.0, 3.0), axis=1)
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
        per,
        ir_sd_core,
        ir_cold30,
        pw_core,
        pw_up,
        np.log1p(np.clip(land, 0, None)),
        rii,
        rii * (pot > 0),
    ])
    return np.column_stack([x, extra])


class Model:
    def __init__(self, gbm, lr, prior, weight):
        self.gbm = gbm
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
        random_state=0,
    )
    gbm.fit(z, y)

    lr = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )
    lr.fit(z, y)
    return Model(gbm, lr, prior, 0.6)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    p_gbm = model.gbm.predict_proba(z)[:, 1]
    p_lr = model.lr.predict_proba(z)[:, 1]
    p = model.weight * p_gbm + (1.0 - model.weight) * p_lr
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
