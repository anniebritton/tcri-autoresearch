"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Both models see the raw SHIPS-style predictors plus a few physically motivated derived
features (intensity trend, potential intensity headroom, shear, inner-core convection).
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
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    pw = _col(x, names, "PW01_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")

    pot = vmpi - v0
    d6 = v0 - v6
    d12 = v0 - v12
    extra = np.column_stack([
        pot,
        np.clip(pot, 0, None) / np.maximum(vmpi, 1.0),
        d6,
        d12,
        np.where(np.isnan(d12), d6 * 2.0, d12),
        shdc * pot,
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        rhmd - rhlo,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        ir_sd,
        ir_cold,
        pw,
        np.log1p(np.clip(land, 0, None)),
        (v0 >= 35) & (v0 <= 110),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.abs(lat),
    ]).astype(np.float64)
    return np.hstack([x, extra])


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    gbms = []
    for seed in range(5):
        gbm = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=350,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            random_state=seed,
        )
        gbm.fit(z, y)
        gbms.append(gbm)

    lr = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=3000),
    )
    lr.fit(z, y)
    return {"gbms": gbms, "lr": lr}


def predict(model, x, feature_names):
    z = _features(x, feature_names)
    p_gbm = np.mean([g.predict_proba(z)[:, 1] for g in model["gbms"]], axis=0)
    p = 0.6 * p_gbm + 0.4 * model["lr"].predict_proba(z)[:, 1]
    return np.clip(p, 0.0, 1.0)
