"""Rapid-intensification probability: blend of a SHIPS-RII-style logistic model and
gradient-boosted trees on all predictors plus physically motivated derived features.

Each row's prediction depends only on that row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, key):
    if key in names:
        return x[:, names.index(key)].astype(np.float64)
    return np.full(len(x), np.nan)


def _derived(x, names):
    names = list(names)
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
    d200 = _col(x, names, "D200_h+000")
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    ir_cold3 = _col(x, names, "IRM3_p09")
    epos = _col(x, names, "EPOS_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")

    pot = vmpi - v0
    feats = [
        v0,
        v0 - v12,
        v0 - v6,
        pot,
        pot / np.maximum(vmpi, 1.0),
        shdc,
        shrd,
        shdc * np.sin(np.clip(lat, -90, 90) * np.pi / 180.0),
        rhlo,
        rhmd,
        ohc,
        sst,
        d200,
        ir_sd,
        ir_cold,
        ir_mean,
        ir_mean - ir_mean3,
        ir_cold - ir_cold3,
        epos,
        np.log1p(np.clip(land, 0, None)),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        v0 * v0 / 100.0,
    ]
    return np.column_stack(feats)


class Model:
    def __init__(self, lr, gbs, w_lr, meta=None):
        self.lr = lr
        self.gbs = gbs
        self.w_lr = w_lr
        self.meta = meta


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _fit_base(fit_x, d, y):
    lr = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )
    lr.fit(d, y)

    full = np.column_stack([fit_x, d])
    gbs = []
    for seed in range(5):
        gb = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=400,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=40,
            scoring="neg_brier_score",
            random_state=seed,
        )
        gb.fit(full, y)
        gbs.append(gb)
    return lr, gbs


def _base_predict(lr, gbs, x, d):
    p_lr = lr.predict_proba(d)[:, 1]
    full = np.column_stack([x, d])
    p_gb = np.mean([gb.predict_proba(full)[:, 1] for gb in gbs], axis=0)
    return p_lr, p_gb


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    d = _derived(fit_x, names)
    d = np.where(np.isfinite(d), d, np.nan)

    # Out-of-fold predictions on contiguous blocks (cases from one storm tend to be
    # adjacent) to learn blend weights and calibration of the two base models.
    meta = None
    oof = np.full((len(y), 2), np.nan)
    try:
        for tr, te in KFold(n_splits=5, shuffle=False).split(fit_x):
            if y[tr].min() == y[tr].max():
                raise ValueError("single-class fold")
            lr_f, gbs_f = _fit_base(fit_x[tr], d[tr], y[tr])
            oof[te, 0], oof[te, 1] = _base_predict(lr_f, gbs_f, fit_x[te], d[te])
        z = _logit(oof)
        m = LogisticRegression(C=1.0, max_iter=1000).fit(z, y)
        if np.all(m.coef_ >= 0) and m.coef_.sum() > 0.3:
            meta = m
    except ValueError:
        meta = None

    lr, gbs = _fit_base(fit_x, d, y)
    return Model(lr, gbs, 0.4, meta)


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    d = _derived(x, names)
    d = np.where(np.isfinite(d), d, np.nan)
    p_lr, p_gb = _base_predict(model.lr, model.gbs, x, d)
    if model.meta is not None:
        z = _logit(np.column_stack([p_lr, p_gb]))
        return np.clip(model.meta.predict_proba(z)[:, 1], 0.0, 1.0)
    p = model.w_lr * p_lr + (1.0 - model.w_lr) * p_gb
    return np.clip(p, 0.0, 1.0)
