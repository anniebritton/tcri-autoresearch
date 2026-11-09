"""Rapid-intensification probability: gradient boosting blended with logistic regression.

Physically motivated derived predictors (intensification potential, recent intensity
trend, shear, moisture, inner-core convection, ocean heat) are appended to the raw
columns. A small bag of shallow, strongly regularised histogram gradient-boosting
models is averaged with an L2 logistic regression on the derived predictors, which
steadies the probabilities when the fitting sample is small and RI is rare. The blend
weight, boosting length and a Platt recalibration are chosen from out-of-fold
predictions whose folds keep proxy storm groups (basin, week of year) intact.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, key):
    if key in names:
        return x[:, names.index(key)].astype(np.float64)
    return np.full(len(x), np.nan)


def _derived(x, feature_names):
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    sst = _col(x, names, "NSST_h+000") / 10.0
    sst = np.where(np.isnan(sst), _col(x, names, "DSST_h+000") / 10.0, sst)
    d200 = _col(x, names, "D200_h+000")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_sd = np.where(np.isnan(ir_sd), _col(x, names, "IRM3_p03") / 10.0, ir_sd)
    ir_cold = _col(x, names, "IRM1_p08")
    ir_cold = np.where(np.isnan(ir_cold), _col(x, names, "IRM3_p08"), ir_cold)
    pw = _col(x, names, "PW01_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    ir_mean = np.where(np.isnan(ir_mean), ir_mean3, ir_mean)
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    ir_core = np.where(np.isnan(ir_core), _col(x, names, "IRM3_p13") / 10.0, ir_core)
    ir_cold3 = _col(x, names, "IRM3_p08")
    epos = _col(x, names, "EPOS_h+000") / 10.0
    u200 = _col(x, names, "U200_h+000") / 10.0

    pot = vmpi - v0
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    feats = [
        pot,
        pot / np.maximum(vmpi, 1.0),
        dv12,
        dv6,
        v0,
        shdc,
        shrd,
        rhlo,
        rhmd,
        ohc,
        sst,
        d200,
        ir_sd,
        ir_cold,
        pw,
        np.log1p(np.clip(land, 0.0, None)),
        np.abs(lat),
        shdc * pot / 100.0,
        v0 * v0 / 100.0,
        ir_mean,
        ir_core,
        ir_mean - ir_mean3,
        ir_cold - ir_cold3,
        epos,
        u200,
        rhmd * np.clip(pot, 0.0, None) / 100.0,
    ]
    return np.column_stack(feats)


def _make_gbm(seed, n_iter=300):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=int(n_iter),
        max_leaf_nodes=12,
        max_depth=4,
        min_samples_leaf=40,
        l2_regularization=2.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _storm_groups(x, feature_names):
    """Proxy storm identity: basin and a 7-day block of the year.

    Consecutive 6-hourly cases of one storm are near-duplicates, so folds that split
    a storm across fitting and scoring reward overfitting. Keeping each block whole
    makes out-of-fold scores honest about unseen storms.
    """
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return (basin * 1000.0 + np.floor(doy / 7.0)).astype(int)


def _make_logit():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _fit_parts(full, d, y, n_gbm, n_iter=300):
    gbms = [_make_gbm(seed, n_iter).fit(full, y) for seed in range(n_gbm)]
    logit = _make_logit().fit(np.clip(d, -1e6, 1e6), y)
    return gbms, logit


def _predict_parts(gbms, logit, full, d):
    pg = np.mean([m.predict_proba(full)[:, 1] for m in gbms], axis=0)
    pl = logit.predict_proba(np.clip(d, -1e6, 1e6))[:, 1]
    return pg, pl


def fit(fit_x, fit_y, feature_names):
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    d = _derived(x, feature_names)
    full = np.hstack([x, d])

    # Storm-grouped out-of-fold predictions choose the boosting length, the blend
    # weight and a Platt recalibration.
    w, a, b, n_iter = 0.7, 1.0, 0.0, 120
    n_pos = int(y.sum())
    groups = _storm_groups(x, feature_names)
    n_groups = len(np.unique(groups))
    if n_pos >= 20 and len(y) - n_pos >= 20 and n_groups >= 10:
        lengths = np.arange(20, 401, 20)
        oof_g = np.zeros((len(lengths), len(y)))
        oof_l = np.zeros(len(y))
        folds = GroupKFold(n_splits=5)
        for tr, te in folds.split(full, y, groups):
            if y[tr].min() == y[tr].max():
                continue
            gbms, logit = _fit_parts(full[tr], d[tr], y[tr], 3, lengths[-1])
            for m in gbms:
                for k, p in enumerate(m.staged_predict_proba(full[te])):
                    if k + 1 in lengths:
                        oof_g[np.searchsorted(lengths, k + 1), te] += p[:, 1] / len(gbms)
            oof_l[te] = logit.predict_proba(np.clip(d[te], -1e6, 1e6))[:, 1]
        best = int(np.argmin(np.mean((oof_g - y) ** 2, axis=1)))
        n_iter = int(lengths[best])
        og = oof_g[best]
        grid = np.linspace(0.0, 1.0, 21)
        briers = [np.mean((g * og + (1 - g) * oof_l - y) ** 2) for g in grid]
        w = float(grid[int(np.argmin(briers))])
        blend = w * og + (1 - w) * oof_l
        platt = LogisticRegression(C=1.0, max_iter=1000)
        platt.fit(_logit(blend).reshape(-1, 1), y)
        a2, b2 = float(platt.coef_[0, 0]), float(platt.intercept_[0])
        recal = 1.0 / (1.0 + np.exp(-(a2 * _logit(blend) + b2)))
        if np.mean((recal - y) ** 2) < np.mean((blend - y) ** 2):
            a, b = a2, b2

    # Full-data boosters are a little longer: more rows support more trees.
    n_full = int(round(n_iter * 1.1))
    gbms, logit = _fit_parts(full, d, y, 5, n_full)
    return {"gbms": gbms, "logit": logit, "w": w, "a": a, "b": b}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    d = _derived(x, feature_names)
    full = np.hstack([x, d])
    pg, pl = _predict_parts(model["gbms"], model["logit"], full, d)
    p = model["w"] * pg + (1.0 - model["w"]) * pl
    p = 1.0 / (1.0 + np.exp(-(model["a"] * _logit(p) + model["b"])))
    return np.clip(p, 0.0, 1.0)
