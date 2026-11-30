"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, MPI deficit, shear,
ocean heat, inner-core convection) are appended to the raw columns. A regularised
gradient-boosting model (native NaN handling) is averaged with a median-imputed,
standardised logistic regression on a compact SHIPS-RII-style predictor set, which
keeps probabilities well calibrated for the Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _derived(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    mpi = _col(x, names, "VMPI_h+000")
    shr = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    ir_mean = _col(x, names, "IRM1_p16") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p16") / 10.0
    d200 = _col(x, names, "D200_h+000")
    t200 = _col(x, names, "T200_h+000") / 10.0
    pw = _col(x, names, "PW08_h+000")
    land = _col(x, names, "distance_to_land_km")
    feats = np.column_stack([
        v0,
        v0 - v12,
        v0 - v6,
        mpi - v0,
        (mpi - v0) / np.maximum(mpi, 1.0),
        shr,
        shrd,
        np.log1p(np.clip(shr, 0, None)),
        rhlo,
        rhmd,
        ohc,
        sst,
        ir_sd,
        ir_cold,
        ir_cold - ir_cold3,
        ir_mean,
        ir_mean - ir_mean3,
        d200,
        t200,
        pw,
        np.log1p(np.clip(land, 0, None)),
        shr * (mpi - v0),
    ])
    return feats


def _full(x, names):
    x = np.asarray(x, dtype=np.float64)
    return np.hstack([x, _derived(x, names)])


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    xf = _full(fit_x, names)
    gbms = []
    for seed in range(3):
        g = HistGradientBoostingClassifier(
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
        g.fit(xf, y)
        gbms.append(g)

    xd = _derived(np.asarray(fit_x, dtype=np.float64), names)
    med = np.nanmedian(xd, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    xd = np.where(np.isfinite(xd), xd, med)
    mu = xd.mean(axis=0)
    sd = xd.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    z = np.clip((xd - mu) / sd, -5, 5)
    lr = LogisticRegression(C=0.3, max_iter=2000)
    lr.fit(z, y)
    return {"names": names, "gbms": gbms, "lr": lr, "med": med, "mu": mu, "sd": sd}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    xf = _full(x, names)
    p_gbm = np.mean([g.predict_proba(xf)[:, 1] for g in model["gbms"]], axis=0)
    xd = _derived(x, names)
    xd = np.where(np.isfinite(xd), xd, model["med"])
    z = np.clip((xd - model["mu"]) / model["sd"], -5, 5)
    p_lr = model["lr"].predict_proba(z)[:, 1]
    p = 0.6 * p_gbm + 0.4 * p_lr
    return np.clip(p, 0.0, 1.0)
