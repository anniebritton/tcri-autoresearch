"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, MPI deficit, shear,
ocean heat, inner-core convection) are appended to the raw columns. A regularised
gradient-boosting model, a CatBoost model and an extra-trees LightGBM model (all with native NaN handling) are averaged with a median-imputed,
standardised logistic regression on a compact SHIPS-RII-style predictor set, which
keeps probabilities well calibrated for the Brier score.
"""

from __future__ import annotations

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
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
    ir_sd_core = _col(x, names, "IRM1_p03") / 10.0
    ir_cold60 = _col(x, names, "IRM1_p11")
    ir_eye = _col(x, names, "IRM1_p13") / 10.0
    ir_min = _col(x, names, "IRM1_p15") / 10.0
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    twac = _col(x, names, "TWAC_h+000") / 10.0
    penc = _col(x, names, "PENC_h+000") / 10.0
    penv = _col(x, names, "PENV_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    divc = _col(x, names, "DIVC_h+000")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")
    rhhi = _col(x, names, "RHHI_h+000")
    vmfx = _col(x, names, "VMFX_h+000")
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
        (v0 - v6) - (v6 - v12),
        ir_sd_core,
        ir_cold60,
        ir_eye - ir_min,
        shgc,
        twac,
        penv - penc,
        epos,
        divc,
        np.abs(lat),
        ohc * (mpi - v0) / np.maximum(mpi, 1.0),
        rhmd / (1.0 + np.clip(shr, 0, None)),
        np.sin(2.0 * np.pi * doy / 365.25),
        np.cos(2.0 * np.pi * doy / 365.25),
        rhhi,
        vmfx,
        (v0 - v12) * (mpi - v0) / np.maximum(mpi, 1.0),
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

    cats = []
    for seed in range(2):
        c = CatBoostClassifier(
            iterations=700,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=6.0,
            rsm=0.5,
            loss_function="Logloss",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
        )
        c.fit(xf, y)
        cats.append(c)

    lgbs = []
    for seed in range(3):
        m = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.02,
            num_leaves=12,
            min_child_samples=40,
            reg_lambda=5.0,
            colsample_bytree=0.5,
            subsample=0.8,
            subsample_freq=1,
            extra_trees=True,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
        m.fit(xf, y)
        lgbs.append(m)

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
    return {"names": names, "gbms": gbms, "cats": cats, "lgbs": lgbs, "lr": lr, "med": med, "mu": mu, "sd": sd}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    xf = _full(x, names)
    p_gbm = np.mean([g.predict_proba(xf)[:, 1] for g in model["gbms"]], axis=0)
    p_cat = np.mean([c.predict_proba(xf)[:, 1] for c in model["cats"]], axis=0)
    p_lgb = np.mean([m.predict_proba(xf)[:, 1] for m in model["lgbs"]], axis=0)
    xd = _derived(x, names)
    xd = np.where(np.isfinite(xd), xd, model["med"])
    z = np.clip((xd - model["mu"]) / model["sd"], -5, 5)
    p_lr = model["lr"].predict_proba(z)[:, 1]
    p = 0.3 * p_gbm + 0.3 * p_cat + 0.2 * p_lgb + 0.2 * p_lr
    return np.clip(p, 0.0, 1.0)
