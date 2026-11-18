"""Rapid-intensification probability: blend of gradient boosting and regularised logistic regression.

Both models see the raw SHIPS-style predictors plus a few physically motivated derived
features (recent intensity trend, intensification potential, shear and moisture terms).
Averaging a flexible tree model with a smooth linear model keeps the probabilities
well calibrated, which is what the Brier score rewards.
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
    sst = _col(x, names, "NSST_h+000") / 10.0
    ohc = _col(x, names, "NOHC_h+000")
    land = _col(x, names, "distance_to_land_km")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw = _col(x, names, "PW21_h+000") / 10.0
    pw_dry = _col(x, names, "PW19_h+000")
    ir3_mean = _col(x, names, "IRM3_p02") / 10.0
    ir3_cold = _col(x, names, "IRM3_p09")
    ir3_core = _col(x, names, "IRM3_p13") / 10.0
    shrg = _col(x, names, "SHRG_h+000") / 10.0
    eye_contrast = (_col(x, names, "IRM1_p12") - _col(x, names, "IRM1_p15")) / 10.0
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v6,
        v0 - v12,
        pot,
        pot / np.maximum(vmpi, 1.0),
        np.clip(pot, 0, None) * np.clip(1.0 - shdc / 30.0, 0, None),
        shdc * np.clip(pot, 0, None),
        np.minimum(shdc, shrd),
        (rhlo + rhmd) / 2.0,
        sst - 26.0,
        np.log1p(np.clip(ohc, 0, None)),
        np.log1p(np.clip(land, 0, None)),
        ir_sd,
        ir_cold,
        v0 ** 2 / 100.0,
        ir_mean,
        ir_core - ir_mean,
        d200,
        pw,
        pw_dry,
        (v0 - v12) * np.clip(1.0 - shdc / 30.0, 0, None),
        ir_mean - ir3_mean,
        ir_cold - ir3_cold,
        ir_core - ir3_core,
        eye_contrast,
        shrg,
        np.clip(pot, 0, None) * (rhmd / 100.0) * np.clip(1.0 - shdc / 30.0, 0, None),
    ])
    return np.column_stack([x, extra])


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2:
        return {"base": base, "hgb": None, "lr": None}

    # Mix bushy and shallow trees: different depths make the averaged ensemble
    # smoother than seed variation alone.
    hgb = []
    for seed in range(6):
        shallow = seed % 2 == 1
        m = HistGradientBoostingClassifier(
            learning_rate=0.02,
            max_iter=600 if shallow else 400,
            max_leaf_nodes=6 if shallow else 15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=False,
            random_state=seed,
        )
        m.fit(z, y)
        hgb.append(m)

    keep = np.isfinite(z).any(axis=0)
    lr = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )
    lr.fit(z[:, keep], y)
    return {"base": base, "hgb": hgb, "lr": lr, "keep": keep}


def predict(model, x, feature_names):
    if model["hgb"] is None:
        return np.full(len(x), model["base"])
    z = _features(x, feature_names)
    p_hgb = np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0)
    zl = z[:, model["keep"]]
    p_lr = model["lr"].predict_proba(zl)[:, 1]
    p = 0.6 * p_hgb + 0.4 * p_lr
    return np.clip(p, 1e-4, 1 - 1e-4)
