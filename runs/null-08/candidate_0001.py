"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Raw SHIPS-style predictors are augmented with physically motivated features used by the
SHIPS-RII (recent intensity change, intensification potential MPI - Vmax, shear, moisture,
convective structure). A seed-bagged histogram gradient-boosting ensemble (native NaN handling) and an
L2 logistic regression on standardized, median-imputed inputs are averaged.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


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
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    ohc = _col(x, names, "NOHC_h+000")
    d200 = _col(x, names, "D200_h+000")
    tlat = _col(x, names, "TLAT_h+000") / 10.0
    doy = _col(x, names, "day_of_year")
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v12,
        v0 - v6,
        pot,
        np.log1p(np.clip(pot, 0, None)),
        shrd * v0 / 100.0,
        pot * np.exp(-shdc / 20.0),
        rhlo * np.clip(pot, 0, None) / 100.0,
        ir_cold - ir_cold3,
        ir_sd,
        np.log1p(np.clip(ohc, 0, None)),
        d200 / 10.0,
        np.abs(tlat),
        (v0 >= 35) & (v0 <= 100),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
    ]).astype(np.float64)
    return np.hstack([x, extra])


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fi = np.where(np.isnan(f), med, f)
    lo = np.percentile(fi, 1, axis=0)
    hi = np.percentile(fi, 99, axis=0)
    fi = np.clip(fi, lo, hi)
    mu = fi.mean(axis=0)
    sd = fi.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    lr = LogisticRegression(C=0.05, max_iter=5000)
    lr.fit((fi - mu) / sd, y)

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
            n_iter_no_change=30,
            random_state=seed,
        )
        gb.fit(f, y)
        gbs.append(gb)
    return {"med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "lr": lr, "gbs": gbs}


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    fi = np.where(np.isnan(f), model["med"], f)
    fi = np.clip(fi, model["lo"], model["hi"])
    p_lr = model["lr"].predict_proba((fi - model["mu"]) / model["sd"])[:, 1]
    p_gb = np.mean([gb.predict_proba(f)[:, 1] for gb in model["gbs"]], axis=0)
    p = 0.5 * p_lr + 0.5 * p_gb
    return np.clip(p, 0.0, 1.0)
