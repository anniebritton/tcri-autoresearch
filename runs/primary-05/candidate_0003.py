"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived features (recent intensity change, intensification
potential relative to MPI, shear, inner-core convection) are added to the raw
SHIPS-style predictors. A histogram gradient-boosting classifier (native NaN
handling, early stopping on log loss) is averaged with an L2-regularised logistic
regression on robustly clipped, standardised features. The boosting component is
bagged over several seeds (different early-stopping splits and column subsamples)
to reduce variance, alternating a deeper and a shallower, more regularised
configuration for diversity.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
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
    rhmd = _col(x, names, "RHMD_h+000")
    rhlo = _col(x, names, "RHLO_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    d200 = _col(x, names, "D200_h+000")
    ir1_mean = _col(x, names, "IRM1_p02") / 10.0
    ir3_mean = _col(x, names, "IRM3_p02") / 10.0
    ir3_cold = _col(x, names, "IRM3_p09")
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    core_t = _col(x, names, "IRM1_p13") / 10.0
    ring_min = _col(x, names, "IRM1_p15") / 10.0
    ring_mean = _col(x, names, "IRM1_p16") / 10.0
    tpw_core = _col(x, names, "PW01_h+000") / 10.0
    tpw_dry = _col(x, names, "PW19_h+000")
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    lat = _col(x, names, "init_lat")
    with np.errstate(invalid="ignore", divide="ignore"):
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            v6 - v12,
            vmpi - v0,
            v0 / np.where(vmpi > 0, vmpi, np.nan),
            (vmpi - v0) / np.maximum(shdc, 1.0),
            shdc * np.sign(np.nan_to_num(v0 - 64.0)),
            shdc * shrd,
            (rhmd + rhlo) / 2.0,
            np.log1p(np.maximum(ohc, 0.0)),
            ir_cold - ir_sd,
            d200 / np.maximum(shdc, 1.0),
            np.abs(v0 - 55.0),
            ir1_mean - ir3_mean,
            ir_cold - ir3_cold,
            np.log1p(np.clip(land, 0.0, None)),
            np.cos(2.0 * np.pi * (doy - 250.0) / 365.25),
            core_t - ring_min,
            core_t - ring_mean,
            tpw_core * (1.0 - tpw_dry / 100.0),
            shdc * np.sin(sddc),
            shdc * np.cos(sddc),
            (vmpi - v0) * np.clip(1.0 - shdc / 30.0, 0.0, 1.0),
            (v0 - v12) * np.clip(vmpi - v0, 0.0, None) / 100.0,
            np.abs(lat),
        ])
    return np.column_stack([x, extra])


class Model:
    def __init__(self, gbms, lr, med, lo, hi, mu, sd, w):
        self.gbms = gbms
        self.lr = lr
        self.med = med
        self.lo = lo
        self.hi = hi
        self.mu = mu
        self.sd = sd
        self.w = w

    def linear_input(self, f):
        f = np.where(np.isnan(f), self.med, f)
        f = np.clip(f, self.lo, self.hi)
        return (f - self.mu) / self.sd


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    f = _features(fit_x, feature_names)

    # Two boosting configurations for diversity: the original moderately deep
    # trees, and slower, shallower, more heavily regularised trees.
    gbms = []
    for seed in range(12):
        if seed % 2 == 0:
            params = dict(learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=40,
                          l2_regularization=1.0, max_features=0.5)
        else:
            params = dict(learning_rate=0.02, max_depth=3, max_leaf_nodes=8,
                          min_samples_leaf=80, l2_regularization=3.0, max_features=0.4)
        gbm = HistGradientBoostingClassifier(
            max_iter=1200,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=50,
            scoring="loss",
            random_state=seed,
            **params,
        )
        gbm.fit(f, y)
        gbms.append(gbm)

    med = np.nanmedian(f, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    filled = np.where(np.isnan(f), med, f)
    lo = np.percentile(filled, 1, axis=0)
    hi = np.percentile(filled, 99, axis=0)
    clipped = np.clip(filled, lo, hi)
    mu = clipped.mean(axis=0)
    sd = clipped.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    lr = LogisticRegression(C=0.05, max_iter=5000)
    lr.fit((clipped - mu) / sd, y)

    return Model(gbms, lr, med, lo, hi, mu, sd, 0.6)


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbms], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    p = model.w * p_gbm + (1.0 - model.w) * p_lr
    return np.clip(np.nan_to_num(p, nan=0.1), 0.0, 1.0)
