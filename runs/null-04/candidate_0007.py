"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity trend, potential intensity
headroom, shear and ocean summaries, satellite eye and convective-trend signals) are added to the raw columns. A regularised
histogram gradient-boosting classifier and an L2 logistic regression on standardised,
clipped, median-imputed inputs are fitted separately; a random forest on the
median-imputed inputs adds a third, more diverse member, extremely randomised trees
add a fourth, smoother member, and the four probabilities are averaged with fixed
weights.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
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
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhmd = _col(x, names, "RHMD_h+000")
    rhlo = _col(x, names, "RHLO_h+000")
    nohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    pw = _col(x, names, "PW01_h+000") / 10.0
    tb_core = _col(x, names, "IRM1_p13") / 10.0
    tb_ring_min = _col(x, names, "IRM1_p15") / 10.0
    tb_ring = _col(x, names, "IRM1_p16") / 10.0
    tb_ring3 = _col(x, names, "IRM3_p16") / 10.0
    tb_mean = _col(x, names, "IRM1_p02") / 10.0
    tb_mean3 = _col(x, names, "IRM3_p02") / 10.0
    cold30 = _col(x, names, "IRM1_p08")
    cold30_3 = _col(x, names, "IRM3_p08")
    d200 = _col(x, names, "D200_h+000")
    z850 = _col(x, names, "Z850_h+000")
    lat = _col(x, names, "init_lat")
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = vmpi - v0
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            pot,
            pot / np.maximum(vmpi, 1.0),
            shdc * np.clip(pot, 0, None),
            np.log1p(np.clip(shdc, 0, None)),
            np.log1p(np.clip(shrd, 0, None)),
            np.log1p(np.clip(nohc, 0, None)),
            sst - 26.0,
            (rhmd + rhlo) / 2.0,
            ir_sd,
            ir_cold - ir_cold3,
            pw,
            (v0 >= 35) & (v0 <= 100),
            # Eye signal: warm core relative to the coldest eyewall cloud tops.
            tb_core - tb_ring_min,
            tb_core - tb_ring,
            # Convective trend over the 1.5 h between GOES images.
            tb_ring - tb_ring3,
            tb_mean - tb_mean3,
            cold30 - cold30_3,
            # Shear acting on the vortex scales with how weak the storm is.
            shdc / np.maximum(v0, 15.0),
            # Upper divergence and low-level spin together signal organised outflow.
            d200 * np.clip(z850, 0, None) / 100.0,
            np.abs(lat),
        ]).astype(np.float64)
    return np.hstack([x, extra])


class _Model:
    def __init__(self, gbms, lr, rf, et, med, mu, sd, lo, hi, w):
        self.gbms = gbms
        self.et = et
        self.rf = rf
        self.lr = lr
        self.med = med
        self.mu = mu
        self.sd = sd
        self.lo = lo
        self.hi = hi
        self.w = w

    def _linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        f = np.clip(f, self.lo, self.hi)
        return (f - self.mu) / self.sd

    def predict(self, f):
        f = np.where(np.isfinite(f), f, np.nan)
        p_gb = np.mean([g.predict_proba(f)[:, 1] for g in self.gbms], axis=0)
        p_lr = self.lr.predict_proba(self._linear_input(f))[:, 1]
        filled = np.where(np.isnan(f), self.med, f)
        p_rf = self.rf.predict_proba(filled)[:, 1]
        p_et = self.et.predict_proba(filled)[:, 1]
        w_gb, w_lr, w_rf, w_et = self.w
        return w_gb * p_gb + w_lr * p_lr + w_rf * p_rf + w_et * p_et


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    f = np.where(np.isfinite(f), f, np.nan)
    y = np.asarray(fit_y).astype(int)

    gbms = []
    for seed in range(5):
        g = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=False,
            random_state=seed,
        )
        g.fit(f, y)
        gbms.append(g)

    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isnan(f), med, f)
    lo = np.percentile(filled, 1, axis=0)
    hi = np.percentile(filled, 99, axis=0)
    clipped = np.clip(filled, lo, hi)
    mu = clipped.mean(axis=0)
    sd = clipped.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    lr = LogisticRegression(C=0.05, max_iter=5000)
    lr.fit((clipped - mu) / sd, y)

    rf = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=0,
    )
    rf.fit(filled, y)
    rf.n_jobs = 1

    et = ExtraTreesClassifier(
        n_estimators=500,
        min_samples_leaf=10,
        max_features=0.4,
        n_jobs=-1,
        random_state=0,
    )
    et.fit(filled, y)
    et.n_jobs = 1

    return _Model(gbms, lr, rf, et, med, mu, sd, lo, hi, (0.4, 0.25, 0.2, 0.15))


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p = model.predict(f)
    return np.clip(p, 0.0, 1.0)
