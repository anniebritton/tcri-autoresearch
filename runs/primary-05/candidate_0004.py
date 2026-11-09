"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived features (recent intensity change, intensification
potential relative to MPI, shear, inner-core convection) are added to the raw
SHIPS-style predictors. A histogram gradient-boosting classifier (native NaN
handling, early stopping on log loss) is averaged with an L2-regularised logistic
regression on robustly clipped, standardised features. The boosting component is
bagged over several seeds (different early-stopping splits and column subsamples)
to reduce variance. A third component, a spline (additive) logistic regression on a
curated set of SHIPS-RII-style predictors, adds smooth nonlinear effects that
neither the trees nor the linear model capture well.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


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
        ])
    return np.column_stack([x, extra])


# Raw columns plus derived-feature offsets used by the additive spline model.
_GAM_RAW = ["init_intensity_kt", "SHDC_h+000", "RHLO_h+000", "RHMD_h+000", "D200_h+000",
            "IRM1_p03", "IRM1_p09", "PW01_h+000"]
_GAM_EXTRA = [1, 3, 4, 9, 13, 15]


def _gam_features(f, feature_names):
    names = list(feature_names)
    n_raw = len(names)
    cols = [names.index(c) for c in _GAM_RAW if c in names]
    cols += [n_raw + k for k in _GAM_EXTRA]
    return f[:, cols]


class Model:
    def __init__(self, gbms, lr, med, lo, hi, mu, sd, w):
        self.gam = None
        self.gam_med = None
        self.gam_lo = None
        self.gam_hi = None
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

    def gam_input(self, g):
        g = np.where(np.isnan(g), self.gam_med, g)
        return np.clip(g, self.gam_lo, self.gam_hi)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    f = _features(fit_x, feature_names)

    gbms = []
    for seed in range(7):
        gbm = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=800,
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

    model = Model(gbms, lr, med, lo, hi, mu, sd, 0.6)

    g = _gam_features(f, feature_names)
    gam_med = np.nanmedian(g, axis=0)
    model.gam_med = np.where(np.isnan(gam_med), 0.0, gam_med)
    g = np.where(np.isnan(g), model.gam_med, g)
    model.gam_lo = np.percentile(g, 1, axis=0)
    model.gam_hi = np.percentile(g, 99, axis=0)
    gam = make_pipeline(
        SplineTransformer(n_knots=5, degree=3, knots="uniform", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=5000),
    )
    gam.fit(model.gam_input(g), y)
    model.gam = gam
    return model


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbms], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    p_gam = model.gam.predict_proba(model.gam_input(_gam_features(f, feature_names)))[:, 1]
    p = 0.55 * p_gbm + 0.15 * p_lr + 0.30 * p_gam
    return np.clip(np.nan_to_num(p, nan=0.1), 0.0, 1.0)
