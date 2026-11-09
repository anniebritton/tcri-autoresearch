"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived features (recent intensity change, intensification
potential relative to MPI, shear and its direction, inner-core convection and
IR eye-ring contrast, SST excess over 26 C) are added to the raw
SHIPS-style predictors. A histogram gradient-boosting classifier (native NaN
handling, early stopping on log loss) is averaged with an L2-regularised logistic
regression on robustly clipped, standardised features. The boosting component is
bagged over several seeds (different early-stopping splits and column subsamples)
to reduce variance. The two components are combined by a stacking logistic
regression on their logits, fitted to out-of-fold predictions from storm-disjoint
folds (basin by calendar window), which learns the blend weights and recalibrates
the combined probability at the same time. A third stacked component, an additive
spline logistic regression on curated SHIPS-RII-style predictors, supplies smooth
nonlinear effects; the stacker decides out of fold how much to trust it. Its knots
sit at quantiles so that skewed predictors get flexibility where the data are dense.
The stacker also sees hinge terms in initial intensity, so blend calibration can
differ between weak, moderate and strong storms, plus basin, near-land and
strong-shear regime terms. The number of boosting rounds is chosen on the same storm-disjoint
folds instead of by early stopping on a random row split.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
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
    ir_core_max = _col(x, names, "IRM1_p12") / 10.0
    ir_core_mean = _col(x, names, "IRM1_p13") / 10.0
    ir_ring_min = _col(x, names, "IRM1_p15") / 10.0
    ir_ring_mean = _col(x, names, "IRM1_p16") / 10.0
    ir3_ring_min = _col(x, names, "IRM3_p15") / 10.0
    sst = _col(x, names, "NSST_h+000") / 10.0
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    ir3_sd = _col(x, names, "IRM3_p03") / 10.0
    ir_cold50 = _col(x, names, "IRM1_p10")
    ir3_cold50 = _col(x, names, "IRM3_p10")
    ohc_clim = _col(x, names, "XOHC_h+000")
    sst_clim = _col(x, names, "XNST_h+000") / 10.0
    twxc = _col(x, names, "TWXC_h+000") / 10.0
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
            # Inner-core IR structure: warm eye against a cold surrounding ring.
            ir_core_max - ir_ring_min,
            ir_core_mean - ir_ring_mean,
            ir_ring_min - ir3_ring_min,
            # Ocean energy above the 26 C threshold and shear direction components.
            sst - 26.0,
            shdc * np.sin(sddc),
            shdc * np.cos(sddc),
            # Organising convection: falling IR spread and growing deep-cold cover
            # between the 3 h and 1.5 h images.
            ir_sd - ir3_sd,
            ir_cold50 - ir3_cold50,
            # Ocean anomalies relative to climatology, and the analysed vortex
            # (m/s converted to kt) against best-track intensity.
            ohc - ohc_clim,
            sst - sst_clim,
            1.944 * twxc - v0,
        ])
    return np.column_stack([x, extra])


# Raw columns plus derived-feature offsets used by the additive spline model.
_GAM_RAW = ["init_intensity_kt", "SHDC_h+000", "RHLO_h+000", "RHMD_h+000", "D200_h+000",
            "IRM1_p03", "IRM1_p09", "PW01_h+000", "SHRG_h+000", "CFLX_h+000"]
_GAM_EXTRA = [0, 1, 3, 4, 5, 9, 13, 15, 17, 23, 24, 27]


def _gam_features(f, feature_names):
    names = list(feature_names)
    n_raw = len(names)
    cols = [names.index(c) for c in _GAM_RAW if c in names]
    cols += [n_raw + k for k in _GAM_EXTRA]
    return f[:, cols]


class Gam:
    """Additive spline logistic regression on curated SHIPS-RII-style predictors."""

    def __init__(self, g, y):
        med = np.nanmedian(g, axis=0)
        self.med = np.where(np.isnan(med), 0.0, med)
        filled = np.where(np.isnan(g), self.med, g)
        self.lo = np.percentile(filled, 1, axis=0)
        self.hi = np.percentile(filled, 99, axis=0)
        self.pipe = make_pipeline(
            SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
            StandardScaler(),
            LogisticRegression(C=0.03, max_iter=5000),
        )
        self.pipe.fit(self.input(g), y)

    def input(self, g):
        g = np.where(np.isnan(g), self.med, g)
        return np.clip(g, self.lo, self.hi)

    def predict(self, g):
        return self.pipe.predict_proba(self.input(g))[:, 1]


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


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
        self.stack = None
        self.gam = None

    def linear_input(self, f):
        f = np.where(np.isnan(f), self.med, f)
        f = np.clip(f, self.lo, self.hi)
        return (f - self.mu) / self.sd


def _groups(fit_x, feature_names):
    """Pseudo-storm groups: basin by 8-day calendar window.

    Consecutive forecasts of one storm are strongly correlated, so holding out
    whole calendar windows keeps each storm on one side of a split.
    """
    names = list(feature_names)
    doy = np.nan_to_num(_col(fit_x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(fit_x, names, "basin_is_al"), nan=0.0)
    return (basin * 100 + np.floor(doy / 8.0)).astype(int)


_N_BAG = 7


def _make_gbm(seed, n_iter=None):
    """Bagged boosting member.

    With ``n_iter`` given, the number of rounds is fixed (chosen on
    storm-disjoint folds); otherwise it falls back to early stopping on a
    random row split, which shares storms with the training rows.
    """
    if n_iter is not None:
        return HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=int(n_iter), max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=1.0, max_features=0.5,
            early_stopping=False, random_state=seed,
        )
    return HistGradientBoostingClassifier(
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


def _tune_rounds(f, y, splits, max_iter=800):
    """Boosting rounds minimising storm-disjoint out-of-fold log loss."""
    loss = np.zeros(max_iter)
    count = np.zeros(max_iter)
    for k, (tr, te) in enumerate(splits):
        g = _make_gbm(500 + k, max_iter).fit(f[tr], y[tr])
        for i, p in enumerate(g.staged_predict_proba(f[te])):
            q = np.clip(p[:, 1], 1e-6, 1.0 - 1e-6)
            loss[i] += -np.sum(y[te] * np.log(q) + (1 - y[te]) * np.log(1.0 - q))
            count[i] += len(te)
    if count[0] == 0:
        return None
    # Only rounds every fold reached; smooth to avoid chasing noise.
    n = int(np.argmin(count < count[0])) if np.any(count < count[0]) else max_iter
    curve = loss[:n] / count[:n]
    # Moving average normalised by the in-range window, so edges are not biased.
    w = np.ones(min(21, n))
    curve = np.convolve(curve, w, mode="same") / np.convolve(np.ones(n), w, mode="same")
    return int(np.clip(np.argmin(curve) + 1, 30, max_iter))


def _fit_linear(f, y):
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
    return lr, med, lo, hi, mu, sd


def _stack_input(probs, f, feature_names):
    """Component logits plus a coarse intensity-regime basis for the stacker.

    RI base rates and the reliability of each component differ between weak,
    moderate and strong storms, so the stacker gets hinge terms in initial
    intensity (scaled to tens of knots) to recalibrate per regime.
    """
    names = list(feature_names)
    v0 = np.nan_to_num(_col(f, names, "init_intensity_kt"), nan=50.0)
    hinges = [np.maximum(v0 - k, 0.0) / 10.0 for k in (35.0, 65.0, 95.0)]
    # Regime terms where base rates and component reliability also shift:
    # basin, imminent land interaction, and strong deep-layer shear.
    basin = np.nan_to_num(_col(f, names, "basin_is_al"), nan=0.5)
    land = np.nan_to_num(_col(f, names, "distance_to_land_km"), nan=500.0)
    near_land = np.clip(300.0 - land, 0.0, 300.0) / 100.0
    shdc = np.nan_to_num(_col(f, names, "SHDC_h+000") / 10.0, nan=15.0)
    shear_hi = np.clip(shdc - 15.0, 0.0, 30.0) / 10.0
    return np.column_stack([_logit(probs)] + hinges + [v0 / 10.0, basin, near_land, shear_hi])


def _components(model, f, feature_names):
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbms], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    p_gam = model.gam.predict(_gam_features(f, feature_names))
    return p_gbm, p_lr, p_gam


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    f = _features(fit_x, feature_names)

    groups = _groups(fit_x, feature_names)
    n_splits = int(min(5, len(np.unique(groups))))
    ok = n_splits >= 2 and np.bincount(y, minlength=2).min() >= 2 * n_splits
    splits = list(GroupKFold(n_splits=n_splits).split(f, y, groups)) if ok else []
    ok = ok and all(len(np.unique(y[tr])) == 2 for tr, _ in splits)
    # Boosting rounds chosen on storm-disjoint folds rather than a random
    # row split that leaks neighbouring forecasts of the same storm.
    n_iter = _tune_rounds(f, y, splits) if ok else None
    # Fixed rounds were tuned on 80% of the data; scale up slightly for 100%.
    n_full = None if n_iter is None else int(round(n_iter * 1.1))

    gbms = [_make_gbm(seed, n_full).fit(f, y) for seed in range(_N_BAG)]
    model = Model(gbms, *_fit_linear(f, y), 0.6)
    model.gam = Gam(_gam_features(f, feature_names), y)

    # Out-of-fold component predictions on storm-disjoint folds feed a
    # stacking logistic regression that sets blend weights and calibration.
    if ok:
        oof = np.zeros((len(y), 3))
        for k, (tr, te) in enumerate(splits):
            # Same bag size as the final model, so the stacker calibrates an
            # ensemble with the same sharpness as the one it is applied to.
            sub = Model([_make_gbm(100 + 10 * k + s, n_iter).fit(f[tr], y[tr])
                         for s in range(_N_BAG)],
                        *_fit_linear(f[tr], y[tr]), 0.6)
            sub.gam = Gam(_gam_features(f[tr], feature_names), y[tr])
            oof[te, 0], oof[te, 1], oof[te, 2] = _components(sub, f[te], feature_names)
        z = _stack_input(oof, f, feature_names)
        stack = LogisticRegression(C=1.0, max_iter=2000)
        stack.fit(z, y)
        p_stack = stack.predict_proba(z)[:, 1]
        p_blend = 0.6 * oof[:, 0] + 0.4 * oof[:, 1]
        # Keep the stacker only if it beats the fixed blend out of fold.
        if np.mean((p_stack - y) ** 2) < np.mean((p_blend - y) ** 2):
            model.stack = stack
    return model


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p_gbm, p_lr, p_gam = _components(model, f, feature_names)
    if model.stack is not None:
        z = _stack_input(np.column_stack([p_gbm, p_lr, p_gam]), f, feature_names)
        p = model.stack.predict_proba(z)[:, 1]
    else:
        p = model.w * p_gbm + (1.0 - model.w) * p_lr
    return np.clip(np.nan_to_num(p, nan=0.1), 0.0, 1.0)
