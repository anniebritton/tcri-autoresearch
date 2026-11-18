"""Rapid-intensification probability: blend of gradient boosting and two logistic models.

Physically motivated features (potential-intensity headroom, recent intensity trend,
shear, moisture, SHIPS-RII style inner-core infrared structure) are added to the raw
SHIPS-style predictors. Regularized histogram gradient boosting, an L2 logistic
regression on all predictors, and an L2 logistic regression on a compact RII-style
predictor set are fitted. Boosting configuration and the non-negative blend weights
are chosen by repeated stratified cross-validation on the fitting data to minimise
the Brier score.
"""

from __future__ import annotations

import itertools

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ITER_GRID = (150, 300, 500, 800)
LEAF_GRID = (30, 80)
WEIGHT_STEPS = np.linspace(0.0, 1.0, 21)
N_SEEDS = 5


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _fill(a, b):
    return np.where(np.isnan(a), b, a)


def _curated(x, names):
    """Compact RII-style predictor set (physical units)."""
    c = lambda n: _col(x, names, n)
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    shdc = c("SHDC_h+000") / 10.0
    shrd = c("SHRD_h+000") / 10.0
    shrs = c("SHRS_h+000") / 10.0
    rhmd = c("RHMD_h+000")
    rhlo = c("RHLO_h+000")
    ohc = c("NOHC_h+000")
    sst = _fill(c("DSST_h+000"), c("NSST_h+000")) / 10.0
    d200 = c("D200_h+000") / 10.0
    z850 = c("Z850_h+000") / 10.0
    ir_sd = _fill(c("IRM1_p03"), c("IRM3_p03")) / 10.0
    ir_sd2 = _fill(c("IRM1_p05"), c("IRM3_p05")) / 10.0
    ir_m = _fill(c("IRM1_p02"), c("IRM3_p02")) / 10.0
    ir_p30 = _fill(c("IRM1_p08"), c("IRM3_p08"))
    ir_p50 = _fill(c("IRM1_p10"), c("IRM3_p10"))
    ir_eye = _fill(c("IRM1_p12"), c("IRM3_p12")) / 10.0
    ir_ring = _fill(c("IRM1_p15"), c("IRM3_p15")) / 10.0
    ir_trend = (c("IRM1_p02") - c("IRM3_p02")) / 10.0
    pw_dry = c("PW19_h+000")
    tpw = c("PW01_h+000") / 10.0
    epos = c("EPOS_h+000") / 10.0
    land = c("distance_to_land_km")
    dv12 = v0 - v12
    dv6 = _fill(v0 - v6, dv12 / 2.0)
    pot = vmpi - v0
    return np.column_stack([
        v0, v0 ** 2 / 100.0, pot, pot / np.maximum(vmpi, 1.0), dv6, dv12,
        np.log1p(np.maximum(shdc, 0.0)), np.log1p(np.maximum(shrd, 0.0)), shrs,
        (rhmd + rhlo) / 2.0, rhmd, np.log1p(np.maximum(ohc, 0.0)), sst, d200, z850,
        ir_sd, ir_sd2, ir_m, ir_p30, ir_p50, ir_eye - ir_ring, ir_trend,
        pw_dry, tpw, epos, np.log1p(np.maximum(land, 0.0)),
        pot / (1.0 + shdc), np.isnan(ir_sd).astype(float),
    ])


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        cur = _curated(x, names)
        v0 = _col(x, names, "init_intensity_kt")
        vmpi = _col(x, names, "VMPI_h+000")
        extra = np.column_stack([v0 * (vmpi - v0)])
        full = np.hstack([x, cur, extra])
    return _clean(full), _clean(cur)


def _hgb(n_iter, leaf, seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=leaf,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _logit(c):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _clean(z):
    return np.where(np.isfinite(z), z, np.nan)


def fit(fit_x, fit_y, feature_names):
    z, zc = _features(fit_x, feature_names)
    y = np.asarray(fit_y, dtype=int)
    n_splits = 5 if min(np.bincount(y, minlength=2)) >= 10 else 2
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=2, random_state=0)

    oof_h = {(k, l): [] for k in ITER_GRID for l in LEAF_GRID}
    oof_l, oof_c, ys = [], [], []
    for tr, te in cv.split(z, y):
        ys.append(y[te])
        for l in LEAF_GRID:
            m = _hgb(max(ITER_GRID), l).fit(z[tr], y[tr])
            stages = list(m.staged_predict_proba(z[te]))
            for k in ITER_GRID:
                oof_h[(k, l)].append(stages[k - 1][:, 1])
        oof_l.append(_logit(0.05).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1])
        oof_c.append(_logit(0.3).fit(zc[tr], y[tr]).predict_proba(zc[te])[:, 1])
    yy = np.concatenate(ys)
    pl = np.concatenate(oof_l)
    pc = np.concatenate(oof_c)

    best = (np.inf, None, None)
    for key, parts in oof_h.items():
        ph = np.concatenate(parts)
        for wh, wl in itertools.product(WEIGHT_STEPS, WEIGHT_STEPS):
            if wh + wl > 1.0 + 1e-9:
                continue
            wc = 1.0 - wh - wl
            s = np.mean((wh * ph + wl * pl + wc * pc - yy) ** 2)
            if s < best[0]:
                best = (s, key, (wh, wl, wc))
    _, (n_iter, leaf), w = best

    hgbs = [_hgb(n_iter, leaf, seed).fit(z, y) for seed in range(N_SEEDS)] if w[0] > 0 else []
    logit = _logit(0.05).fit(z, y)
    logit_c = _logit(0.3).fit(zc, y)
    return {"hgb": hgbs, "logit": logit, "logit_c": logit_c,
            "w": tuple(float(v) for v in w)}


def predict(model, x, feature_names):
    z, zc = _features(x, feature_names)
    wh, wl, wc = model["w"]
    p = wl * model["logit"].predict_proba(z)[:, 1] + wc * model["logit_c"].predict_proba(zc)[:, 1]
    if model["hgb"]:
        ph = np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0)
        p = p + wh * ph
    return np.clip(p, 0.0, 1.0)
