"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated predictors (recent intensity change, intensification potential,
shear, moisture, ocean heat, inner-core convection) are added to the raw columns.
A histogram gradient-boosting model (native NaN handling), a regularised logistic
regression, an additive spline logistic model on a curated predictor set, a
NaN-aware random forest (a lower-variance, differently biased tree member) and an
extremely randomised trees forest are fitted;
their blend weights are chosen from out-of-fold Brier scores on contiguous folds
(roughly storm-grouped), shrunk toward equal weights. The boosting tree size and length
are also chosen on those folds rather than by a random early-stopping split.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer


def _col(x, idx, name, scale=1.0):
    j = idx.get(name)
    if j is None:
        return np.full(len(x), np.nan)
    return x[:, j] * scale


def _engineered(x, feature_names):
    idx = {n: i for i, n in enumerate(feature_names)}
    v0 = _col(x, idx, "init_intensity_kt")
    v6 = _col(x, idx, "intensity_6h_before_kt")
    v12 = _col(x, idx, "intensity_12h_before_kt")
    vmpi = _col(x, idx, "VMPI_h+000")
    shdc = _col(x, idx, "SHDC_h+000", 0.1)
    shrd = _col(x, idx, "SHRD_h+000", 0.1)
    rhlo = _col(x, idx, "RHLO_h+000")
    rhmd = _col(x, idx, "RHMD_h+000")
    ohc = _col(x, idx, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, idx, "COHC_h+000"), ohc)
    sst = _col(x, idx, "DSST_h+000", 0.1)
    ir_sd = _col(x, idx, "IRM1_p05", 0.1)
    ir_sd = np.where(np.isnan(ir_sd), _col(x, idx, "IRM3_p05", 0.1), ir_sd)
    ir_cold = _col(x, idx, "IRM1_p09")
    ir_cold = np.where(np.isnan(ir_cold), _col(x, idx, "IRM3_p09"), ir_cold)
    ir_mean = _col(x, idx, "IRM1_p02", 0.1)
    ir_mean = np.where(np.isnan(ir_mean), _col(x, idx, "IRM3_p02", 0.1), ir_mean)
    d200 = _col(x, idx, "D200_h+000", 0.1)
    z850 = _col(x, idx, "Z850_h+000", 0.1)
    lat = _col(x, idx, "init_lat")
    land = _col(x, idx, "distance_to_land_km")
    basin = _col(x, idx, "basin_is_al")
    pw = _col(x, idx, "PW21_h+000", 0.1)
    ir_cold30 = _col(x, idx, "IRM1_p08")
    ir_cold30 = np.where(np.isnan(ir_cold30), _col(x, idx, "IRM3_p08"), ir_cold30)
    ir_core_sd = _col(x, idx, "IRM1_p03", 0.1)
    ir_core_sd = np.where(np.isnan(ir_core_sd), _col(x, idx, "IRM3_p03", 0.1), ir_core_sd)
    epos = _col(x, idx, "EPOS_h+000", 0.1)
    twac = _col(x, idx, "TWAC_h+000", 0.1)
    shrg = _col(x, idx, "SHRG_h+000", 0.1)
    u200 = _col(x, idx, "U200_h+000", 0.1)
    # Inner-core IR structure: warm eye versus cold eyewall ring signals eye formation.
    eye_max = _col(x, idx, "IRM1_p12", 0.1)
    eye_max = np.where(np.isnan(eye_max), _col(x, idx, "IRM3_p12", 0.1), eye_max)
    ring_min = _col(x, idx, "IRM1_p15", 0.1)
    ring_min = np.where(np.isnan(ring_min), _col(x, idx, "IRM3_p15", 0.1), ring_min)
    eye_mean = _col(x, idx, "IRM1_p13", 0.1)
    eye_mean = np.where(np.isnan(eye_mean), _col(x, idx, "IRM3_p13", 0.1), eye_mean)
    # Cloud-top cooling between the 3 h and 1.5 h images (deepening convection).
    ir_trend = _col(x, idx, "IRM1_p02", 0.1) - _col(x, idx, "IRM3_p02", 0.1)
    cold_trend = _col(x, idx, "IRM1_p08") - _col(x, idx, "IRM3_p08")
    dv12 = v0 - v12
    dv6 = v0 - v6
    accel = dv6 - (v6 - v12)
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    return np.column_stack([
        dv12, dv6, pot, v0, v0 ** 2 / 100.0, shdc, shrd, shdc * np.clip(pot, 0, None) / 100.0,
        rhlo, rhmd, ohc, sst, ir_sd, ir_cold, ir_mean, d200, z850, np.abs(lat),
        np.log1p(np.clip(land, 0, None)), basin, pw,
        ir_cold30, ir_core_sd, epos, twac, shrg, u200,
        np.clip(pot, 0, None) ** 2 / 100.0, dv12 * np.clip(pot, 0, None) / 100.0,
        rhmd * np.clip(pot, 0, None) / 100.0,
        eye_max - ring_min, eye_mean, ir_trend, cold_trend, accel,
    ])


class _Model:
    def __init__(self, hgb, lr_center, lr_scale, lr, weight, spl=None, rf=None, et=None):
        self.rf = rf
        self.et = et
        self.hgb = hgb
        self.lr_center = lr_center
        self.lr_scale = lr_scale
        self.lr = lr
        self.weight = weight
        self.spl = spl
        self.calib = None


_MAX_ITER = 1200
_DEFAULT_ITER = 375
_SEEDS = (0, 1, 2, 3, 4)


# Candidate tree complexities (max_leaf_nodes, min_samples_leaf); the first is the default.
_HGB_SHAPES = ((15, 40), (7, 60), (31, 25))


# Monotone directions for engineered columns with well-established RI relationships
# (SHIPS-RII): recent intensification and intensification potential raise RI odds,
# deep-layer shear lowers them, mid-level moisture and ocean heat raise them.
_MONO = {0: 1, 1: 1, 2: 1, 5: -1, 6: -1, 9: 1, 10: 1}


def _mono_cst(n_raw, n_eng):
    cst = np.zeros(n_raw + n_eng, dtype=int)
    for j, d in _MONO.items():
        cst[n_raw + j] = d
    return cst


def _make_hgb(n_iter=_MAX_ITER, seed=0, shape=_HGB_SHAPES[0], cst=None):
    # No internal early stopping: a random validation split shares storms with the
    # training rows, so the boosting length is chosen on contiguous folds instead.
    return HistGradientBoostingClassifier(
        learning_rate=0.02, max_iter=n_iter, max_leaf_nodes=shape[0],
        min_samples_leaf=shape[1], l2_regularization=1.0, max_features=0.5,
        early_stopping=False, random_state=seed, monotonic_cst=cst,
    )


def _make_rf(seed=0):
    # Deep-ish bagged trees with large leaves: probabilities are leaf frequencies, so
    # they stay well calibrated for a rare outcome and decorrelate from boosting errors.
    return RandomForestClassifier(
        n_estimators=300, min_samples_leaf=25, max_features=0.3, max_samples=0.7,
        n_jobs=-1, random_state=seed,
    )


def _make_et(seed=0):
    # Randomised split thresholds give smoother, more decorrelated leaf probabilities
    # than the bootstrap forest, adding a further low-variance member to the blend.
    return ExtraTreesClassifier(
        n_estimators=400, min_samples_leaf=20, max_features=0.4,
        n_jobs=-1, random_state=seed,
    )


def _predict_hgb(hgb, xf):
    return np.mean([m.predict_proba(xf)[:, 1] for m in hgb], axis=0)


def _lr_prep(e, center, scale):
    z = (e - center) / scale
    z = np.where(np.isnan(z), 0.0, z)
    return np.clip(z, -5.0, 5.0)


def _fit_lr(e, y):
    center = np.nanmedian(e, axis=0)
    center = np.where(np.isnan(center), 0.0, center)
    scale = np.nanstd(e, axis=0)
    scale = np.where(~np.isfinite(scale) | (scale < 1e-9), 1.0, scale)
    lr = LogisticRegression(C=0.1, max_iter=2000)
    lr.fit(_lr_prep(e, center, scale), y)
    return center, scale, lr


def _fit_spline(e, y, center, scale):
    """Additive logistic model: per-predictor cubic splines with strong ridge penalty."""
    spl = make_pipeline(
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="constant"),
        LogisticRegression(C=0.02, max_iter=3000),
    )
    spl.fit(_lr_prep(e, center, scale), y)
    return spl


def _simplex_grid(k, step=0.1):
    n = int(round(1.0 / step))
    out = []

    def rec(prefix, left):
        if len(prefix) == k - 1:
            out.append(prefix + [left])
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i)

    rec([], n)
    return np.array(out, dtype=float) / n


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _apply_calib(ab, p):
    return 1.0 / (1.0 + np.exp(-(ab[0] * _logit(p) + ab[1])))


def _platt(p, y):
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(p)[:, None], y)
    return np.array([lr.coef_[0, 0], lr.intercept_[0]])


def _fit_calib(p, y):
    """Platt recalibration of the blended probability, kept only if it helps out of fold.

    Averaging members pulls probabilities toward the middle; a logit-linear map fitted
    on the out-of-fold blend can restore sharpness. Its benefit is checked on a second
    contiguous split of those out-of-fold rows, and the slope and offset are shrunk
    halfway toward the identity map.
    """
    if len(np.unique(y)) < 2:
        return None
    raw, cal = 0.0, 0.0
    for tr, te in KFold(n_splits=5, shuffle=False).split(p):
        if len(np.unique(y[tr])) < 2:
            return None
        ab = 0.5 * _platt(p[tr], y[tr]) + 0.5 * np.array([1.0, 0.0])
        raw += np.sum((p[te] - y[te]) ** 2)
        cal += np.sum((_apply_calib(ab, p[te]) - y[te]) ** 2)
    if cal >= raw:
        return None
    return 0.5 * _platt(p, y) + 0.5 * np.array([1.0, 0.0])


def fit(fit_x, fit_y, feature_names):
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    feature_names = list(feature_names)
    e = _engineered(x, feature_names)
    xf = np.column_stack([x, e])
    cst = _mono_cst(x.shape[1], e.shape[1])

    if len(np.unique(y)) < 2:
        return _Model(None, None, None, float(np.mean(y)), 0.0)

    weight = np.array([0.4, 0.15, 0.15, 0.15, 0.15])
    calib = None
    n_iter = _DEFAULT_ITER
    shape = _HGB_SHAPES[0]
    if len(y) >= 200:
        oof = np.full((len(y), 5), np.nan)
        staged = np.full((len(_HGB_SHAPES), _MAX_ITER, len(y)), np.nan, dtype=np.float32)
        for tr, te in KFold(n_splits=5, shuffle=False).split(x):
            if len(np.unique(y[tr])) < 2:
                continue
            for g, sh in enumerate(_HGB_SHAPES):
                h = _make_hgb(shape=sh, cst=cst).fit(xf[tr], y[tr])
                for k, p in enumerate(h.staged_predict_proba(xf[te])):
                    staged[g, k, te] = p[:, 1]
            c, s, lr = _fit_lr(e[tr], y[tr])
            z = _lr_prep(e[te], c, s)
            oof[te, 1] = lr.predict_proba(z)[:, 1]
            oof[te, 2] = _fit_spline(e[tr], y[tr], c, s).predict_proba(z)[:, 1]
            oof[te, 3] = _make_rf().fit(xf[tr], y[tr]).predict_proba(xf[te])[:, 1]
            oof[te, 4] = _make_et().fit(xf[tr], y[tr]).predict_proba(xf[te])[:, 1]
        seen = np.isfinite(staged[0, 0])
        if seen.sum() > 100:
            # Choose tree complexity and boosting length jointly on contiguous-fold Brier.
            err = np.array([np.mean((sg[:, seen] - y[seen]) ** 2, axis=1) for sg in staged])
            err[:, :49] = np.inf
            g, k = np.unravel_index(int(np.argmin(err)), err.shape)
            shape = _HGB_SHAPES[g]
            n_iter = int(k + 1)
            oof[:, 0] = staged[g, n_iter - 1]
        ok = np.all(np.isfinite(oof), axis=1)
        if ok.sum() > 100:
            grid = _simplex_grid(oof.shape[1])
            briers = np.mean((oof[ok] @ grid.T - y[ok][:, None]) ** 2, axis=0)
            # Shrink the out-of-fold optimum halfway toward equal weights.
            weight = 0.5 * grid[int(np.argmin(briers))] + 0.5 / oof.shape[1]
            calib = _fit_calib(oof[ok] @ weight, y[ok])

    # The length was chosen on folds holding 4/5 of the rows; the full fit sees 5/4 as
    # many, so it supports proportionally more boosting rounds at the same learning rate.
    n_iter = min(_MAX_ITER, int(round(n_iter * 1.25)))
    hgb = [_make_hgb(n_iter, seed, shape, cst).fit(xf, y) for seed in _SEEDS]
    c, s, lr = _fit_lr(e, y)
    spl = _fit_spline(e, y, c, s)
    rf = _make_rf().fit(xf, y)
    et = _make_et().fit(xf, y)
    model = _Model(hgb, c, s, lr, weight, spl, rf, et)
    model.calib = calib
    return model


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if model.hgb is None:
        return np.full(len(x), model.lr)
    feature_names = list(feature_names)
    e = _engineered(x, feature_names)
    xf = np.column_stack([x, e])
    ph = _predict_hgb(model.hgb, xf)
    z = _lr_prep(e, model.lr_center, model.lr_scale)
    pl = model.lr.predict_proba(z)[:, 1]
    ps = model.spl.predict_proba(z)[:, 1]
    pr = model.rf.predict_proba(xf)[:, 1]
    pe = model.et.predict_proba(xf)[:, 1]
    w = model.weight
    p = w[0] * ph + w[1] * pl + w[2] * ps + w[3] * pr + w[4] * pe
    calib = getattr(model, "calib", None)
    if calib is not None:
        p = _apply_calib(calib, p)
    return np.clip(p, 0.0, 1.0)
