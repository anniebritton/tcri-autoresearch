"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated predictors (recent intensity change, intensification potential,
shear, moisture, ocean heat, inner-core convection) are added to the raw columns.
A histogram gradient-boosting model (native NaN handling), a regularised logistic
regression and an additive spline logistic model on a curated predictor set are fitted;
their blend weights are chosen from out-of-fold Brier scores on contiguous folds
(roughly storm-grouped), shrunk toward equal weights. The boosting length is also chosen
on those folds rather than by a random early-stopping split.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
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
    # Change over the 1.5 h between the two GOES images: deepening convection
    # (cooling cloud tops, growing cold-cloud fraction) often precedes RI onset.
    d_cold = _col(x, idx, "IRM1_p09") - _col(x, idx, "IRM3_p09")
    d_mean = 0.1 * (_col(x, idx, "IRM1_p02") - _col(x, idx, "IRM3_p02"))
    # Warm eye versus coldest eyewall cloud top.
    eye_max = _col(x, idx, "IRM1_p12", 0.1)
    eye_max = np.where(np.isnan(eye_max), _col(x, idx, "IRM3_p12", 0.1), eye_max)
    ring_min = _col(x, idx, "IRM1_p15", 0.1)
    ring_min = np.where(np.isnan(ring_min), _col(x, idx, "IRM3_p15", 0.1), ring_min)
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    return np.column_stack([
        dv12, dv6, pot, v0, v0 ** 2 / 100.0, shdc, shrd, shdc * np.clip(pot, 0, None) / 100.0,
        rhlo, rhmd, ohc, sst, ir_sd, ir_cold, ir_mean, d200, z850, np.abs(lat),
        np.log1p(np.clip(land, 0, None)), basin, pw,
        ir_cold30, ir_core_sd, epos, twac, shrg, u200,
        np.clip(pot, 0, None) ** 2 / 100.0, dv12 * np.clip(pot, 0, None) / 100.0,
        rhmd * np.clip(pot, 0, None) / 100.0,
        d_cold, d_mean, eye_max - ring_min,
    ])


class _Model:
    def __init__(self, hgb, lr_center, lr_scale, lr, weight, spl=None, stack=None):
        self.stack = stack
        self.hgb = hgb
        self.lr_center = lr_center
        self.lr_scale = lr_scale
        self.lr = lr
        self.weight = weight
        self.spl = spl


_MAX_ITER = 800
_DEFAULT_ITER = 250
_SEEDS = (0, 1, 2)


def _make_hgb(n_iter=_MAX_ITER, seed=0):
    # No internal early stopping: a random validation split shares storms with the
    # training rows, so the boosting length is chosen on contiguous folds instead.
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=n_iter, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=False, random_state=seed,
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


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _fit_stack(oof, y):
    return LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof), y)


def _simplex_grid(step=0.1):
    n = int(round(1.0 / step))
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            out.append((i * step, j * step, 1.0 - (i + j) * step))
    return np.array(out)


def fit(fit_x, fit_y, feature_names):
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    feature_names = list(feature_names)
    e = _engineered(x, feature_names)
    xf = np.column_stack([x, e])

    if len(np.unique(y)) < 2:
        return _Model(None, None, None, float(np.mean(y)), 0.0)

    weight = np.array([0.5, 0.25, 0.25])
    n_iter = _DEFAULT_ITER
    stack = None
    if len(y) >= 200:
        oof = np.full((len(y), 3), np.nan)
        staged = np.full((_MAX_ITER, len(y)), np.nan)
        for tr, te in KFold(n_splits=5, shuffle=False).split(x):
            if len(np.unique(y[tr])) < 2:
                continue
            h = _make_hgb().fit(xf[tr], y[tr])
            for k, p in enumerate(h.staged_predict_proba(xf[te])):
                staged[k, te] = p[:, 1]
            c, s, lr = _fit_lr(e[tr], y[tr])
            z = _lr_prep(e[te], c, s)
            oof[te, 1] = lr.predict_proba(z)[:, 1]
            oof[te, 2] = _fit_spline(e[tr], y[tr], c, s).predict_proba(z)[:, 1]
        seen = np.isfinite(staged[0])
        if seen.sum() > 100:
            err = np.mean((staged[:, seen] - y[seen]) ** 2, axis=1)
            n_iter = int(np.clip(np.argmin(err) + 1, 50, _MAX_ITER))
            oof[:, 0] = staged[n_iter - 1]
        ok = np.all(np.isfinite(oof), axis=1)
        if ok.sum() > 100:
            grid = _simplex_grid()
            briers = [np.mean((oof[ok] @ w - y[ok]) ** 2) for w in grid]
            # Shrink the out-of-fold optimum halfway toward equal weights.
            weight = 0.5 * grid[int(np.argmin(briers))] + 0.5 / 3.0
            # Logistic stacker on member logits recalibrates the blend; keep it only if
            # its cross-validated Brier beats the (in-sample tuned) linear blend.
            o, yo = oof[ok], y[ok]
            ps = np.full(len(yo), np.nan)
            for tr, te in KFold(n_splits=5, shuffle=False).split(o):
                if len(np.unique(yo[tr])) == 2:
                    ps[te] = _fit_stack(o[tr], yo[tr]).predict_proba(_logit(o[te]))[:, 1]
            good = np.isfinite(ps)
            if good.sum() > 100:
                b_stack = np.mean((ps[good] - yo[good]) ** 2)
                b_blend = np.mean((o[good] @ weight - yo[good]) ** 2)
                if b_stack < b_blend:
                    stack = _fit_stack(o, yo)

    hgb = [_make_hgb(n_iter, seed).fit(xf, y) for seed in _SEEDS]
    c, s, lr = _fit_lr(e, y)
    spl = _fit_spline(e, y, c, s)
    return _Model(hgb, c, s, lr, weight, spl, stack)


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if model.hgb is None:
        return np.full(len(x), model.lr)
    feature_names = list(feature_names)
    e = _engineered(x, feature_names)
    ph = _predict_hgb(model.hgb, np.column_stack([x, e]))
    z = _lr_prep(e, model.lr_center, model.lr_scale)
    pl = model.lr.predict_proba(z)[:, 1]
    ps = model.spl.predict_proba(z)[:, 1]
    if model.stack is not None:
        p = model.stack.predict_proba(_logit(np.column_stack([ph, pl, ps])))[:, 1]
    else:
        w = model.weight
        p = w[0] * ph + w[1] * pl + w[2] * ps
    return np.clip(p, 0.0, 1.0)
