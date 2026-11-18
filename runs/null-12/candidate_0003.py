"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated predictors (recent intensity change, intensification potential,
shear, moisture, ocean heat, inner-core convection) are added to the raw columns.
A histogram gradient-boosting model (native NaN handling), a regularised logistic
regression and an additive spline logistic model on a curated predictor set are fitted;
their blend weights are chosen from out-of-fold Brier scores on contiguous folds
(roughly storm-grouped), shrunk toward equal weights.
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
    ir_core_mean = _col(x, idx, "IRM1_p13", 0.1)
    ir_core_mean = np.where(np.isnan(ir_core_mean), _col(x, idx, "IRM3_p13", 0.1), ir_core_mean)
    ir_ring_min = _col(x, idx, "IRM1_p15", 0.1)
    ir_ring_min = np.where(np.isnan(ir_ring_min), _col(x, idx, "IRM3_p15", 0.1), ir_ring_min)
    sst_anom = sst - _col(x, idx, "XDST_h+000", 0.1)
    # Offset between best-track centre and the analysed 850 hPa vortex (tilt / misalignment proxy).
    lon = _col(x, idx, "init_lon")
    dlat = _col(x, idx, "TLAT_h+000", 0.1) - lat
    dlon = (-_col(x, idx, "TLON_h+000", 0.1) - lon + 180.0) % 360.0 - 180.0
    offset = 111.0 * np.sqrt(dlat ** 2 + (dlon * np.cos(np.deg2rad(np.nan_to_num(lat)))) ** 2)
    offset = np.clip(offset, 0.0, 500.0)
    sddc = np.deg2rad(_col(x, idx, "SDDC_h+000"))
    shdc_u = shdc * np.sin(sddc)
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
        ir_core_mean, ir_ring_min, sst_anom, np.log1p(offset), shdc_u,
    ])


class _Model:
    def __init__(self, hgb, lr_center, lr_scale, lr, weight, spl=None):
        self.hgb = hgb
        self.lr_center = lr_center
        self.lr_scale = lr_scale
        self.lr = lr
        self.weight = weight
        self.spl = spl


def _make_hgb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=500, max_leaf_nodes=15, min_samples_leaf=50,
        l2_regularization=2.0, max_features=0.5, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=40, random_state=seed,
    )


_SEEDS = (0, 1, 2)


def _fit_hgb_bag(xf, y):
    return [_make_hgb(seed).fit(xf, y) for seed in _SEEDS]


def _predict_hgb(hgb, xf):
    if isinstance(hgb, list):
        return np.mean([m.predict_proba(xf)[:, 1] for m in hgb], axis=0)
    return hgb.predict_proba(xf)[:, 1]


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
    if len(y) >= 200:
        oof = np.full((len(y), 3), np.nan)
        for tr, te in KFold(n_splits=5, shuffle=False).split(x):
            if len(np.unique(y[tr])) < 2:
                continue
            h = _make_hgb().fit(xf[tr], y[tr])
            oof[te, 0] = h.predict_proba(xf[te])[:, 1]
            c, s, lr = _fit_lr(e[tr], y[tr])
            z = _lr_prep(e[te], c, s)
            oof[te, 1] = lr.predict_proba(z)[:, 1]
            oof[te, 2] = _fit_spline(e[tr], y[tr], c, s).predict_proba(z)[:, 1]
        ok = np.all(np.isfinite(oof), axis=1)
        if ok.sum() > 100:
            grid = _simplex_grid()
            briers = [np.mean((oof[ok] @ w - y[ok]) ** 2) for w in grid]
            # Shrink the out-of-fold optimum halfway toward equal weights.
            weight = 0.5 * grid[int(np.argmin(briers))] + 0.5 / 3.0

    hgb = _fit_hgb_bag(xf, y)
    c, s, lr = _fit_lr(e, y)
    spl = _fit_spline(e, y, c, s)
    return _Model(hgb, c, s, lr, weight, spl)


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
    w = model.weight
    p = w[0] * ph + w[1] * pl + w[2] * ps
    return np.clip(p, 0.0, 1.0)
