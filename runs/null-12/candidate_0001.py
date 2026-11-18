"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated predictors (recent intensity change, intensification potential,
shear, moisture, ocean heat, inner-core convection) are added to the raw columns.
A histogram gradient-boosting model (native NaN handling) and a regularised logistic
regression on a curated predictor set are fitted; their blend weight is chosen from
out-of-fold Brier scores on contiguous folds (roughly storm-grouped), shrunk toward 0.5.
The boosting model is averaged over several seeds to reduce variance, and the blended
probability is recalibrated with a two-parameter logistic map fitted on out-of-fold output.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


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
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    return np.column_stack([
        dv12, dv6, pot, v0, v0 ** 2 / 100.0, shdc, shrd, shdc * np.clip(pot, 0, None) / 100.0,
        rhlo, rhmd, ohc, sst, ir_sd, ir_cold, ir_mean, d200, z850, np.abs(lat),
        np.log1p(np.clip(land, 0, None)), basin, pw,
    ])


_SEEDS = (0, 1, 2, 3, 4)


class _Model:
    def __init__(self, hgb, lr_center, lr_scale, lr, weight, calib=(1.0, 0.0)):
        self.hgb = hgb
        self.lr_center = lr_center
        self.lr_scale = lr_scale
        self.lr = lr
        self.weight = weight
        self.calib = calib


def _fit_hgb_bag(xf, y):
    return [_make_hgb(seed).fit(xf, y) for seed in _SEEDS]


def _predict_hgb_bag(models, xf):
    return np.mean([m.predict_proba(xf)[:, 1] for m in models], axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _apply_calib(p, calib):
    a, b = calib
    return 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))


def _make_hgb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=400, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=40, random_state=seed,
    )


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


def fit(fit_x, fit_y, feature_names):
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    feature_names = list(feature_names)
    e = _engineered(x, feature_names)
    xf = np.column_stack([x, e])

    weight = 0.5
    calib = (1.0, 0.0)
    if len(np.unique(y)) == 2 and len(y) >= 200:
        oof_h = np.full(len(y), np.nan)
        oof_l = np.full(len(y), np.nan)
        for tr, te in KFold(n_splits=5, shuffle=False).split(x):
            if len(np.unique(y[tr])) < 2:
                continue
            h = _fit_hgb_bag(xf[tr], y[tr])
            oof_h[te] = _predict_hgb_bag(h, xf[te])
            c, s, lr = _fit_lr(e[tr], y[tr])
            oof_l[te] = lr.predict_proba(_lr_prep(e[te], c, s))[:, 1]
        ok = np.isfinite(oof_h) & np.isfinite(oof_l)
        if ok.sum() > 100:
            grid = np.linspace(0.0, 1.0, 21)
            briers = [np.mean((w * oof_h[ok] + (1 - w) * oof_l[ok] - y[ok]) ** 2) for w in grid]
            weight = 0.5 * float(grid[int(np.argmin(briers))]) + 0.25
            pb = weight * oof_h[ok] + (1 - weight) * oof_l[ok]
            cal = LogisticRegression(C=1.0, max_iter=1000)
            cal.fit(_logit(pb)[:, None], y[ok])
            cand = (float(cal.coef_[0, 0]), float(cal.intercept_[0]))
            # Accept only a sane recalibration that actually lowers out-of-fold Brier.
            if 0.5 <= cand[0] <= 2.0 and (
                np.mean((_apply_calib(pb, cand) - y[ok]) ** 2) < np.mean((pb - y[ok]) ** 2)
            ):
                calib = cand

    if len(np.unique(y)) < 2:
        return _Model(None, None, None, float(np.mean(y)), 0.0)
    hgb = _fit_hgb_bag(xf, y)
    c, s, lr = _fit_lr(e, y)
    return _Model(hgb, c, s, lr, weight, calib)


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if model.hgb is None:
        return np.full(len(x), model.lr)
    feature_names = list(feature_names)
    e = _engineered(x, feature_names)
    ph = _predict_hgb_bag(model.hgb, np.column_stack([x, e]))
    pl = model.lr.predict_proba(_lr_prep(e, model.lr_center, model.lr_scale))[:, 1]
    p = model.weight * ph + (1.0 - model.weight) * pl
    p = _apply_calib(p, model.calib)
    return np.clip(p, 0.0, 1.0)
