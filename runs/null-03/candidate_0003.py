"""Rapid-intensification probability: blend of a spline (additive) logistic regression
on SHIPS-RII-style physical predictors and seed-bagged shallow gradient-boosted trees on
all columns plus the same engineered predictors, with tree count and blend weight
chosen by out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineered(x, feature_names):
    """Physically motivated predictors, converted to natural units."""
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_sd = np.where(np.isnan(ir_sd), _col(x, names, "IRM3_p03") / 10.0, ir_sd)
    ir_p30 = _col(x, names, "IRM1_p08")
    ir_p30 = np.where(np.isnan(ir_p30), _col(x, names, "IRM3_p08"), ir_p30)
    ir_mean = _col(x, names, "IRM1_p16") / 10.0
    ir_mean = np.where(np.isnan(ir_mean), _col(x, names, "IRM3_p16") / 10.0, ir_mean)
    d200 = _col(x, names, "D200_h+000") / 10.0
    z850 = _col(x, names, "Z850_h+000") / 10.0
    eneg = _col(x, names, "ENEG_h+000") / 10.0
    lat = np.abs(_col(x, names, "init_lat"))
    land = _col(x, names, "distance_to_land_km")
    land_c = np.clip(land, -100.0, 500.0)
    basin = _col(x, names, "basin_is_al")
    pw = _col(x, names, "PW21_h+000") / 10.0
    tgrd = _col(x, names, "TGRD_h+000")
    return np.column_stack([
        v0, v0 ** 2 / 100.0, dv12, np.clip(dv12, 0, None), dv6, pot, np.clip(pot, 0, None),
        shdc, shrd, np.log1p(np.clip(shdc, 0, None)), rhlo, rhmd, ohc, sst,
        ir_sd, ir_p30, ir_mean, d200, z850, eneg, lat, land_c, basin, pw, tgrd,
        pot * np.clip(shdc, 0, None) / 100.0,
    ])


def _lr_features(x, feature_names):
    e = _engineered(x, feature_names)
    return np.where(np.isfinite(e), e, np.nan)


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear"),
        LogisticRegression(C=0.05, max_iter=3000),
    )


def _make_gb(n_iter, seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _full(x, eng):
    full = np.column_stack([x, eng])
    return np.where(np.isfinite(full), full, np.nan)


_ITERS = (100, 200, 300, 450, 600)
_WEIGHTS = np.linspace(0.0, 1.0, 11)


def fit(fit_x, fit_y, feature_names):
    """Choose GB size and LR/GB blend weight by out-of-fold Brier, then refit on all."""
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    eng = _lr_features(fit_x, feature_names)
    full = _full(fit_x, eng)

    n_iter, w_lr = 300, 0.5
    if y.min() != y.max() and min(np.bincount(y)) >= 10:
        oof_lr = np.zeros(len(y))
        oof_gb = np.zeros((len(_ITERS), len(y)))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(full, y):
            oof_lr[te] = _make_lr().fit(eng[tr], y[tr]).predict_proba(eng[te])[:, 1]
            gb = _make_gb(max(_ITERS)).fit(full[tr], y[tr])
            staged = list(gb.staged_predict_proba(full[te]))
            for k, it in enumerate(_ITERS):
                oof_gb[k, te] = staged[it - 1][:, 1]
        best = np.inf
        for k, it in enumerate(_ITERS):
            for w in _WEIGHTS:
                b = np.mean((w * oof_lr + (1.0 - w) * oof_gb[k] - y) ** 2)
                if b < best - 1e-6:
                    best, n_iter, w_lr = b, it, float(w)
        # Shrink the chosen weight toward an equal blend to limit selection noise.
        w_lr = 0.5 * w_lr + 0.25

    lr = _make_lr().fit(eng, y)
    gbs = [_make_gb(n_iter, seed).fit(full, y) for seed in (0, 1, 2)]
    return {"lr": lr, "gbs": gbs, "w_lr": w_lr, "names": list(feature_names)}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    eng = _lr_features(x, feature_names)
    p_lr = model["lr"].predict_proba(eng)[:, 1]
    full = _full(x, eng)
    p_gb = np.mean([g.predict_proba(full)[:, 1] for g in model["gbs"]], axis=0)
    w = model["w_lr"]
    p = w * p_lr + (1.0 - w) * p_gb
    return np.clip(np.nan_to_num(p, nan=0.05), 0.0, 1.0)
