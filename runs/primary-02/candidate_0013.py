"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Both models see the raw SHIPS-style predictors plus a few physically motivated derived
features (intensity trend, potential intensity headroom, shear, inner-core convection).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    pw = _col(x, names, "PW01_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")
    ir3_sd = _col(x, names, "IRM3_p03") / 10.0
    ir3_cold = _col(x, names, "IRM3_p09")
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    ir1_core = _col(x, names, "IRM1_p16") / 10.0
    ir3_core = _col(x, names, "IRM3_p16") / 10.0
    ir1_mean = _col(x, names, "IRM1_p02") / 10.0
    ir3_mean = _col(x, names, "IRM3_p02") / 10.0
    ir1_p50 = _col(x, names, "IRM1_p10")
    ir3_p50 = _col(x, names, "IRM3_p10")
    d200 = _col(x, names, "D200_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    ir1_warm = _col(x, names, "IRM1_p12") / 10.0
    ir1_eye = _col(x, names, "IRM1_p13") / 10.0
    ir1_ring = _col(x, names, "IRM1_p15") / 10.0
    ir3_warm = _col(x, names, "IRM3_p12") / 10.0
    ir3_ring = _col(x, names, "IRM3_p15") / 10.0
    ir1_p60 = _col(x, names, "IRM1_p11")
    ir3_p60 = _col(x, names, "IRM3_p11")
    pw_dry_up = _col(x, names, "PW19_h+000")

    pot = vmpi - v0
    d6 = v0 - v6
    d12 = v0 - v12
    extra = np.column_stack([
        pot,
        np.clip(pot, 0, None) / np.maximum(vmpi, 1.0),
        d6,
        d12,
        np.where(np.isnan(d12), d6 * 2.0, d12),
        shdc * pot,
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        rhmd - rhlo,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        ir_sd,
        ir_cold,
        pw,
        np.log1p(np.clip(land, 0, None)),
        (v0 >= 35) & (v0 <= 110),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.abs(lat),
        ir3_sd,
        ir3_cold,
        np.log1p(np.clip(shgc, 0, None)),
        shdc * (rhmd - rhlo),
        # Recent convective trend (1.5 h vs 3 h image): cooling and expanding cold cloud
        # near the core often precede rapid intensification.
        ir1_core - ir3_core,
        ir1_mean - ir3_mean,
        ir1_p50 - ir3_p50,
        ir1_core,
        d200,
        epos,
        np.clip(pot, 0, None) * ir1_p50 / 100.0,
        np.clip(pot, 0, None) / (1.0 + np.clip(shdc, 0, None)),
        # Eye signature: a warm centre inside a cold ring marks an organised inner core,
        # and a strengthening contrast between images marks one that is forming.
        ir1_warm - ir1_ring,
        ir1_eye - ir1_core,
        (ir1_warm - ir1_ring) - (ir3_warm - ir3_ring),
        ir1_p60 - ir3_p60,
        pw_dry_up,
    ]).astype(np.float64)
    return np.hstack([x, extra])


_GBM_CONFIGS = [
    {"max_leaf_nodes": 7, "min_samples_leaf": 80},
    {"max_leaf_nodes": 15, "min_samples_leaf": 40},
    {"max_leaf_nodes": 15, "min_samples_leaf": 120},
    {"max_leaf_nodes": 31, "min_samples_leaf": 80},
]
_LR_CS = [0.01, 0.03, 0.1, 0.3]
_MAX_ITER = 700


def _make_gbm(seed, max_iter=350, max_leaf_nodes=15, min_samples_leaf=40):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_lr(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _splits(x, y, feature_names):
    """Five out-of-fold splits that keep a storm's 6-hourly cases together where possible.

    Storm identity is not given, so basin and 5-day block of the year stand in for it.
    """
    names = list(feature_names)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=-1.0)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    groups = (basin + 1.0) * 1000.0 + np.floor(doy / 5.0)
    if len(np.unique(groups)) >= 10:
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        return list(folds.split(x, y, groups))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return list(folds.split(x, y))


def _tune(z, y, splits):
    """Choose GBM complexity, iteration count and logistic C by out-of-fold Brier score.

    Returns the chosen settings and the out-of-fold predictions made with them.
    """
    best_g = None
    for cfg in _GBM_CONFIGS:
        staged = np.zeros((_MAX_ITER, len(y)))
        for k, (tr, te) in enumerate(splits):
            g = _make_gbm(k, max_iter=_MAX_ITER, **cfg).fit(z[tr], y[tr])
            for i, p in enumerate(g.staged_predict_proba(z[te])):
                staged[i, te] = p[:, 1]
        brier = ((staged - y[None, :]) ** 2).mean(axis=1)
        i = int(np.argmin(brier))
        if best_g is None or brier[i] < best_g[0]:
            best_g = (brier[i], dict(cfg, max_iter=i + 1), staged[i].copy())

    best_l = None
    for c in _LR_CS:
        oof = np.zeros(len(y))
        for tr, te in splits:
            oof[te] = _make_lr(c).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        brier = ((oof - y) ** 2).mean()
        if best_l is None or brier < best_l[0]:
            best_l = (brier, c, oof)

    return best_g[1], best_l[1], best_g[2], best_l[2]


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    gbm_cfg = {}
    lr_c = 0.05
    stack = None
    weight = 0.6
    if y.sum() >= 20 and (len(y) - y.sum()) >= 20:
        splits = _splits(np.asarray(fit_x, dtype=np.float64), y, feature_names)
        gbm_cfg, lr_c, oof_g, oof_l = _tune(z, y, splits)
        # Fixed-blend weight chosen on the same out-of-fold predictions.
        ws = np.linspace(0.0, 1.0, 21)
        scores = [(((w * oof_g + (1 - w) * oof_l) - y) ** 2).mean() for w in ws]
        weight = float(ws[int(np.argmin(scores))])
        s = np.column_stack([_logit(oof_g), _logit(oof_l)])
        stack = LogisticRegression(C=1.0, max_iter=1000).fit(s, y)

    gbms = [_make_gbm(seed, **gbm_cfg).fit(z, y) for seed in range(5)]
    lr = _make_lr(lr_c).fit(z, y)
    return {"gbms": gbms, "lr": lr, "stack": stack, "weight": weight}


def predict(model, x, feature_names):
    z = _features(x, feature_names)
    p_gbm = np.mean([g.predict_proba(z)[:, 1] for g in model["gbms"]], axis=0)
    p_lr = model["lr"].predict_proba(z)[:, 1]
    stack = model["stack"]
    w = model["weight"]
    p_blend = w * p_gbm + (1 - w) * p_lr
    if stack is None:
        return np.clip(p_blend, 0.0, 1.0)
    p_stack = stack.predict_proba(np.column_stack([_logit(p_gbm), _logit(p_lr)]))[:, 1]
    # Half stacker, half tuned fixed blend, to hedge against noise in the stacker fit.
    p = 0.5 * p_stack + 0.5 * p_blend
    return np.clip(p, 0.0, 1.0)
