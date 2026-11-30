"""Rapid-intensification probability: blend of regularized LightGBM, CatBoost
and a logistic regression on SHIPS-RII-style physical predictors.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, deep shear, low-level humidity, ocean heat content,
upper divergence, and IR convective structure. Boosting rounds and blend
weights are chosen by stratified cross-validation inside `fit`, then final
models are refit on all data.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def _col(x, names, name):
    idx = {n: i for i, n in enumerate(names)}
    if name in idx:
        return x[:, idx[name]].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineer(x, names):
    c = lambda n: _col(x, names, n)
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    extra = {
        "dv12": v0 - v12,
        "dv6": v0 - v6,
        "pot": vmpi - v0,
        "pot_ratio": v0 / np.where(vmpi > 1, vmpi, np.nan),
        "shdc": c("SHDC_h+000") / 10.0,
        "shrd": c("SHRD_h+000") / 10.0,
        "rhlo": c("RHLO_h+000"),
        "rhmd": c("RHMD_h+000"),
        "ohc": c("NOHC_h+000"),
        "d200": c("D200_h+000"),
        "ir_sd": c("IRM1_p03") / 10.0,
        "ir_cold": c("IRM1_p09"),
        "ir_cold3": c("IRM3_p09"),
        "ir_trend": c("IRM1_p09") - c("IRM3_p09"),
        "ir_mean": c("IRM1_p02") / 10.0,
        "sst": c("NSST_h+000") / 10.0,
        "land": c("distance_to_land_km"),
        "lat": c("init_lat"),
        "v0": v0,
        "ir_px30": c("IRM1_p08"),
        "ir_sd2": c("IRM1_p05") / 10.0,
        "al": c("basin_is_al"),
        "shdc_al": c("SHDC_h+000") / 10.0 * c("basin_is_al"),
        "dv12_pos": np.maximum(v0 - v12, 0.0),
        "tgrd": c("TGRD_h+000"),
    }
    keys = list(extra)
    eng = np.column_stack([extra[k] for k in keys])
    return eng, keys


def _full(x, names):
    eng, _ = _engineer(x, names)
    return np.hstack([np.asarray(x, dtype=np.float64), eng])


_LIN_KEYS = ["dv12", "pot", "shdc", "rhlo", "ohc", "d200", "ir_sd",
             "ir_cold", "ir_trend", "land", "v0", "sst", "lat",
             "rhmd", "ir_px30", "ir_sd2", "al", "shdc_al", "dv12_pos", "pot_ratio"]

_CAT_PARAMS = dict(
    loss_function="Logloss",
    learning_rate=0.03,
    depth=5,
    l2_leaf_reg=6.0,
    rsm=0.5,
    verbose=False,
    thread_count=4,
    allow_writing_files=False,
)

_LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=12,
    max_depth=5,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=5.0,
    min_split_gain=0.0,
    verbose=-1,
    n_jobs=4,
)


def _lin_matrix(x, names, stats):
    eng, keys = _engineer(x, names)
    sel = np.column_stack([eng[:, keys.index(k)] for k in _LIN_KEYS])
    med, mu, sd = stats
    sel = np.where(np.isfinite(sel), sel, med)
    sel = np.clip((sel - mu) / sd, -5, 5)
    return sel


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    xf = _full(fit_x, names)

    # Linear part.
    eng, keys = _engineer(fit_x, names)
    sel = np.column_stack([eng[:, keys.index(k)] for k in _LIN_KEYS])
    med = np.nanmedian(sel, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(sel), sel, med)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    stats = (med, mu, sd)
    lr = LogisticRegression(C=0.3, max_iter=2000)
    lr.fit(_lin_matrix(fit_x, names, stats), y)

    # Boosting: choose rounds and blend weights by CV.
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos // 10)) if n_pos >= 20 else 0
    lgb_iters, cat_iters = [], []
    oof = np.full((len(y), 3), np.nan)
    if n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, va in skf.split(xf, y):
            m = lgb.LGBMClassifier(n_estimators=3000, random_state=0, **_LGB_PARAMS)
            m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
            lgb_iters.append(m.best_iteration_ or 100)
            oof[va, 0] = m.predict_proba(xf[va])[:, 1]
            cm = CatBoostClassifier(iterations=3000, random_seed=0,
                                    od_type="Iter", od_wait=150, **_CAT_PARAMS)
            cm.fit(xf[tr], y[tr], eval_set=(xf[va], y[va]), use_best_model=True)
            cat_iters.append((cm.get_best_iteration() or 100) + 1)
            oof[va, 1] = cm.predict_proba(xf[va])[:, 1]
            sel_tr = filled[tr]
            f_mu = sel_tr.mean(axis=0)
            f_sd = sel_tr.std(axis=0)
            f_sd = np.where(f_sd > 1e-9, f_sd, 1.0)
            flr = LogisticRegression(C=0.3, max_iter=2000)
            flr.fit(np.clip((sel_tr - f_mu) / f_sd, -5, 5), y[tr])
            oof[va, 2] = flr.predict_proba(
                np.clip((filled[va] - f_mu) / f_sd, -5, 5))[:, 1]
    n_lgb = int(np.clip(np.mean(lgb_iters) * 1.1, 50, 3000)) if lgb_iters else 200
    n_cat = int(np.clip(np.mean(cat_iters) * 1.1, 50, 3000)) if cat_iters else 300

    # Blend weights on a simplex grid, shrunk toward a fixed prior blend.
    prior = np.array([0.35, 0.35, 0.30])
    w = prior
    if n_splits:
        best = np.inf
        grid = np.arange(0.0, 1.0001, 0.05)
        for a in grid:
            for b in grid:
                if a + b > 1.0 + 1e-9:
                    continue
                cand = np.array([a, b, 1.0 - a - b])
                brier = np.mean((oof @ cand - y) ** 2)
                if brier < best:
                    best, w = brier, cand
        w = 0.5 * w + 0.5 * prior

    boosters = []
    for seed in range(3):
        m = lgb.LGBMClassifier(n_estimators=n_lgb, random_state=seed, **_LGB_PARAMS)
        m.fit(xf, y)
        boosters.append(m)
    cats = []
    for seed in range(2):
        cm = CatBoostClassifier(iterations=n_cat, random_seed=seed, **_CAT_PARAMS)
        cm.fit(xf, y)
        cats.append(cm)

    return {"lr": lr, "stats": stats, "gbm": boosters, "cat": cats, "w": w}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    p_lin = model["lr"].predict_proba(_lin_matrix(x, names, model["stats"]))[:, 1]
    xf = _full(x, names)
    p_gbm = np.mean([m.predict_proba(xf)[:, 1] for m in model["gbm"]], axis=0)
    p_cat = np.mean([m.predict_proba(xf)[:, 1] for m in model["cat"]], axis=0)
    w = model["w"]
    p = w[0] * p_gbm + w[1] * p_cat + w[2] * p_lin
    return np.clip(p, 0.0, 1.0)
