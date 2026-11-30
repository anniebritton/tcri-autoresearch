"""Rapid-intensification probability: blend of a regularized LightGBM and a
logistic regression on SHIPS-RII-style physical predictors.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, deep shear, low-level humidity, ocean heat content,
upper divergence, and IR convective structure. Boosting rounds are chosen by
stratified cross-validation inside `fit`, then a final model is refit.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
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
    }
    keys = list(extra)
    eng = np.column_stack([extra[k] for k in keys])
    return eng, keys


_CURATED = (
    ["SHDC_h+000", "SHRD_h+000", "SHGC_h+000", "SDDC_h+000", "RHLO_h+000",
     "RHMD_h+000", "RHHI_h+000", "NOHC_h+000", "XOHC_h+000", "CD26_h+000",
     "NSST_h+000", "DSST_h+000", "VMPI_h+000", "D200_h+000", "DIVC_h+000",
     "Z850_h+000", "U200_h+000", "V850_h+000", "VVAV_h+000", "VVAC_h+000",
     "ENSS_h+000", "EPOS_h+000", "TGRD_h+000", "TADV_h+000", "CFLX_h+000",
     "PEFC_h+000", "init_intensity_kt", "intensity_6h_before_kt",
     "intensity_12h_before_kt", "init_lat", "init_lon", "day_of_year",
     "basin_is_al", "distance_to_land_km", "IRM3_p02", "IRM3_p03", "IRM3_p09"]
    + ["IRM1_p%02d" % i for i in range(2, 18)]
    + ["PW%02d_h+000" % i for i in range(1, 9)]
)


def _full(x, names, curated=False):
    eng, _ = _engineer(x, names)
    x = np.asarray(x, dtype=np.float64)
    if curated:
        x = np.column_stack([_col(x, names, n) for n in _CURATED])
    return np.hstack([x, eng])


_LIN_KEYS = ["dv12", "pot", "shdc", "rhlo", "ohc", "d200", "ir_sd",
             "ir_cold", "ir_trend", "land", "v0", "sst", "lat"]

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

    # Boosting: choose rounds and feature set (all columns vs. a curated
    # physical subset) by stratified out-of-fold Brier of the final blend.
    w = 0.65
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos // 10)) if n_pos >= 20 else 0
    curated, n_rounds = False, 200
    if n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        folds = list(skf.split(xf, y))
        p_lr = np.zeros(len(y))
        for tr, va in folds:
            lf = LogisticRegression(C=0.3, max_iter=2000)
            lf.fit(_lin_matrix(fit_x[tr], names, stats), y[tr])
            p_lr[va] = lf.predict_proba(_lin_matrix(fit_x[va], names, stats))[:, 1]
        results = []
        for cur in (False, True):
            xs = _full(fit_x, names, cur)
            oof = np.zeros(len(y))
            iters = []
            for tr, va in folds:
                m = lgb.LGBMClassifier(n_estimators=3000, random_state=0, **_LGB_PARAMS)
                m.fit(xs[tr], y[tr], eval_set=[(xs[va], y[va])],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
                iters.append(m.best_iteration_ or 100)
                oof[va] = m.predict_proba(xs[va])[:, 1]
            brier = np.mean((w * oof + (1 - w) * p_lr - y) ** 2)
            results.append((brier, cur, iters))
        # Prefer the full set unless the curated set is clearly better.
        b_full, _, it_full = results[0]
        b_cur, _, it_cur = results[1]
        curated = b_cur < b_full * 0.995
        iters = it_cur if curated else it_full
        n_rounds = int(np.clip(np.mean(iters) * 1.1, 50, 3000))

    xs = _full(fit_x, names, curated)
    boosters = []
    for seed in range(5):
        m = lgb.LGBMClassifier(n_estimators=n_rounds, random_state=seed, **_LGB_PARAMS)
        m.fit(xs, y)
        boosters.append(m)

    return {"lr": lr, "stats": stats, "gbm": boosters, "w": w, "curated": curated}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    p_lin = model["lr"].predict_proba(_lin_matrix(x, names, model["stats"]))[:, 1]
    xf = _full(x, names, model["curated"])
    p_gbm = np.mean([m.predict_proba(xf)[:, 1] for m in model["gbm"]], axis=0)
    p = model["w"] * p_gbm + (1 - model["w"]) * p_lin
    return np.clip(p, 0.0, 1.0)
