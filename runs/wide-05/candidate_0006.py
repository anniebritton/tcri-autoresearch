"""Rapid-intensification probability: blend of a regularized LightGBM and a
logistic regression on SHIPS-RII-style physical predictors.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, deep shear, low-level humidity, ocean heat content,
upper divergence, and IR convective structure. Boosting rounds are chosen by
storm-grouped stratified cross-validation inside `fit`, then a final model is refit.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


def _storm_groups(x, names):
    """Approximate storm identity so CV folds do not split one storm's
    near-duplicate 6-hourly cases. Two cases are linked when they share a
    basin, are within one day of year, lie within 300 km of each other, and
    one's intensity 6 h before matches the other's initial intensity (a
    consecutive best-track fix); connected components become groups. Cases
    with unknown fields stay alone."""
    n = len(x)
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    basin = _col(x, names, "basin_is_al")
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ok = np.isfinite(doy) & np.isfinite(lat) & np.isfinite(lon)
    idx = np.where(ok)[0]
    order = idx[np.argsort(doy[idx], kind="mergesort")]
    d = doy[order]
    rlat = np.radians(lat[order])
    rlon = np.radians(lon[order])
    b = np.where(np.isfinite(basin[order]), np.round(basin[order]), -1)
    w0 = v0[order]
    w6 = v6[order]
    m = len(order)
    j0 = 0
    for i in range(m):
        while d[i] - d[j0] > 1.01:
            j0 += 1
        if j0 >= i:
            continue
        js = np.arange(j0, i)
        same = b[js] == b[i]
        if not same.any():
            continue
        js = js[same]
        dl = rlat[js] - rlat[i]
        dn = rlon[js] - rlon[i]
        a = (np.sin(dl / 2) ** 2
             + np.cos(rlat[i]) * np.cos(rlat[js]) * np.sin(dn / 2) ** 2)
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        ri = find(order[i])
        chain = (np.abs(w6[i] - w0[js]) < 0.5) | (np.abs(w0[i] - w6[js]) < 0.5)
        for j in js[(dist < 300.0) & chain]:
            rj = find(order[j])
            if rj != ri:
                parent[rj] = ri
    return np.array([find(i) for i in range(n)])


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


def _full(x, names):
    eng, _ = _engineer(x, names)
    return np.hstack([np.asarray(x, dtype=np.float64), eng])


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

    # Boosting: choose rounds by CV.
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos // 10)) if n_pos >= 20 else 0
    best_iters = []
    if n_splits:
        groups = _storm_groups(fit_x, names)
        if np.bincount(np.unique(groups, return_inverse=True)[1]).max() > len(y) / (3 * n_splits):
            groups = np.arange(len(y))
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, va in skf.split(xf, y, groups):
            m = lgb.LGBMClassifier(n_estimators=3000, random_state=0, **_LGB_PARAMS)
            m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
            best_iters.append(m.best_iteration_ or 100)
    n_rounds = int(np.clip(np.mean(best_iters) * 1.1, 50, 3000)) if best_iters else 200

    boosters = []
    for seed in range(3):
        m = lgb.LGBMClassifier(n_estimators=n_rounds, random_state=seed, **_LGB_PARAMS)
        m.fit(xf, y)
        boosters.append(m)

    return {"lr": lr, "stats": stats, "gbm": boosters, "w": 0.65}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    p_lin = model["lr"].predict_proba(_lin_matrix(x, names, model["stats"]))[:, 1]
    xf = _full(x, names)
    p_gbm = np.mean([m.predict_proba(xf)[:, 1] for m in model["gbm"]], axis=0)
    p = model["w"] * p_gbm + (1 - model["w"]) * p_lin
    return np.clip(p, 0.0, 1.0)
