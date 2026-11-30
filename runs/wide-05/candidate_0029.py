"""Rapid-intensification probability: blend of a regularized LightGBM and a
spline-additive logistic regression (GAM) on SHIPS-RII-style physical predictors.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, deep shear, low-level humidity, ocean heat content,
upper divergence, and IR convective structure. Boosting rounds are chosen by
stratified cross-validation inside `fit`, then a final model is refit.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import SplineTransformer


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

# Predictors whose RI response is strongly non-monotone or saturating (e.g.
# RI peaks for moderate initial intensity, shear acts as a threshold); these
# get a cubic-spline expansion so the logistic part becomes an additive GAM.
_SPLINE_KEYS = ["v0", "dv12", "pot", "shdc", "rhlo", "ohc", "ir_cold", "land"]
_C_GRID = (0.03, 0.1, 0.3)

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
    extra_trees=True,
    path_smooth=10.0,
    verbose=-1,
    n_jobs=4,
)

# A shallower, more column-subsampled variant bagged alongside the main one:
# different tree structure adds diversity and lowers variance on rare positives.
_LGB_SHALLOW = dict(_LGB_PARAMS, num_leaves=6, max_depth=3, colsample_bytree=0.3,
                    min_child_samples=60, learning_rate=0.03)


def _lin_matrix(x, names, stats):
    eng, keys = _engineer(x, names)
    sel = np.column_stack([eng[:, keys.index(k)] for k in _LIN_KEYS])
    med, mu, sd = stats
    sel = np.where(np.isfinite(sel), sel, med)
    sel = np.clip((sel - mu) / sd, -5, 5)
    return sel


def _gam_matrix(z, spl):
    cols = [_LIN_KEYS.index(k) for k in _SPLINE_KEYS]
    return np.hstack([z, spl.transform(z[:, cols])])


def _fit_gam(z, y, n_splits):
    """Spline-expanded logistic regression, ridge strength chosen by CV Brier."""
    cols = [_LIN_KEYS.index(k) for k in _SPLINE_KEYS]
    spl = SplineTransformer(n_knots=5, degree=3, knots="quantile",
                            extrapolation="constant", include_bias=False)
    spl.fit(z[:, cols])
    g = _gam_matrix(z, spl)
    best_c = 0.1
    if n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)
        scores = []
        for c in _C_GRID:
            err = 0.0
            for tr, va in skf.split(g, y):
                m = LogisticRegression(C=c, max_iter=5000).fit(g[tr], y[tr])
                err += np.sum((m.predict_proba(g[va])[:, 1] - y[va]) ** 2)
            scores.append(err)
        best_c = _C_GRID[int(np.argmin(scores))]
    lr = LogisticRegression(C=best_c, max_iter=5000).fit(g, y)
    oof = None
    if n_splits:
        oof = np.zeros(len(y))
        for tr, va in skf.split(g, y):
            m = LogisticRegression(C=best_c, max_iter=5000).fit(g[tr], y[tr])
            oof[va] = m.predict_proba(g[va])[:, 1]
    return lr, spl, oof


def _storm_groups(x, names):
    """Link cases into pseudo-storms: same basin, within a day, centres within
    300 km, and the later case's 6 h or 12 h prior best-track wind equal to the
    earlier case's initial wind. Returns integer group labels."""
    c = lambda n: _col(x, names, n)
    doy, lat, lon = c("day_of_year"), c("init_lat"), c("init_lon")
    basin, v0 = c("basin_is_al"), c("init_intensity_kt")
    v6, v12 = c("intensity_6h_before_kt"), c("intensity_12h_before_kt")
    n = len(x)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if not np.all(np.isfinite(doy)):
        return parent.copy()
    order = np.argsort(doy, kind="stable")
    sd = doy[order]
    for a, i in enumerate(order):
        hi = np.searchsorted(sd, doy[i] + 1.0, side="right")
        js = order[a + 1:hi]
        if len(js) == 0:
            continue
        dlat = np.radians(lat[js] - lat[i])
        dlon = np.radians(lon[js] - lon[i]) * np.cos(np.radians(lat[i]))
        dist = 6371.0 * np.sqrt(dlat ** 2 + dlon ** 2)
        fwd = (v6[js] == v0[i]) | (v12[js] == v0[i])
        bwd = (v6[i] == v0[js]) | (v12[i] == v0[js])
        ok = (basin[js] == basin[i]) & (dist < 300.0) & (fwd | bwd)
        for j in js[ok]:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def _grouped_oof(xf, zg, y, groups, n_splits, rounds):
    """Out-of-fold GBM (per configuration) and GAM predictions from
    storm-grouped folds, so near-duplicate cases of one storm cannot leak."""
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=3)
    oof_g = [np.zeros(len(y)) for _ in rounds]
    oof_l = np.zeros(len(y))
    lr_c, g = zg
    for k, (tr, va) in enumerate(skf.split(xf, y, groups)):
        if y[tr].sum() < 2:
            return None
        for ci, (params, nr) in enumerate(rounds):
            m = lgb.LGBMClassifier(n_estimators=nr, random_state=500 + k + 1000 * ci,
                                   **params)
            m.fit(xf[tr], y[tr])
            oof_g[ci][va] = m.predict_proba(xf[va])[:, 1]
        m = LogisticRegression(C=lr_c, max_iter=5000).fit(g[tr], y[tr])
        oof_l[va] = m.predict_proba(g[va])[:, 1]
    return oof_g, oof_l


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

    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos // 10)) if n_pos >= 20 else 0
    z_lin = _lin_matrix(fit_x, names, stats)
    lr, spl, oof_lin = _fit_gam(z_lin, y, n_splits)

    # Boosting: for each configuration choose rounds by CV, keep the fold
    # models as bagged members, and add full-data seeds.
    groups = []
    oof_gbm = []
    rounds = []
    for ci, params in enumerate((_LGB_PARAMS, _LGB_SHALLOW)):
        best_iters = []
        boosters = []
        oof = np.zeros(len(y))
        if n_splits:
            for rep in range(3):
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                      random_state=rep + 7 * ci)
                for k, (tr, va) in enumerate(skf.split(xf, y)):
                    m = lgb.LGBMClassifier(n_estimators=4000,
                                           random_state=10 * rep + k + 1000 * ci,
                                           **params)
                    m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])],
                          callbacks=[lgb.early_stopping(200, verbose=False)])
                    best_iters.append(m.best_iteration_ or 100)
                    boosters.append(m)
                    oof[va] += m.predict_proba(xf[va])[:, 1] / 3.0
            oof_gbm.append(oof)
        n_rounds = int(np.clip(np.mean(best_iters) * 1.1, 50, 4000)) if best_iters else 200
        rounds.append((params, n_rounds))
        for seed in range(8):
            m = lgb.LGBMClassifier(n_estimators=n_rounds,
                                   random_state=100 + seed + 1000 * ci, **params)
            m.fit(xf, y)
            boosters.append(m)
        groups.append(boosters)

    # Recalibrate the blend: the heavily bagged, path-smoothed extra-trees
    # average is shrunk toward the base rate, so fit a logistic map on the
    # out-of-fold blend logit and keep it only if it lowers out-of-fold Brier.
    # The out-of-fold predictions come from storm-grouped folds when the
    # pseudo-storm linkage is usable: shuffled folds leak neighbouring 6-hourly
    # cases of the same storm, making held-out predictions look sharper than
    # they are on new storms and so under-correcting the calibration.
    w = 0.65
    calib = (1.0, 0.0)
    if n_splits:
        sg = _storm_groups(np.asarray(fit_x, dtype=np.float64), names)
        _, sizes = np.unique(sg, return_counts=True)
        if len(sizes) >= 5 * n_splits and sizes.max() <= 0.1 * len(y):
            g_lin = _gam_matrix(z_lin, spl)
            res = _grouped_oof(xf, (lr.C, g_lin), y, sg, n_splits, rounds)
            if res is not None:
                oof_gbm, oof_lin = res
    if n_splits and oof_gbm:
        p_oof = w * np.mean(oof_gbm, axis=0) + (1 - w) * oof_lin
        z_oof = _logit(p_oof)
        cal = LogisticRegression(C=1e4, max_iter=5000).fit(z_oof[:, None], y)
        a, b = float(cal.coef_[0, 0]), float(cal.intercept_[0])
        p_cal = 1.0 / (1.0 + np.exp(-(a * z_oof + b)))
        if 0.5 < a < 2.0 and np.mean((p_cal - y) ** 2) < np.mean((p_oof - y) ** 2):
            calib = (a, b)

    return {"lr": lr, "spl": spl, "stats": stats, "gbm": groups, "w": w,
            "calib": calib}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    z = _lin_matrix(x, names, model["stats"])
    p_lin = model["lr"].predict_proba(_gam_matrix(z, model["spl"]))[:, 1]
    xf = _full(x, names)
    p_gbm = np.mean([np.mean([m.predict_proba(xf)[:, 1] for m in g], axis=0)
                     for g in model["gbm"]], axis=0)
    p = model["w"] * p_gbm + (1 - model["w"]) * p_lin
    a, b = model["calib"]
    p = 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))
    return np.clip(p, 0.0, 1.0)
