"""Blend of a regularized logistic regression on SHIPS-RII style predictors, a
shallow LightGBM and a shallow CatBoost on all columns plus engineered features;
the tree members are seed-bagged in the final fit.

Both members are tuned with contiguous (unshuffled) folds, which keeps cases from one
storm mostly together, and the blend weights are chosen on out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _first(x, names, *cands):
    out = np.full(len(x), np.nan)
    for c in cands:
        v = _col(x, names, c)
        out = np.where(np.isnan(out), v, out)
    return out


def _engineer(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    vmpi = _col(x, names, "VMPI_h+000")
    pot = vmpi - v0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shrs = _col(x, names, "SHRS_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    d200 = _col(x, names, "D200_h+000")
    ohc = _first(x, names, "NOHC_h+000", "COHC_h+000")
    sst = _first(x, names, "NSST_h+000", "DSST_h+000", "CSST_h+000") / 10.0
    irsd = _first(x, names, "IRM1_p03", "IRM3_p03") / 10.0
    ir30 = _first(x, names, "IRM1_p08", "IRM3_p08")
    ir50 = _first(x, names, "IRM1_p10", "IRM3_p10")
    irmean = _first(x, names, "IRM1_p02", "IRM3_p02") / 10.0
    irmin = _first(x, names, "IRM1_p15", "IRM3_p15") / 10.0
    tc0 = _first(x, names, "IRM1_p13", "IRM3_p13") / 10.0
    ir_trend = (_col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02")) / 10.0
    pw = _col(x, names, "PW14_h+000") / 10.0
    pw19 = _col(x, names, "PW19_h+000")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    twac = _col(x, names, "TWAC_h+000") / 10.0
    e_pos = _col(x, names, "EPOS_h+000") / 10.0
    u200 = _col(x, names, "U200_h+000") / 10.0
    z850 = _col(x, names, "Z850_h+000")
    eng = np.column_stack([
        dv12, dv6, pot, v0 / np.where(vmpi > 0, vmpi, np.nan),
        shdc,
        shrd, shrs, rhlo, rhmd, d200, ohc, sst, irsd, ir30, ir50, irmean, irmin,
        tc0, ir_trend, pw, pw19, land, np.abs(lat), twac, e_pos, u200, z850, v0,
        pot * np.exp(-shdc / 20.0), dv12 * (pot > 0),
    ])
    return eng


# Columns of _engineer used by the logistic member (classic RII-like set).
_LR_COLS = [0, 2, 4, 7, 9, 10, 12, 13, 15, 18, 19, 21, 22, 23, 27, 28]


class _Model:
    pass


def _lr_design(eng, med, mu, sd, cols):
    z = eng[:, cols].copy()
    miss = np.isnan(z)
    z = np.where(miss, med[None, :], z)
    z = (z - mu) / sd
    z = np.clip(z, -5, 5)
    return np.column_stack([z, miss.any(axis=1).astype(float)])


def _fit_lr(eng, y, cols):
    z = eng[:, cols]
    med = np.nanmedian(z, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    zi = np.where(np.isnan(z), med[None, :], z)
    mu = zi.mean(axis=0)
    sd = zi.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    clf = LogisticRegression(C=0.3, max_iter=2000)
    clf.fit(_lr_design(eng, med, mu, sd, cols), y)
    return (clf, med, mu, sd)


def _pred_lr(lr, eng, cols):
    clf, med, mu, sd = lr
    return clf.predict_proba(_lr_design(eng, med, mu, sd, cols))[:, 1]


_GBM_PARAMS = dict(
    objective="binary", learning_rate=0.02, num_leaves=7, max_depth=4,
    min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
    reg_lambda=5.0, min_split_gain=0.0, verbose=-1, n_jobs=4,
)


_CB_PARAMS = dict(
    loss_function="Logloss", learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
    rsm=0.5, verbose=False, thread_count=4, allow_writing_files=False,
)

_SEEDS = (0, 1, 2, 3, 4)


def _full(x, names):
    return np.column_stack([x, _engineer(x, names)])


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    eng = _engineer(x, names)
    full = np.column_stack([x, eng])
    m = _Model()
    m.base = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))

    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        m.lr = None
        m.gbm = None
        return m

    k = 5
    oof_lr = np.zeros(len(y))
    oof_gbm = np.zeros(len(y))
    oof_cb = np.zeros(len(y))
    best_iters = []
    cb_iters = []
    for tr, va in KFold(n_splits=k, shuffle=False).split(x):
        if y[tr].sum() < 3 or y[va].sum() < 1:
            oof_lr[va] = y[tr].mean()
            oof_gbm[va] = y[tr].mean()
            oof_cb[va] = y[tr].mean()
            continue
        lr = _fit_lr(eng[tr], y[tr], _LR_COLS)
        oof_lr[va] = _pred_lr(lr, eng[va], _LR_COLS)
        g = lgb.LGBMClassifier(n_estimators=1500, **_GBM_PARAMS)
        g.fit(full[tr], y[tr], eval_set=[(full[va], y[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        bi = max(int(g.best_iteration_ or 1500), 20)
        best_iters.append(bi)
        oof_gbm[va] = g.predict_proba(full[va], num_iteration=bi)[:, 1]
        c = CatBoostClassifier(iterations=1500, random_seed=0, **_CB_PARAMS)
        c.fit(full[tr], y[tr], eval_set=(full[va], y[va]),
              early_stopping_rounds=100, use_best_model=True)
        cb_iters.append(max(int(c.get_best_iteration() or 0) + 1, 20))
        oof_cb[va] = c.predict_proba(full[va])[:, 1]

    n_iter = int(np.median(best_iters)) if best_iters else 200
    n_iter = max(n_iter, 50)
    n_cb = int(np.median(cb_iters)) if cb_iters else 300
    n_cb = max(n_cb, 50)
    best = (np.inf, 0.0, 0.0)
    for a in np.linspace(0, 1, 21):
        for b in np.linspace(0, 1 - a, int(round((1 - a) * 20)) + 1):
            p = a * oof_gbm + b * oof_cb + (1 - a - b) * oof_lr
            sc = np.mean((p - y) ** 2)
            if sc < best[0] - 1e-12:
                best = (sc, float(a), float(b))
    m.w_gbm, m.w_cb = best[1], best[2]

    m.lr = _fit_lr(eng, y, _LR_COLS)
    m.gbm = []
    m.cb = []
    for sd in _SEEDS:
        if m.w_gbm > 0:
            g = lgb.LGBMClassifier(n_estimators=n_iter, random_state=sd,
                                   **_GBM_PARAMS)
            g.fit(full, y)
            m.gbm.append(g)
        if m.w_cb > 0:
            c = CatBoostClassifier(iterations=n_cb, random_seed=sd, **_CB_PARAMS)
            c.fit(full, y)
            m.cb.append(c)
    return m


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    if model.lr is None:
        return np.full(len(x), model.base)
    eng = _engineer(x, names)
    full = np.column_stack([x, eng])
    p_lr = _pred_lr(model.lr, eng, _LR_COLS)
    p = (1 - model.w_gbm - model.w_cb) * p_lr
    if model.gbm:
        p = p + model.w_gbm * np.mean(
            [g.predict_proba(full)[:, 1] for g in model.gbm], axis=0)
    if model.cb:
        p = p + model.w_cb * np.mean(
            [c.predict_proba(full)[:, 1] for c in model.cb], axis=0)
    p = np.where(np.isfinite(p), p, model.base)
    return np.clip(p, 0.0, 1.0)
