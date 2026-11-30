"""Blend of a regularized logistic regression on SHIPS-RII style predictors and a
shallow LightGBM on all columns plus engineered features.

Both members are tuned with contiguous (unshuffled) folds, which keeps cases from one
storm mostly together. The LightGBM iteration count is shared across folds (chosen on
the pooled fold Brier curve) so its out-of-fold predictions are not early-stopped on the
rows they score, the logistic penalty is chosen on out-of-fold Brier score, and the blend
weight is chosen on those honest out-of-fold predictions.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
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


def _fit_lr(eng, y, cols, c=0.3):
    z = eng[:, cols]
    med = np.nanmedian(z, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    zi = np.where(np.isnan(z), med[None, :], z)
    mu = zi.mean(axis=0)
    sd = zi.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    clf = LogisticRegression(C=c, max_iter=2000)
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
        m.gbms = None
        return m

    k = 5
    max_iter = 1500
    cs = [0.03, 0.1, 0.3, 1.0]
    folds = list(KFold(n_splits=k, shuffle=False).split(x))
    oof_lr = {c: np.full(len(y), m.base) for c in cs}
    gbm_curves = []
    gbm_fold = []
    for tr, va in folds:
        if y[tr].sum() < 3 or y[va].sum() < 1:
            gbm_fold.append(None)
            continue
        for c in cs:
            lr = _fit_lr(eng[tr], y[tr], _LR_COLS, c)
            oof_lr[c][va] = _pred_lr(lr, eng[va], _LR_COLS)
        g = lgb.LGBMClassifier(n_estimators=max_iter, **_GBM_PARAMS)
        g.fit(full[tr], y[tr])
        gbm_fold.append(g)
        # Brier score of the fold at every boosting iteration.
        raw = np.zeros(len(va))
        curve = np.empty(max_iter)
        booster = g.booster_
        for it in range(max_iter):
            raw = booster.predict(full[va], start_iteration=it, num_iteration=1,
                                  raw_score=True) + raw
            curve[it] = np.sum((1.0 / (1.0 + np.exp(-raw)) - y[va]) ** 2)
        gbm_curves.append(curve)

    # One shared iteration count for all folds keeps the out-of-fold predictions honest
    # (no per-fold early stopping on the very rows being scored).
    if gbm_curves:
        n_iter = int(np.argmin(np.sum(gbm_curves, axis=0))) + 1
    else:
        n_iter = 200
    n_iter = max(n_iter, 50)
    oof_gbm = np.full(len(y), m.base)
    for (tr, va), g in zip(folds, gbm_fold):
        if g is not None:
            oof_gbm[va] = g.predict_proba(full[va], num_iteration=n_iter)[:, 1]

    m.c = min(cs, key=lambda c: np.mean((oof_lr[c] - y) ** 2))
    ws = np.linspace(0, 1, 21)
    scores = [np.mean((w * oof_gbm + (1 - w) * oof_lr[m.c] - y) ** 2) for w in ws]
    m.w = float(ws[int(np.argmin(scores))])

    m.lr = _fit_lr(eng, y, _LR_COLS, m.c)
    m.gbms = []
    for seed in range(5):
        g = lgb.LGBMClassifier(n_estimators=n_iter, random_state=seed, **_GBM_PARAMS)
        g.fit(full, y)
        m.gbms.append(g)
    return m


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    if model.lr is None:
        return np.full(len(x), model.base)
    eng = _engineer(x, names)
    full = np.column_stack([x, eng])
    p_lr = _pred_lr(model.lr, eng, _LR_COLS)
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model.gbms], axis=0)
    p = model.w * p_gbm + (1 - model.w) * p_lr
    p = np.where(np.isfinite(p), p, model.base)
    return np.clip(p, 0.0, 1.0)
