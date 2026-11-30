"""Blend of a regularized logistic regression on SHIPS-RII style predictors and a
shallow, seed-bagged LightGBM on engineered features, optionally plus a curated
subset of raw columns (chosen by out-of-fold Brier), plus SHIPS-RII-style principal
components of the GOES IR profile, with an optional Platt recalibration of the blend.

Both members are tuned with contiguous (unshuffled) folds, which keeps cases from one
storm mostly together, and the blend weight is chosen on out-of-fold Brier score.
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
    pw = _first(x, names, "PW13_h+000", "PW21_h+000") / 10.0
    pw_sd = _col(x, names, "PW14_h+000") / 10.0
    sst_anom = (_col(x, names, "NSST_h+000") - _col(x, names, "XNST_h+000")) / 10.0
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
        pot * np.exp(-shdc / 20.0), dv12 * (pot > 0), pw_sd, sst_anom,
    ])
    return eng


# Columns of _engineer used by the logistic member (classic RII-like set).
_LR_COLS = [0, 2, 4, 7, 9, 10, 12, 13, 15, 18, 19, 20, 21, 22, 23, 27, 28]
# The same set plus the first IR principal components (appended after _engineer).
_LR_COLS_PC = _LR_COLS + [32, 33, 34]


class _Model:
    pass


# GOES IR radial-profile predictors summarised by principal components, as in the
# operational SHIPS-RII (its PC1/PC2 of the IR imagery are among the top predictors).
_IR_P = ["p02", "p03", "p04", "p05", "p06", "p07", "p08", "p09", "p10", "p11",
         "p12", "p13", "p15", "p16"]
_N_PC = 3


def _ir_profile(x, names):
    names = list(names)
    return np.column_stack(
        [_first(x, names, "IRM1_" + p, "IRM3_" + p) for p in _IR_P])


def _fit_pca(x, names):
    z = _ir_profile(x, names)
    ok = ~np.isnan(z).any(axis=1)
    if ok.sum() < 50:
        return None
    mu = z[ok].mean(axis=0)
    sd = z[ok].std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    zs = (z[ok] - mu) / sd
    _, _, vt = np.linalg.svd(zs, full_matrices=False)
    vt = vt[:_N_PC]
    # Fix the sign so PC1 grows with deeper (colder, more extensive) convection.
    sgn = np.sign(vt[:, _IR_P.index("p10")])
    sgn = np.where(sgn == 0, 1.0, sgn)
    return (mu, sd, vt * sgn[:, None])


def _ir_pcs(x, names, pca):
    if pca is None:
        return np.full((len(x), _N_PC), np.nan)
    mu, sd, vt = pca
    z = (_ir_profile(x, names) - mu) / sd
    return z @ vt.T


def _eng_all(x, names, pca):
    return np.column_stack([_engineer(x, names), _ir_pcs(x, names, pca)])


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
    min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
    reg_lambda=5.0, min_split_gain=0.0, verbose=-1, n_jobs=4,
)

# Raw columns kept for the tree member besides the engineered set; the rest of the
# 141 columns are mostly redundant ocean / IR / PW bins that add split noise.
_RAW_KEEP = [
    "SHGC_h+000", "SHTD_h+000", "SHRG_h+000", "RHHI_h+000", "VVAV_h+000",
    "VVAC_h+000", "O500_h+000", "O700_h+000", "PENC_h+000", "PENV_h+000",
    "CFLX_h+000", "XDST_h+000", "TGRD_h+000", "DIVC_h+000", "T200_h+000",
    "T250_h+000", "G200_h+000", "HE07_h+000", "NSTA_h+000", "R000_h+000",
    "PW08_h+000", "PW21_h+000", "IRM1_p16", "IRM1_p17", "IRM1_p05",
    "V850_h+000", "VMFX_h+000", "REFC_h+000", "PEFC_h+000", "TADV_h+000",
    "NDML_h+000", "NTMX_h+000", "init_lat", "init_lon", "day_of_year",
    "basin_is_al",
]
_ITER_GRID = list(range(50, 1501, 50))
_SEEDS = list(range(10))


def _full(x, names, pca, use_raw=True):
    names = list(names)
    if not use_raw:
        return _eng_all(x, names, pca)
    raw = np.column_stack([_col(x, names, c) for c in _RAW_KEEP])
    return np.column_stack([raw, _eng_all(x, names, pca)])


def _logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    m = _Model()
    m.pca = _fit_pca(x, names)
    eng = _eng_all(x, names, m.pca)
    fulls = {u: _full(x, names, m.pca, u) for u in (True, False)}
    m.base = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))

    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        m.lr = None
        m.gbm = None
        return m

    k = 5
    lr_sets = [_LR_COLS, _LR_COLS_PC] if m.pca is not None else [_LR_COLS]
    oof_lrs = [np.full(len(y), m.base) for _ in lr_sets]
    oof_gbm = {u: np.full((len(_ITER_GRID), len(y)), m.base) for u in fulls}
    for tr, va in KFold(n_splits=k, shuffle=False).split(x):
        if y[tr].sum() < 3:
            continue
        for i, cols in enumerate(lr_sets):
            lr = _fit_lr(eng[tr], y[tr], cols)
            oof_lrs[i][va] = _pred_lr(lr, eng[va], cols)
        for u, f in fulls.items():
            g = lgb.LGBMClassifier(n_estimators=_ITER_GRID[-1], **_GBM_PARAMS)
            g.fit(f[tr], y[tr])
            for j, it in enumerate(_ITER_GRID):
                oof_gbm[u][j, va] = g.predict_proba(f[va], num_iteration=it)[:, 1]

    # Logistic predictor set (with or without IR PCs) chosen on out-of-fold Brier.
    i = int(np.argmin([np.mean((o - y) ** 2) for o in oof_lrs]))
    m.lr_cols = lr_sets[i]
    oof_lr = oof_lrs[i]

    # Feature set and one iteration count shared by all folds, chosen on pooled
    # out-of-fold Brier.
    best = None
    for u in fulls:
        curve = np.mean((oof_gbm[u] - y[None, :]) ** 2, axis=1)
        j = int(np.argmin(curve))
        if best is None or curve[j] < best[0]:
            best = (curve[j], u, j)
    _, m.use_raw, j = best
    m.n_iter = _ITER_GRID[j]
    og = oof_gbm[m.use_raw][j]
    full = fulls[m.use_raw]

    ws = np.linspace(0, 1, 21)
    scores = [np.mean((w * og + (1 - w) * oof_lr - y) ** 2) for w in ws]
    m.w = float(ws[int(np.argmin(scores))])

    # Platt recalibration of the blend, kept only if it lowers out-of-fold Brier.
    blend = m.w * og + (1 - m.w) * oof_lr
    cal = LogisticRegression(C=1.0, max_iter=1000)
    cal.fit(_logit(blend)[:, None], y)
    p_cal = cal.predict_proba(_logit(blend)[:, None])[:, 1]
    m.cal = cal if np.mean((p_cal - y) ** 2) < np.mean((blend - y) ** 2) else None

    m.lr = _fit_lr(eng, y, m.lr_cols)
    m.gbm = []
    for s in _SEEDS:
        g = lgb.LGBMClassifier(n_estimators=m.n_iter, random_state=s, **_GBM_PARAMS)
        g.fit(full, y)
        m.gbm.append(g)
    return m


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    if model.lr is None:
        return np.full(len(x), model.base)
    eng = _eng_all(x, names, model.pca)
    full = _full(x, names, model.pca, model.use_raw)
    p_lr = _pred_lr(model.lr, eng, model.lr_cols)
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model.gbm], axis=0)
    p = model.w * p_gbm + (1 - model.w) * p_lr
    if model.cal is not None:
        p = model.cal.predict_proba(_logit(p)[:, None])[:, 1]
    p = np.where(np.isfinite(p), p, model.base)
    return np.clip(p, 0.0, 1.0)
