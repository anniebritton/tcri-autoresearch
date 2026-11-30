"""Blend of a regularized logistic regression on SHIPS-RII style predictors, a small
L2-penalised neural net on the engineered predictors (each with standardised or
quantile-normal inputs, chosen by out-of-fold Brier), and a
k-nearest-neighbour member on quantile-normal core predictors, and a
shallow, seed-bagged LightGBM on engineered features, optionally plus a curated
subset of raw columns (chosen by out-of-fold Brier), with an optional Platt recalibration of the blend.

Members are tuned with folds built from contiguous row blocks dealt round-robin, which
keeps cases from one storm mostly together while each fold spans the whole record, and the blend weight is chosen on out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer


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


class _Model:
    pass


def _lr_design(eng, med, mu, sd, cols, qt=None):
    z = eng[:, cols].copy()
    miss = np.isnan(z)
    if qt is not None:
        # Rank-based map to a standard normal: tames skewed predictors (land distance,
        # ocean heat, vorticity) so no single tail dominates the linear or net fit.
        z = np.where(miss, 0.0, np.nan_to_num(qt.transform(z), nan=0.0))
        return np.column_stack([np.clip(z, -5, 5), miss.any(axis=1).astype(float)])
    z = np.where(miss, med[None, :], z)
    z = (z - mu) / sd
    z = np.clip(z, -5, 5)
    return np.column_stack([z, miss.any(axis=1).astype(float)])


def _scaler(z, quantile):
    med = np.nanmedian(z, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    zi = np.where(np.isnan(z), med[None, :], z)
    mu = zi.mean(axis=0)
    sd = zi.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    qt = None
    if quantile:
        qt = QuantileTransformer(n_quantiles=min(200, len(z)),
                                 output_distribution="normal", subsample=10**9)
        qt.fit(z)
    return med, mu, sd, qt


def _fit_lr(eng, y, cols, quantile=False):
    med, mu, sd, qt = _scaler(eng[:, cols], quantile)
    clf = LogisticRegression(C=0.3, max_iter=2000)
    clf.fit(_lr_design(eng, med, mu, sd, cols, qt), y)
    return (clf, med, mu, sd, qt)


def _pred_lr(lr, eng, cols):
    clf, med, mu, sd, qt = lr
    return clf.predict_proba(_lr_design(eng, med, mu, sd, cols, qt))[:, 1]


# Small, strongly L2-penalised neural net on all standardised engineered features:
# a smooth nonlinear member whose errors differ from both the linear and tree members.
_NN_SEEDS = [0, 1, 2, 3, 4]


def _fit_nn(eng, y, quantile=False):
    cols = list(range(eng.shape[1]))
    med, mu, sd, qt = _scaler(eng, quantile)
    z = _lr_design(eng, med, mu, sd, cols, qt)
    nets = []
    for s in _NN_SEEDS:
        net = MLPClassifier(hidden_layer_sizes=(16,), alpha=3.0, max_iter=300,
                            learning_rate_init=0.003, random_state=s)
        net.fit(z, y)
        nets.append(net)
    return (nets, med, mu, sd, qt)


def _pred_nn(nn, eng):
    nets, med, mu, sd, qt = nn
    z = _lr_design(eng, med, mu, sd, list(range(eng.shape[1])), qt)
    return np.mean([n.predict_proba(z)[:, 1] for n in nets], axis=0)


# k-nearest-neighbour member on quantile-normal core SHIPS-RII predictors (12 h
# intensity change, potential, shear, low-level humidity, 200 hPa divergence, ocean
# heat, IR spread and cold-cloud cover, intensity): a local, assumption-free
# estimate whose errors differ from the linear, net and tree members.
_KNN_COLS = [0, 2, 4, 7, 9, 10, 12, 13, 27]
_KNN_K = [50, 100, 200]


def _fit_knn(eng, y, k):
    med, mu, sd, qt = _scaler(eng[:, _KNN_COLS], True)
    z = _lr_design(eng, med, mu, sd, _KNN_COLS, qt)[:, :-1]
    clf = KNeighborsClassifier(n_neighbors=min(k, len(y) - 1))
    clf.fit(z, y)
    return (clf, med, mu, sd, qt)


def _pred_knn(kn, eng):
    clf, med, mu, sd, qt = kn
    z = _lr_design(eng, med, mu, sd, _KNN_COLS, qt)[:, :-1]
    return clf.predict_proba(z)[:, list(clf.classes_).index(1)]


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


def _full(x, names, use_raw=True):
    names = list(names)
    if not use_raw:
        return _engineer(x, names)
    raw = np.column_stack([_col(x, names, c) for c in _RAW_KEEP])
    return np.column_stack([raw, _engineer(x, names)])


def _logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _block_folds(n, k, n_blocks=40):
    """Split rows into contiguous blocks (keeping each storm's cases mostly together)
    and deal the blocks to folds round-robin, so every fold spans the whole record
    (all years and both basins) instead of one contiguous stretch of it."""
    n_blocks = max(k, min(n_blocks, n // 25))
    block = np.minimum((np.arange(n) * n_blocks) // n, n_blocks - 1)
    fold = block % k
    idx = np.arange(n)
    return [(idx[fold != f], idx[fold == f]) for f in range(k)]


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    eng = _engineer(x, names)
    fulls = {True: _full(x, names, True), False: _full(x, names, False)}
    m = _Model()
    m.base = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))

    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        m.lr = None
        m.gbm = None
        m.nn = None
        m.knn = None
        return m

    k = 5
    qmodes = (False, True)
    oof_lrs = {q: np.full(len(y), m.base) for q in qmodes}
    oof_nns = {q: np.full(len(y), m.base) for q in qmodes}
    oof_knns = {kk: np.full(len(y), m.base) for kk in _KNN_K}
    oof_gbm = {u: np.full((len(_ITER_GRID), len(y)), m.base) for u in fulls}
    for tr, va in _block_folds(len(y), k):
        if y[tr].sum() < 3:
            continue
        for q in qmodes:
            lr = _fit_lr(eng[tr], y[tr], _LR_COLS, q)
            oof_lrs[q][va] = _pred_lr(lr, eng[va], _LR_COLS)
            oof_nns[q][va] = _pred_nn(_fit_nn(eng[tr], y[tr], q), eng[va])
        for kk in _KNN_K:
            oof_knns[kk][va] = _pred_knn(_fit_knn(eng[tr], y[tr], kk), eng[va])
        for u, f in fulls.items():
            g = lgb.LGBMClassifier(n_estimators=_ITER_GRID[-1], **_GBM_PARAMS)
            g.fit(f[tr], y[tr])
            for j, it in enumerate(_ITER_GRID):
                oof_gbm[u][j, va] = g.predict_proba(f[va], num_iteration=it)[:, 1]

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

    # Input scaling (standardised or quantile-normal) for the logistic and net
    # members, each chosen on pooled out-of-fold Brier.
    m.lr_q = min(qmodes, key=lambda q: np.mean((oof_lrs[q] - y) ** 2))
    m.nn_q = min(qmodes, key=lambda q: np.mean((oof_nns[q] - y) ** 2))
    oof_lr, oof_nn = oof_lrs[m.lr_q], oof_nns[m.nn_q]
    m.knn_k = min(_KNN_K, key=lambda kk: np.mean((oof_knns[kk] - y) ** 2))
    oof_knn = oof_knns[m.knn_k]

    # Simplex weights (trees, logistic, net, neighbours) chosen on pooled
    # out-of-fold Brier; a zero weight drops a member.
    best = None
    for a in range(21):
        for b in range(21 - a):
            for c in range(21 - a - b):
                wg, wl, wk = a / 20.0, b / 20.0, c / 20.0
                wn = (20 - a - b - c) / 20.0
                sc = np.mean((wg * og + wl * oof_lr + wn * oof_nn + wk * oof_knn
                              - y) ** 2)
                if best is None or sc < best[0] - 1e-12:
                    best = (sc, wg, wl, wn, wk)
    _, m.w, m.wl, m.wn, m.wk = best

    # Platt recalibration of the blend, kept only if it lowers out-of-fold Brier.
    blend = m.w * og + m.wl * oof_lr + m.wn * oof_nn + m.wk * oof_knn
    cal = LogisticRegression(C=1.0, max_iter=1000)
    cal.fit(_logit(blend)[:, None], y)
    p_cal = cal.predict_proba(_logit(blend)[:, None])[:, 1]
    m.cal = cal if np.mean((p_cal - y) ** 2) < np.mean((blend - y) ** 2) else None

    m.lr = _fit_lr(eng, y, _LR_COLS, m.lr_q)
    m.nn = _fit_nn(eng, y, m.nn_q) if m.wn > 0 else None
    m.knn = _fit_knn(eng, y, m.knn_k) if m.wk > 0 else None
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
    eng = _engineer(x, names)
    full = _full(x, names, model.use_raw)
    p_lr = _pred_lr(model.lr, eng, _LR_COLS)
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model.gbm], axis=0)
    p = model.w * p_gbm + model.wl * p_lr
    if model.nn is not None:
        p = p + model.wn * _pred_nn(model.nn, eng)
    if model.knn is not None:
        p = p + model.wk * _pred_knn(model.knn, eng)
    if model.cal is not None:
        p = model.cal.predict_proba(_logit(p)[:, None])[:, 1]
    p = np.where(np.isfinite(p), p, model.base)
    return np.clip(p, 0.0, 1.0)
