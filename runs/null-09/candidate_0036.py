"""Rapid-intensification probability: SHIPS-RII-style engineered predictors fed to a
blend of an L2 logistic regression and a shallow gradient-boosted tree model. The
regularization, tree shape, boosting length and blend weight, and whether the trees also see the
logistic model's out-of-fold logit as a stacked input, are chosen by Brier score under
cross-validation grouped by pseudo-storm tracks, so that consecutive fixes of the same
storm (overlapping 24 h outcomes) never sit on both sides of a fold split.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    """Raw columns plus physically motivated derived predictors."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    vmax = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    irsd = _col(x, names, "IRM1_p05") / 10.0
    cold = _col(x, names, "IRM1_p08")
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    pot = vmpi - vmax
    extra = np.column_stack([
        vmax - v12,
        vmax - v6,
        pot,
        np.clip(pot, 0, None) * np.exp(-np.clip(shdc, 0, None) / 15.0),
        shdc * vmax,
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        rhlo * np.exp(-np.clip(shdc, 0, None) / 20.0),
        (rhlo + rhmd) / 2.0,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        irsd,
        cold,
        np.log1p(np.clip(land, 0, None)),
        vmax,
        vmax ** 2 / 100.0,
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
    ])
    out = np.hstack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _make_lr(c):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def _pseudo_storms(x, feature_names):
    """Link fixes in the same basin within ~1 day and a few degrees into track groups."""
    names = list(feature_names)
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=-1.0)
    n = len(x)
    ok = np.isfinite(doy) & np.isfinite(lat) & np.isfinite(lon)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(doy[idx], kind="stable")]
    d = doy[order]
    rows, cols = [], []
    hi = np.searchsorted(d, d + 1.01, side="right")
    for k in range(len(order)):
        j = order[k + 1:hi[k]]
        if len(j) == 0:
            continue
        i = order[k]
        dlon = np.abs(lon[j] - lon[i]) % 360.0
        dlon = np.minimum(dlon, 360.0 - dlon)
        m = (basin[j] == basin[i]) & (np.abs(lat[j] - lat[i]) <= 3.0) & (dlon <= 5.0)
        rows.extend([i] * int(m.sum()))
        cols.extend(j[m].tolist())
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(g, directed=False)[1]


# Tree-shape candidates (max_leaf_nodes, min_samples_leaf, l2_regularization).
_GB_SHAPES = [(8, 40, 1.0), (4, 80, 1.0), (16, 20, 3.0)]


def _make_gb(seed=0, n_iter=400, shape=_GB_SHAPES[0]):
    leaves, min_leaf, l2 = shape
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf,
        l2_regularization=l2,
        max_features=0.5,
        random_state=seed,
    )


def _clip(p):
    return np.clip(p, 1e-4, 1 - 1e-4)


def _lr_logit(lr, f):
    p = _clip(lr.predict_proba(f)[:, 1])
    return np.log(p / (1 - p))[:, None]


def _oof_logit(f, y, groups, c, n_splits, seed=1):
    """Out-of-fold logistic logit for stacking, grouped by pseudo-storm."""
    out = np.full(len(y), np.nan)
    k = max(2, min(n_splits, int(y.sum()), len(y) - int(y.sum()), len(np.unique(groups))))
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(f, y, groups):
        if len(te) == 0 or y[tr].min() == y[tr].max():
            continue
        out[te] = _lr_logit(_make_lr(c).fit(f[tr], y[tr]), f[te])[:, 0]
    return out[:, None]


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int).ravel()
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"base": base}

    groups = _pseudo_storms(np.asarray(fit_x, dtype=np.float64), feature_names)
    cs = [0.003, 0.01, 0.03, 0.1]
    max_iter = 400
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos, len(y) - n_pos, len(np.unique(groups))))
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    folds = [(tr, te) for tr, te in skf.split(f, y, groups)
             if len(te) > 0 and y[tr].min() != y[tr].max()]
    oof_lr = {c: np.full(len(y), base) for c in cs}
    for tr, te in folds:
        for c in cs:
            oof_lr[c][te] = _make_lr(c).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
    best_c = min(cs, key=lambda c: np.mean((oof_lr[c] - y) ** 2))

    # Boosted-tree variants: plain features, or features plus a stacked logistic logit.
    variants = [(s, st) for st in (False, True) for s in _GB_SHAPES]
    oof_gb = {v: np.full((max_iter, len(y)), base) for v in variants}
    for tr, te in folds:
        stack_tr = _oof_logit(f[tr], y[tr], groups[tr], best_c, n_splits)
        stack_te = _lr_logit(_make_lr(best_c).fit(f[tr], y[tr]), f[te])
        for s, st in variants:
            ftr = np.hstack([f[tr], stack_tr]) if st else f[tr]
            fte = np.hstack([f[te], stack_te]) if st else f[te]
            gb = _make_gb(0, max_iter, s).fit(ftr, y[tr])
            k = -1
            for k, pk in enumerate(gb.staged_predict_proba(fte)):
                oof_gb[(s, st)][k, te] = pk[:, 1]
            if k >= 0:
                oof_gb[(s, st)][k + 1:, te] = oof_gb[(s, st)][k, te]

    gb_brier = {v: np.mean((oof_gb[v] - y) ** 2, axis=1)[29:] for v in variants}
    variant = min(variants, key=lambda v: gb_brier[v].min())
    shape, stacked = variant
    n_iter = int(np.argmin(gb_brier[variant]) + 30)
    p_lr, p_gb = oof_lr[best_c], oof_gb[variant][n_iter - 1]
    weights = np.linspace(0, 1, 21)
    briers = [np.mean((w * p_lr + (1 - w) * p_gb - y) ** 2) for w in weights]
    w = float(weights[int(np.argmin(briers))])

    lr = _make_lr(best_c).fit(f, y)
    gbs = []
    if w < 1:
        fg = np.hstack([f, _oof_logit(f, y, groups, best_c, n_splits)]) if stacked else f
        gbs = [_make_gb(seed, n_iter, shape).fit(fg, y) for seed in range(5)]
    return {"base": base, "w": w, "lr": lr, "gbs": gbs, "stacked": stacked}


def predict(model, x, feature_names):
    if "lr" not in model:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    p = model["w"] * model["lr"].predict_proba(f)[:, 1]
    if model["gbs"]:
        fg = np.hstack([f, _lr_logit(model["lr"], f)]) if model.get("stacked") else f
        pg = np.mean([g.predict_proba(fg)[:, 1] for g in model["gbs"]], axis=0)
        p = p + (1 - model["w"]) * pg
    return _clip(p)
