"""Rapid-intensification probability: SHIPS-RII-style engineered predictors fed to a
blend of an L2 logistic regression and a shallow gradient-boosted tree model (IR trends, SST and OHC anomalies, upshear dry air and
shear heading included as predictors). The
regularization, tree shape, boosting length and blend weight are chosen by Brier score under
cross-validation grouped by pseudo-storm tracks, so that consecutive fixes of the same
storm (overlapping 24 h outcomes) never sit on both sides of a fold split. A logistic
recalibration of the two members' logits replaces the linear blend when nested CV favors it.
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
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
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
        cold - _col(x, names, "IRM3_p08"),
        _col(x, names, "IRM1_p10") - _col(x, names, "IRM3_p10"),
        irsd - _col(x, names, "IRM3_p05") / 10.0,
        (_col(x, names, "IRM1_p16") - _col(x, names, "IRM3_p16")) / 10.0,
        sst - _col(x, names, "XNST_h+000") / 10.0,
        ohc - _col(x, names, "XOHC_h+000"),
        _col(x, names, "PW19_h+000") * np.clip(shdc, 0, None) / 10.0,
        np.sin(sddc),
        np.cos(sddc),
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


def _make_gb(seed=0, n_iter=800, shape=_GB_SHAPES[0]):
    leaves, min_leaf, l2 = shape
    return HistGradientBoostingClassifier(
        learning_rate=0.015,
        max_iter=n_iter,
        max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf,
        l2_regularization=l2,
        max_features=0.5,
        random_state=seed,
    )


def _clip(p):
    return np.clip(p, 1e-4, 1 - 1e-4)


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int).ravel()
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"base": base}

    groups = _pseudo_storms(np.asarray(fit_x, dtype=np.float64), feature_names)
    cs = [0.003, 0.01, 0.03, 0.1]
    max_iter = 800
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos, len(y) - n_pos, len(np.unique(groups))))
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    oof_lr = {c: np.full(len(y), base) for c in cs}
    oof_gb = {s: np.full((max_iter, len(y)), base) for s in _GB_SHAPES}
    for tr, te in skf.split(f, y, groups):
        if len(te) == 0 or y[tr].min() == y[tr].max():
            continue
        for c in cs:
            oof_lr[c][te] = _make_lr(c).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        for s in _GB_SHAPES:
            gb = _make_gb(0, max_iter, s).fit(f[tr], y[tr])
            k = -1
            for k, pk in enumerate(gb.staged_predict_proba(f[te])):
                oof_gb[s][k, te] = pk[:, 1]
            if k >= 0:
                oof_gb[s][k + 1:, te] = oof_gb[s][k, te]

    best_c = min(cs, key=lambda c: np.mean((oof_lr[c] - y) ** 2))
    gb_brier = {s: np.mean((oof_gb[s] - y) ** 2, axis=1)[59:] for s in _GB_SHAPES}
    shape = min(_GB_SHAPES, key=lambda s: gb_brier[s].min())
    n_iter = int(np.argmin(gb_brier[shape]) + 60)
    p_lr, p_gb = oof_lr[best_c], oof_gb[shape][n_iter - 1]
    weights = np.linspace(0, 1, 21)
    briers = [np.mean((w * p_lr + (1 - w) * p_gb - y) ** 2) for w in weights]
    w = float(weights[int(np.argmin(briers))])
    stack = _choose_stacker(p_lr, p_gb, y, groups, weights)

    lr = _make_lr(best_c).fit(f, y)
    need_gb = w < 1 or stack is not None
    gbs = [_make_gb(seed, n_iter, shape).fit(f, y) for seed in range(5)] if need_gb else []
    return {"base": base, "w": w, "lr": lr, "gbs": gbs, "stack": stack}


def _logits(p_lr, p_gb):
    p = _clip(np.column_stack([p_lr, p_gb]))
    return np.log(p / (1 - p))


def _choose_stacker(p_lr, p_gb, y, groups, weights):
    """Logistic recalibration of the two members' logits, kept only if it beats the
    linear blend when both are tuned and scored under nested storm-grouped CV."""
    z = _logits(p_lr, p_gb)
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos, len(y) - n_pos, len(np.unique(groups))))
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=1)
    se_lin, se_stk = 0.0, 0.0
    for tr, te in skf.split(z, y, groups):
        if len(te) == 0 or y[tr].min() == y[tr].max():
            return None
        b = [np.mean((v * p_lr[tr] + (1 - v) * p_gb[tr] - y[tr]) ** 2) for v in weights]
        v = weights[int(np.argmin(b))]
        se_lin += np.sum((v * p_lr[te] + (1 - v) * p_gb[te] - y[te]) ** 2)
        st = LogisticRegression(C=1.0, max_iter=1000).fit(z[tr], y[tr])
        se_stk += np.sum((st.predict_proba(z[te])[:, 1] - y[te]) ** 2)
    if se_stk >= se_lin:
        return None
    return LogisticRegression(C=1.0, max_iter=1000).fit(z, y)


def predict(model, x, feature_names):
    if "lr" not in model:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    p = model["w"] * model["lr"].predict_proba(f)[:, 1]
    if model.get("stack") is not None:
        pl = model["lr"].predict_proba(f)[:, 1]
        pg = np.mean([g.predict_proba(f)[:, 1] for g in model["gbs"]], axis=0)
        return _clip(model["stack"].predict_proba(_logits(pl, pg))[:, 1])
    if model["gbs"]:
        pg = np.mean([g.predict_proba(f)[:, 1] for g in model["gbs"]], axis=0)
        p = p + (1 - model["w"]) * pg
    return _clip(p)
