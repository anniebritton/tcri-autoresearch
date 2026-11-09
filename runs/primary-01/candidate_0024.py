"""Rapid-intensification probability: stacked logistic regression, seed-bagged
gradient boosting, and a random forest on SHIPS predictors plus engineered
RI-relevant features.

Out-of-fold predictions of the three base models are combined by a logistic stacker on
their logits (which also recalibrates them), then base models are refit on all rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_GB_SEEDS = (0, 1, 2, 3, 4)


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    c = lambda n: _col(x, names, n)
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12_fill = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    shdc = c("SHDC_h+000") / 10.0
    rhmd = c("RHMD_h+000")
    ohc = np.where(np.isnan(c("NOHC_h+000")), c("COHC_h+000"), c("NOHC_h+000"))
    doy = c("day_of_year")
    ang = 2.0 * np.pi * doy / 365.25
    ir_trend = [c("IRM1_p%02d" % k) - c("IRM3_p%02d" % k) for k in (2, 3, 8, 10, 16)]
    with np.errstate(divide="ignore", invalid="ignore"):
        pot_frac = pot / np.where(vmpi > 0, vmpi, np.nan)
    extra = np.column_stack([
        dv6,
        dv12_fill,
        pot,
        np.log1p(np.clip(pot, 0, None)),
        pot_frac,
        v0 ** 2 / 100.0,
        np.isnan(v12).astype(float),
        np.isnan(c("IRM1_p02")).astype(float),
        np.log1p(np.clip(shdc, 0, None)),
        np.clip(pot, 0, None) / (1.0 + shdc),
        rhmd / (1.0 + shdc),
        np.log1p(np.clip(ohc, 0, None)),
        np.log1p(np.clip(c("distance_to_land_km"), 0, None)),
        np.sin(ang),
        np.cos(ang),
        dv12_fill * np.clip(pot, 0, None) / 100.0,
    ] + ir_trend)
    return np.hstack([x, extra])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=3000),
    )


def _make_gb(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_rf():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


def _storm_groups(x, feature_names):
    """Approximate storm identifiers by chaining 6-hourly fixes: a later fix's
    6 h-before intensity equals an earlier fix's current intensity (and likewise one
    step further back), in the same basin, within a day and a few degrees."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    doy = np.round(_col(x, names, "day_of_year"))
    basin = _col(x, names, "basin_is_al")
    n = len(x)
    ok = ~(np.isnan(v0) | np.isnan(lat) | np.isnan(lon) | np.isnan(doy))
    rows, cols = [], []
    buckets = {}
    for i in np.flatnonzero(ok):
        buckets.setdefault((basin[i], doy[i]), []).append(i)
    for (b, d), idx_i in buckets.items():
        idx_i = np.asarray(idx_i)
        idx_j = np.asarray(buckets.get((b, d), []) + buckets.get((b, d + 1), []))
        same_v = v6[idx_j][None, :] == v0[idx_i][:, None]
        back = v12[idx_j][None, :] == v6[idx_i][:, None]
        back |= np.isnan(v12[idx_j])[None, :] | np.isnan(v6[idx_i])[:, None]
        dlat = lat[idx_j][None, :] - lat[idx_i][:, None]
        dlon = (lon[idx_j][None, :] - lon[idx_i][:, None]) * np.cos(np.radians(lat[idx_i]))[:, None]
        near = dlat ** 2 + dlon ** 2 < 9.0
        a, k = np.nonzero(same_v & back & near)
        rows.extend(idx_i[a])
        cols.extend(idx_j[k])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _folds(X, y, groups, n_splits):
    if len(np.unique(groups)) >= 2 * n_splits:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        return list(cv.split(X, y, groups))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    return list(cv.split(X, y))


def _fit_gb(X, y):
    return [_make_gb(s).fit(X, y) for s in _GB_SEEDS]


def _pred_gb(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(p_lr, p_gb, p_rf):
    return np.column_stack([_logit(p_lr), _logit(p_gb), _logit(p_rf)])


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    stacker = None
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits >= 2:
        oof_lr = np.zeros(len(y))
        oof_gb = np.zeros(len(y))
        oof_rf = np.zeros(len(y))
        # Folds keep each reconstructed storm together, so near-duplicate 6-hourly
        # fixes of one storm cannot leak into the out-of-fold stacker inputs.
        groups = _storm_groups(fit_x, feature_names)
        for tr, te in _folds(X, y, groups, n_splits):
            oof_lr[te] = _make_lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            oof_gb[te] = _pred_gb(_fit_gb(X[tr], y[tr]), X[te])
            oof_rf[te] = _make_rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        S = _stack_x(oof_lr, oof_gb, oof_rf)
        stacker = LogisticRegression(C=1.0, max_iter=1000).fit(S, y)
        # Fall back to a simple average if stacking doesn't beat it out of fold.
        avg = 0.5 * (oof_lr + oof_gb)
        if np.mean((stacker.predict_proba(S)[:, 1] - y) ** 2) > np.mean((avg - y) ** 2):
            stacker = None

    lr = _make_lr().fit(X, y)
    gb = _fit_gb(X, y)
    rf = _make_rf().fit(X, y)
    return {"const": None, "lr": lr, "gb": gb, "rf": rf, "stacker": stacker}


def predict(model, x, feature_names):
    if model["const"] is not None:
        return np.full(len(x), model["const"])
    X = _features(x, feature_names)
    p_lr = model["lr"].predict_proba(X)[:, 1]
    p_gb = _pred_gb(model["gb"], X)
    p_rf = model["rf"].predict_proba(X)[:, 1]
    if model["stacker"] is not None:
        p = model["stacker"].predict_proba(_stack_x(p_lr, p_gb, p_rf))[:, 1]
    else:
        p = 0.5 * (p_lr + p_gb)
    return np.clip(p, 0.0, 1.0)
