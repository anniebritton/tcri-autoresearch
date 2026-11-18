"""Rapid-intensification probability: blend of gradient boosting and regularised logistic regression.

Both models see the raw SHIPS-style predictors plus a few physically motivated derived
features (recent intensity trend, intensification potential, shear and moisture terms).
Averaging a flexible tree model with a smooth linear model keeps the probabilities
well calibrated, which is what the Brier score rewards.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import radius_neighbors_graph
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    ohc = _col(x, names, "NOHC_h+000")
    land = _col(x, names, "distance_to_land_km")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw = _col(x, names, "PW21_h+000") / 10.0
    pw_dry = _col(x, names, "PW19_h+000")
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v6,
        v0 - v12,
        pot,
        pot / np.maximum(vmpi, 1.0),
        np.clip(pot, 0, None) * np.clip(1.0 - shdc / 30.0, 0, None),
        shdc * np.clip(pot, 0, None),
        np.minimum(shdc, shrd),
        (rhlo + rhmd) / 2.0,
        sst - 26.0,
        np.log1p(np.clip(ohc, 0, None)),
        np.log1p(np.clip(land, 0, None)),
        ir_sd,
        ir_cold,
        v0 ** 2 / 100.0,
        ir_mean,
        ir_core - ir_mean,
        d200,
        pw,
        pw_dry,
        (v0 - v12) * np.clip(1.0 - shdc / 30.0, 0, None),
    ])
    return np.column_stack([x, extra])


def _make_hgb(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.02,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_lr(cv=4):
    return make_pipeline(
        # Missingness is informative (no 6 h or 12 h fix means a newly tracked
        # storm), and the penalty is picked by inner-CV Brier instead of fixed.
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 8),
            cv=cv,
            scoring="neg_brier_score",
            max_iter=2000,
        ),
    )


def _make_et(n_estimators=500):
    # Heavily averaged randomized trees: a third, structurally different member
    # whose errors are only loosely correlated with the boosted trees.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


_PRIOR = np.array([0.5, 0.3, 0.2])


def _storm_groups(x, feature_names):
    """Pseudo storm ids: chain fixes that are close in basin, position and date.

    Neighbouring 6-hourly fixes of one storm are near-duplicates, so shuffled
    folds leak and flatter the tree members. Linking fixes within a few degrees
    and about a day of each other recovers storm tracks well enough to keep each
    track inside one fold. If chaining collapses into a few giant groups the
    radius is tightened; failing that, every row is its own group.
    """
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    doy = _col(x, names, "day_of_year")
    basin = _col(x, names, "basin_is_al")
    n = len(x)
    if not (np.isfinite(lat).any() and np.isfinite(lon).any() and np.isfinite(doy).any()):
        return np.arange(n)
    lat = np.where(np.isfinite(lat), lat, np.nanmedian(lat))
    lon = np.where(np.isfinite(lon), lon, np.nanmedian(lon))
    doy = np.where(np.isfinite(doy), doy, np.nanmedian(doy))
    basin = np.where(np.isfinite(basin), basin, 0.5)
    coords = np.column_stack([
        lat,
        lon * np.cos(np.deg2rad(np.clip(lat, -80, 80))),
        doy * 3.0,
        basin * 1000.0,
    ])
    for radius in (5.0, 3.5, 2.5, 1.5):
        graph = radius_neighbors_graph(coords, radius, mode="connectivity")
        _, labels = connected_components(graph, directed=False)
        if np.bincount(labels).max() <= 0.1 * n:
            return labels
    return np.arange(n)


def _folds(z, y, groups, n_splits, seed=0):
    if len(np.unique(groups)) >= 2 * n_splits:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(cv.split(z, y, groups))
        if all(np.unique(y[tr]).size == 2 for tr, _ in splits):
            return splits
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(z, y))


def _blend_weights(z, y, keep, groups):
    """Choose blend weights by out-of-fold Brier score, shrunk toward the prior.

    The 50/30/20 split was set by hand; a simplex grid search on predictions the
    members never trained on lets the data say how much each member deserves,
    and averaging with the prior guards against fold noise. Folds are split by
    pseudo storm so the trees cannot score well by memorising neighbouring fixes.
    """
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits < 2:
        return _PRIOR
    oof = np.zeros((len(y), 3))
    for k, (tr, te) in enumerate(_folds(z, y, groups, n_splits)):
        oof[te, 0] = _make_hgb(100 + k).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        zl_tr, zl_te = z[tr][:, keep], z[te][:, keep]
        oof[te, 1] = _make_lr().fit(zl_tr, y[tr]).predict_proba(zl_te)[:, 1]
        oof[te, 2] = _make_et(200).fit(zl_tr, y[tr]).predict_proba(zl_te)[:, 1]
    best, best_w = np.inf, _PRIOR
    grid = np.linspace(0.0, 1.0, 21)
    for a in grid:
        for b in grid:
            if a + b > 1.0 + 1e-9:
                continue
            w = np.array([a, b, max(0.0, 1.0 - a - b)])
            score = np.mean((oof @ w - y) ** 2)
            if score < best:
                best, best_w = score, w
    w = 0.5 * best_w + 0.5 * _PRIOR
    return w / w.sum()


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2:
        return {"base": base, "hgb": None, "lr": None}

    keep = np.isfinite(z).any(axis=0)
    groups = _storm_groups(fit_x, feature_names)
    weights = _blend_weights(z, y, keep, groups)
    hgb = [_make_hgb(seed).fit(z, y) for seed in range(5)]
    n_inner = int(min(4, np.bincount(y).min()))
    inner = _folds(z, y, groups, n_inner, seed=1) if n_inner >= 2 else 4
    lr = _make_lr(inner).fit(z[:, keep], y)
    et = _make_et().fit(z[:, keep], y)
    return {"base": base, "hgb": hgb, "lr": lr, "et": et, "keep": keep, "w": weights}


def predict(model, x, feature_names):
    if model["hgb"] is None:
        return np.full(len(x), model["base"])
    z = _features(x, feature_names)
    p_hgb = np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0)
    zl = z[:, model["keep"]]
    p_lr = model["lr"].predict_proba(zl)[:, 1]
    p_et = model["et"].predict_proba(zl)[:, 1]
    w = model.get("w", _PRIOR)
    p = w[0] * p_hgb + w[1] * p_lr + w[2] * p_et
    return np.clip(p, 1e-4, 1 - 1e-4)
