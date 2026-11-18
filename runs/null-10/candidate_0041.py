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
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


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


def _gam_features(x, feature_names):
    """Compact SHIPS-RII-style predictor set for the additive spline member."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    return np.column_stack([
        v0,
        v0 - v12,
        vmpi - v0,
        _col(x, names, "SHDC_h+000") / 10.0,
        _col(x, names, "SHRD_h+000") / 10.0,
        _col(x, names, "D200_h+000") / 10.0,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        _col(x, names, "NSST_h+000") / 10.0,
        np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)),
        _col(x, names, "IRM1_p03") / 10.0,
        _col(x, names, "IRM1_p09"),
        _col(x, names, "IRM1_p13") / 10.0,
        _col(x, names, "PW21_h+000") / 10.0,
        _col(x, names, "PW19_h+000"),
        np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
        _col(x, names, "init_lat"),
    ])


_HGB_ITERS = (150, 250, 400, 600, 800)


# (max_leaf_nodes, min_samples_leaf) candidates: the original setting plus a
# shallower, more heavily pooled one suited to the rare RI class.
_HGB_SHAPES = ((15, 40), (6, 80))


def _make_hgb(seed, n_iter=400, shape=_HGB_SHAPES[0]):
    return HistGradientBoostingClassifier(
        learning_rate=0.02,
        max_iter=n_iter,
        max_leaf_nodes=shape[0],
        min_samples_leaf=shape[1],
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_lr():
    return make_pipeline(
        # Missingness is informative (no 6 h or 12 h fix means a newly tracked
        # storm), and the penalty is picked by inner-CV Brier instead of fixed.
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 8),
            cv=4,
            scoring="neg_brier_score",
            max_iter=2000,
            l1_ratios=(0.0,),
            use_legacy_attributes=False,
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


def _make_gam():
    # Additive logistic model on cubic splines of a curated predictor set: smooth
    # and well calibrated like the linear member, but able to bend where the
    # physics does (RI odds peak at middling intensity, fall off sharply with shear).
    return make_pipeline(
        SimpleImputer(strategy="median"),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 8),
            cv=4,
            scoring="neg_brier_score",
            max_iter=2000,
            l1_ratios=(0.0,),
            use_legacy_attributes=False,
        ),
    )


_PRIOR = np.array([0.4, 0.2, 0.15, 0.25])


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _bin_groups(doy, basin):
    doy = np.where(np.isfinite(doy), doy, -8.0)
    basin = np.where(np.isfinite(basin), basin, -1.0)
    return (np.floor(doy / 8.0) * 3 + basin + 1).astype(int)


def _track_groups(x, names, doy, basin):
    """Rebuild storm tracks by chaining each case to its 6 h predecessor.

    A case is linked to any case on the same or previous day, in
    the same basin and a few degrees away, whose initial and 6 h-earlier
    intensities equal this case's 6 h and 12 h history.  Components are storms.
    """
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    n = len(x)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ok = np.isfinite(doy) & np.isfinite(basin) & np.isfinite(lat) & np.isfinite(lon) & np.isfinite(v0)
    by_day = {}
    for i in np.flatnonzero(ok):
        by_day.setdefault((int(round(doy[i])), int(basin[i])), []).append(i)
    for (d, bsn), idx in by_day.items():
        cand = by_day.get((d, bsn), []) + by_day.get((d - 1, bsn), [])
        if d == 1:
            cand = cand + by_day.get((365, bsn), []) + by_day.get((366, bsn), [])
        cand = np.array(cand)
        for j in idx:
            dist = np.hypot(lat[cand] - lat[j], (lon[cand] - lon[j]) * np.cos(np.radians(lat[j])))
            # The 6 h predecessor must match both this case's 6 h and 12 h history
            # (its own 6 h history) and lie close by, so coincidences between
            # storms in different years rarely chain.
            link = np.zeros(len(cand), dtype=bool)
            if np.isfinite(v6[j]):
                hist = np.where(np.isfinite(v12[j]) & np.isfinite(v6[cand]), v6[cand] == v12[j], True)
                link = (v0[cand] == v6[j]) & hist & (dist < 2.5) & (cand != j)
            if not link.any() and np.isfinite(v12[j]):
                # Bridge a single missing case through the 12 h predecessor.
                link = (v0[cand] == v12[j]) & (dist < 4.5) & (cand != j)
                if link.any():
                    link = cand == cand[link][np.argmin(dist[link])]
            for i in cand[link]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


def _storm_groups(x, feature_names):
    """Storm identity so folds do not split a storm: rebuilt tracks, else (basin, ~8-day window)."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    doy = _col(x, names, "day_of_year")
    basin = _col(x, names, "basin_is_al")
    if not np.isfinite(doy).any():
        return None
    bins = _bin_groups(doy, basin)
    try:
        tracks = _track_groups(x, names, doy, basin)
    except Exception:
        return bins
    sizes = np.bincount(tracks)
    # Sanity checks: chaining must find real tracks (multi-case storms) and stay
    # finer than the bins (occasional cross-year merges only coarsen groups,
    # which is harmless); otherwise keep the coarse bins.
    linked = np.mean(sizes[tracks] > 1)
    if linked < 0.5 or sizes.max() > np.bincount(bins).max():
        return bins
    return tracks


def _blend_weights(z, g, y, keep, groups=None):
    """Choose blend weights by out-of-fold Brier score, shrunk toward the prior.

    The prior split was set by hand; a simplex grid search on predictions the
    members never trained on lets the data say how much each member deserves,
    and averaging with the prior guards against fold noise.
    """
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits < 2:
        return _PRIOR, (0.0, 1.0), (400, _HGB_SHAPES[0])
    oof = np.zeros((len(y), 4))
    staged = np.zeros((len(y), len(_HGB_SHAPES) * len(_HGB_ITERS)))
    if groups is not None and len(np.unique(groups)) >= 4 * n_splits:
        folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        splits = list(folds.split(z, y, groups))
    else:
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        splits = list(folds.split(z, y))
    for k, (tr, te) in enumerate(splits):
        # One long boosting run per fold, read off at several lengths, so the
        # tree count is chosen on storm-held-out data rather than fixed.
        # Tree shape is chosen the same way, jointly with the tree count.
        for s, shape in enumerate(_HGB_SHAPES):
            m = _make_hgb(100 + k, max(_HGB_ITERS), shape).fit(z[tr], y[tr])
            for i, p in enumerate(m.staged_predict_proba(z[te])):
                if i + 1 in _HGB_ITERS:
                    staged[te, s * len(_HGB_ITERS) + _HGB_ITERS.index(i + 1)] = p[:, 1]
        zl_tr, zl_te = z[tr][:, keep], z[te][:, keep]
        oof[te, 1] = _make_lr().fit(zl_tr, y[tr]).predict_proba(zl_te)[:, 1]
        oof[te, 2] = _make_et(200).fit(zl_tr, y[tr]).predict_proba(zl_te)[:, 1]
        oof[te, 3] = _make_gam().fit(g[tr], y[tr]).predict_proba(g[te])[:, 1]
    j = int(np.argmin(np.mean((staged - y[:, None]) ** 2, axis=0)))
    n_iter = (_HGB_ITERS[j % len(_HGB_ITERS)], _HGB_SHAPES[j // len(_HGB_ITERS)])
    oof[:, 0] = staged[:, j]
    best, best_w = np.inf, _PRIOR
    grid = np.linspace(0.0, 1.0, 21)
    for a in grid:
        for b in grid:
            for c in grid:
                if a + b + c > 1.0 + 1e-9:
                    continue
                w = np.array([a, b, c, max(0.0, 1.0 - a - b - c)])
                score = np.mean((oof @ w - y) ** 2)
                if score < best:
                    best, best_w = score, w
    w = 0.5 * best_w + 0.5 * _PRIOR
    w = w / w.sum()
    # Platt recalibration of the blended logit: averaging members compresses
    # probabilities toward the mean, which the Brier score penalises.  Half-shrunk
    # toward the identity map and bounded to guard against fold noise.
    lb = _logit(oof @ w).reshape(-1, 1)
    cal = LogisticRegression(C=1e4, max_iter=1000).fit(lb, y)
    a, b = float(cal.intercept_[0]), float(cal.coef_[0, 0])
    if not (np.isfinite(a) and np.isfinite(b)):
        return w, (0.0, 1.0), n_iter
    a, b = 0.5 * a, 0.5 * float(np.clip(b, 0.7, 1.6)) + 0.5
    # Re-centre the intercept so the mean forecast matches the base rate.
    lo, hi = -3.0, 3.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(mid + b * lb[:, 0])))) < np.mean(y):
            lo = mid
        else:
            hi = mid
    return w, (0.5 * (lo + hi), b), n_iter


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2:
        return {"base": base, "hgb": None, "lr": None}

    keep = np.isfinite(z).any(axis=0)
    g = _gam_features(fit_x, feature_names)
    weights, calib, n_iter = _blend_weights(z, g, y, keep, _storm_groups(fit_x, feature_names))
    hgb = [_make_hgb(seed, *n_iter).fit(z, y) for seed in range(5)]
    lr = _make_lr().fit(z[:, keep], y)
    et = _make_et().fit(z[:, keep], y)
    gam = _make_gam().fit(g, y)
    return {"base": base, "hgb": hgb, "lr": lr, "et": et, "keep": keep, "w": weights,
            "calib": calib, "n_iter": n_iter, "gam": gam}


def predict(model, x, feature_names):
    if model["hgb"] is None:
        return np.full(len(x), model["base"])
    z = _features(x, feature_names)
    p_hgb = np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0)
    zl = z[:, model["keep"]]
    p_lr = model["lr"].predict_proba(zl)[:, 1]
    p_et = model["et"].predict_proba(zl)[:, 1]
    p_gam = model["gam"].predict_proba(_gam_features(x, feature_names))[:, 1]
    w = model.get("w", _PRIOR)
    p = w[0] * p_hgb + w[1] * p_lr + w[2] * p_et + w[3] * p_gam
    a, b = model.get("calib", (0.0, 1.0))
    p = 1.0 / (1.0 + np.exp(-(a + b * _logit(p))))
    return np.clip(p, 1e-4, 1 - 1e-4)
