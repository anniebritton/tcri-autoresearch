"""Rapid-intensification probability: stacked blend of five diverse members.

Physically motivated features (potential-intensity headroom, recent intensity trend,
shear, moisture) are added to the raw SHIPS-style predictors. Members are regularized
histogram gradient boosting, an L2 logistic regression, an additive spline-logistic
model on a few key physical predictors, extremely randomized trees, and a bootstrapped
random forest. Boosting
length, tree shape, optional physically signed monotone constraints on the
engineered columns, the two logistic members' L2 strengths, and non-negative blend weights (summing to one), are chosen by
stratified cross-validation, grouped by storm tracks reconstructed from the 6 h and 12 h intensity history and
position (falling back to basin-season bins) so a storm's near-duplicate 6-hourly
rows stay on one side of each split, to minimise the Brier score. The blend is then
recalibrated by a logit-space stack (intercept plus non-negative slopes) fitted to the
same out-of-fold predictions, kept only if it lowers their Brier score.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

ITER_GRID = (100, 200, 400)
# Boosting tree shapes (max leaf nodes, min samples per leaf) tried in cross-validation,
# from shallow and heavily pooled to the original deeper setting.
SHAPE_GRID = ((7, 80), (15, 40), (31, 20))
N_SEEDS = 5
N_REPEATS = 2
# Width in days of the seasonal bins that, within a basin, stand in for storm identity
# when splitting for cross-validation.
GROUP_DAYS = 10
# Storm-track reconstruction for cross-validation: largest centre displacement (km) allowed
# when linking a row to the row 6 h and 12 h earlier, the smallest mean track length that
# counts as successful chaining, and the largest share of rows one track may hold.
LINK_KM = (300.0, 550.0)
MIN_TRACK_ROWS = 3.0
MAX_TRACK_SHARE = 0.05
# Columns of the engineered block used by the additive spline model: headroom,
# 6 h trend, log deep shear, mid-level moisture, log ocean heat content, init intensity.
SPLINE_COLS = (0, 4, 5, 7, 8)
# Inverse L2 strengths tried in cross-validation for the logistic and spline members.
LOGIT_C_GRID = (0.01, 0.05, 0.2)
SPLINE_C_GRID = (0.03, 0.1, 0.3)
# Expected sign of each engineered column's effect on rapid-intensification odds, used as
# an optional monotone constraint on boosting: headroom, recent intensification,
# moisture, ocean heat and SST raise the odds, shear lowers them, more distance from land
# raises them; the headroom-intensity product and the ocean anomalies are free.
ENGINEERED_SIGNS = (1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1, 0, 1, 0, 0, 0)
MONO_GRID = (False, True)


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
    rhmd = _col(x, names, "RHMD_h+000")
    rhlo = _col(x, names, "RHLO_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    # Departures of the analysed ocean from its climatology (warm or deep anomalies feed
    # intensification beyond what the climatological season already implies).
    sst_anom = sst - _col(x, names, "XDST_h+000") / 10.0
    nsst_anom = (_col(x, names, "NSST_h+000") - _col(x, names, "XNST_h+000")) / 10.0
    ohc_anom = ohc - _col(x, names, "XOHC_h+000")
    with np.errstate(invalid="ignore", divide="ignore"):
        extra = np.column_stack([
            vmpi - v0,
            (vmpi - v0) / np.maximum(vmpi, 1.0),
            v0 - v6,
            v0 - v12,
            np.where(np.isnan(v6), (v0 - v12) / 2.0, v0 - v6),
            np.log1p(np.maximum(shdc, 0.0)),
            np.log1p(np.maximum(shrd, 0.0)),
            (rhmd + rhlo) / 2.0,
            np.log1p(np.maximum(ohc, 0.0)),
            sst,
            (vmpi - v0) / (1.0 + shdc),
            v0 * (vmpi - v0),
            np.log1p(np.maximum(land, 0.0)),
            sst_anom,
            nsst_anom,
            ohc_anom,
        ])
    return np.hstack([x, extra])


def _monotone(n_raw, mono):
    """Per-column constraint vector for boosting, or None when unconstrained."""
    if not mono:
        return None
    return np.concatenate([np.zeros(n_raw, dtype=int), ENGINEERED_SIGNS])


def _hgb(n_iter, seed=0, shape=(15, 40), cst=None):
    return HistGradientBoostingClassifier(
        monotonic_cst=cst,
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=shape[0],
        min_samples_leaf=shape[1],
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _logit(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def _spline_inputs(z, n_raw, names):
    v0 = _col(z, list(names), "init_intensity_kt")
    cols = [z[:, n_raw + c] for c in SPLINE_COLS] + [v0]
    return np.column_stack(cols)


def _spline_logit(c=0.1):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3, extrapolation="constant"),
        LogisticRegression(C=c, max_iter=3000),
    )


def _extra(seed=0):
    return ExtraTreesClassifier(
        n_estimators=600,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=seed,
    )


def _forest(seed=0):
    # Bootstrapped, best-split trees: correlated differently with the boosting and
    # extremely randomized members, giving the stack another nearly independent vote.
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=10,
        max_features="sqrt",
        max_samples=0.7,
        n_jobs=-1,
        random_state=seed,
    )


def _impute():
    return SimpleImputer(strategy="median")


def _blend_weights(p, y):
    """Non-negative weights summing to one that minimise Brier score of p @ w."""
    k = p.shape[1]

    def loss(w):
        return np.mean((p @ w - y) ** 2)

    res = minimize(
        loss, np.full(k, 1.0 / k), method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w = np.clip(res.x if res.success else np.full(k, 1.0 / k), 0.0, None)
    return w / w.sum()


def _logit_of(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _logit_stack(p, y, w):
    """Intercept and non-negative member slopes in logit space minimising Brier score.

    Starts from the linear blend's weights; the intercept and free overall scale let the
    stack correct the blend's calibration, which a convex average cannot do.
    """
    lp = _logit_of(p)
    k = p.shape[1]

    def loss(c):
        q = 1.0 / (1.0 + np.exp(-(c[0] + lp @ c[1:])))
        return np.mean((q - y) ** 2)

    res = minimize(
        loss, np.concatenate([[0.0], w]), method="L-BFGS-B",
        bounds=[(None, None)] + [(0.0, None)] * k,
    )
    return res.x if np.all(np.isfinite(res.x)) else None


def _combine(p, model):
    c = model.get("stack")
    if c is None:
        return p @ np.asarray(model["w"])
    c = np.asarray(c)
    return 1.0 / (1.0 + np.exp(-(c[0] + _logit_of(p) @ c[1:])))


def _clean(z):
    z = np.where(np.isfinite(z), z, np.nan)
    return z


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _storm_groups(x, names):
    """Reconstructed storm identity, or None when the rows cannot be chained reliably.

    A row is linked to an earlier row of the same basin, on the same or previous day, whose
    initial intensity equals this row's 6 h (or 12 h) earlier intensity and whose centre
    lies within a plausible 6 h (or 12 h) motion; linked rows are joined into tracks.
    """
    doy = _col(x, names, "day_of_year")
    basin = _col(x, names, "basin_is_al")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    v0 = _col(x, names, "init_intensity_kt")
    prev = [
        (_col(x, names, "intensity_6h_before_kt"), LINK_KM[0]),
        (_col(x, names, "intensity_12h_before_kt"), LINK_KM[1]),
    ]
    if not all(np.isfinite(a).all() for a in (doy, basin, lat, lon, v0)):
        return None
    day = np.round(doy).astype(int)
    buckets = {}
    for i, key in enumerate(zip(basin.astype(int), day)):
        buckets.setdefault(key, []).append(i)
    buckets = {k: np.asarray(v) for k, v in buckets.items()}
    parent = np.arange(len(x))
    for j in range(len(x)):
        b = int(basin[j])
        days = [day[j], day[j] - 1] + ([365, 366] if day[j] == 1 else [])
        cand = [buckets[(b, d)] for d in days if (b, d) in buckets]
        if not cand:
            continue
        cand = np.concatenate(cand)
        cand = cand[cand != j]
        dy = (lat[cand] - lat[j]) * 111.0
        dx = ((lon[cand] - lon[j] + 180.0) % 360.0 - 180.0) * 111.0 * np.cos(
            np.radians(lat[j]))
        dist = np.hypot(dx, dy)
        for vp, km in prev:
            if not np.isfinite(vp[j]):
                continue
            hit = cand[(np.abs(v0[cand] - vp[j]) < 0.5) & (dist < km)]
            for i in hit:
                ri, rj = _find(parent, i), _find(parent, j)
                if ri != rj:
                    parent[ri] = rj
    groups = np.array([_find(parent, i) for i in range(len(x))])
    sizes = np.bincount(np.unique(groups, return_inverse=True)[1])
    if sizes.mean() < MIN_TRACK_ROWS or sizes.max() > MAX_TRACK_SHARE * len(x):
        return None
    return groups


def _cv_splits(x, y, names, n_splits):
    """Repeated stratified splits that keep each reconstructed storm in one fold.

    Successive 6-hourly rows of a storm are nearly duplicates, so plain row-wise folds
    let flexible members see the held-out storm and overstate their skill. Rows are
    chained into storm tracks when possible; otherwise basin and day-of-year bins keep
    most of a storm on one side of each split.
    """
    groups = _storm_groups(x, names)
    if groups is None:
        doy = _col(x, names, "day_of_year")
        basin = _col(x, names, "basin_is_al")
        ok = np.isfinite(doy).all() and np.isfinite(basin).all()
        groups = (basin * 1000 + np.floor(doy / GROUP_DAYS)) if ok else None
    if groups is not None and len(np.unique(groups)) >= 4 * n_splits:
        for r in range(N_REPEATS):
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
            yield from cv.split(x, y, groups)
    else:
        for r in range(N_REPEATS):
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=r)
            yield from cv.split(x, y)


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    z = _clean(_features(fit_x, names))
    n_raw = np.asarray(fit_x).shape[1]
    zs = _spline_inputs(z, n_raw, names)
    y = np.asarray(fit_y, dtype=int)
    n_splits = 5 if min(np.bincount(y, minlength=2)) >= 5 else 2

    # Out-of-fold predictions are averaged over repeated splits so the boosting length
    # and blend weights are chosen from less noisy held-out estimates.
    oof_h = {
        (sh, mo, k): np.zeros(len(y))
        for sh in SHAPE_GRID for mo in MONO_GRID for k in ITER_GRID
    }
    oof_o = np.zeros((len(y), 4))
    oof_l = {c: np.zeros(len(y)) for c in LOGIT_C_GRID}
    oof_s = {c: np.zeros(len(y)) for c in SPLINE_C_GRID}
    for tr, te in _cv_splits(z, y, names, n_splits):
        for sh in SHAPE_GRID:
            for mo in MONO_GRID:
                cst = _monotone(n_raw, mo)
                m = _hgb(max(ITER_GRID), shape=sh, cst=cst).fit(z[tr], y[tr])
                stages = list(m.staged_predict_proba(z[te]))
                for k in ITER_GRID:
                    oof_h[sh, mo, k][te] += stages[k - 1][:, 1] / N_REPEATS
        for c in LOGIT_C_GRID:
            m = _logit(c).fit(z[tr], y[tr])
            oof_l[c][te] += m.predict_proba(z[te])[:, 1] / N_REPEATS
        for c in SPLINE_C_GRID:
            m = _spline_logit(c).fit(zs[tr], y[tr])
            oof_s[c][te] += m.predict_proba(zs[te])[:, 1] / N_REPEATS
        imp = _impute().fit(z[tr])
        et = _extra().fit(imp.transform(z[tr]), y[tr])
        oof_o[te, 2] += et.predict_proba(imp.transform(z[te]))[:, 1] / N_REPEATS
        rf = _forest().fit(imp.transform(z[tr]), y[tr])
        oof_o[te, 3] += rf.predict_proba(imp.transform(z[te]))[:, 1] / N_REPEATS

    # Each linear member's strength is the one with the lowest out-of-fold Brier score.
    c_logit = min(LOGIT_C_GRID, key=lambda c: np.mean((oof_l[c] - y) ** 2))
    c_spline = min(SPLINE_C_GRID, key=lambda c: np.mean((oof_s[c] - y) ** 2))
    oof_o[:, 0] = oof_l[c_logit]
    oof_o[:, 1] = oof_s[c_spline]

    best = (np.inf, (SHAPE_GRID[1], False, ITER_GRID[0]), None)
    for key in oof_h:
        p = np.column_stack([oof_h[key], oof_o])
        w = _blend_weights(p, y)
        s = np.mean((p @ w - y) ** 2)
        if s < best[0]:
            best = (s, key, w)
    s_lin, (shape, mono, n_iter), w = best

    # Keep the logit-space stack only if it beats the linear blend out of fold.
    p = np.column_stack([oof_h[shape, mono, n_iter], oof_o])
    c = _logit_stack(p, y, w)
    stack = None
    if c is not None:
        q = _combine(p, {"stack": c})
        if np.mean((q - y) ** 2) < s_lin:
            stack = [float(v) for v in c]

    imp = _impute().fit(z)
    return {
        "hgb": [
            _hgb(n_iter, seed, shape, _monotone(n_raw, mono)).fit(z, y)
            for seed in range(N_SEEDS)
        ],
        "logit": _logit(c_logit).fit(z, y),
        "spline": _spline_logit(c_spline).fit(zs, y),
        "imp": imp,
        "extra": _extra().fit(imp.transform(z), y),
        "forest": _forest().fit(imp.transform(z), y),
        "w": [float(v) for v in w],
        "stack": stack,
        "n_raw": n_raw,
    }


def predict(model, x, feature_names):
    names = list(feature_names)
    z = _clean(_features(x, names))
    zs = _spline_inputs(z, model["n_raw"], names)
    p = np.column_stack([
        np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0),
        model["logit"].predict_proba(z)[:, 1],
        model["spline"].predict_proba(zs)[:, 1],
        model["extra"].predict_proba(model["imp"].transform(z))[:, 1],
        model["forest"].predict_proba(model["imp"].transform(z))[:, 1],
    ])
    return np.clip(_combine(p, model), 0.0, 1.0)
