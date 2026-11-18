"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features (intensification potential, recent intensity trend,
shear, moisture, ocean heat) are added to the raw SHIPS-style predictors. A bagged
histogram gradient-boosting classifier (monotone in shear, moisture, ocean heat
and intensification potential; boosting rounds chosen by storm-grouped CV and then
refitted on storm-subsampled bags of the data; CV groups are cyclone tracks rebuilt from best-track
intensity continuity) and an L2 logistic regression are fitted on
the same features (linear or additive-spline terms and L2 strength chosen by the
same grouped CV), together with an extremely randomized trees forest for
decorrelated errors, and their probabilities are averaged with weights fitted to the
same grouped out-of-fold predictions and shrunk halfway toward a 0.6/0.25/0.15 prior.
The blended probability is finally recalibrated in logit space (intercept and slope
fitted to the grouped out-of-fold blend, shrunk halfway toward the identity map).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler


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
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    irsd = _col(x, names, "IRM1_p03") / 10.0
    ir50 = _col(x, names, "IRM1_p10")
    lat = _col(x, names, "init_lat")
    dland = _col(x, names, "distance_to_land_km")
    ir_mean1 = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    ir_cold1 = _col(x, names, "IRM1_p11")
    ir_cold3 = _col(x, names, "IRM3_p11")
    ir_inner = _col(x, names, "IRM1_p16") / 10.0
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw01 = _col(x, names, "PW01_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = vmpi - v0
        extra = np.column_stack([
            pot,
            pot / np.maximum(vmpi, 1.0),
            v0 - v6,
            v0 - v12,
            shdc * np.log1p(np.maximum(v0, 0.0)),
            shrd * shdc,
            pot * (rhmd / 100.0),
            pot / (1.0 + shdc / 10.0),
            np.log1p(np.maximum(ohc, 0.0)),
            sst - 26.0,
            ir50 * rhlo / 100.0,
            irsd,
            np.abs(lat),
            np.log1p(np.maximum(dland, 0.0)),
            ir_mean1 - ir_mean3,
            ir_cold1 - ir_cold3,
            ir_inner - ir_mean1,
            (v0 - v6) - (v6 - v12),
            np.exp(-(((v0 - 65.0) / 30.0) ** 2)),
            d200 * rhmd / 100.0,
            pw01 * (1.0 - shdc / 40.0),
            epos * rhmd / 100.0,
            pot * np.log1p(np.maximum(ohc, 0.0)) / (1.0 + shdc / 10.0),
        ])
    return np.column_stack([x, extra])


# Physically signed predictors for the boosted trees: +1 means RI probability may only
# rise with the value, -1 only fall. Indices past the raw columns refer to `extra`.
_RAW_SIGNS = {
    "SHDC_h+000": -1,
    "SHRD_h+000": -1,
    "RHMD_h+000": 1,
    "RHLO_h+000": 1,
    "NOHC_h+000": 1,
    "NSST_h+000": 1,
}
_EXTRA_SIGNS = {0: 1, 2: 1, 6: 1, 7: 1, 8: 1, 9: 1, 13: 1, 22: 1}


def _monotonic(feature_names, n_total):
    names = list(feature_names)
    cst = np.zeros(n_total, dtype=int)
    for name, sign in _RAW_SIGNS.items():
        if name in names:
            cst[names.index(name)] = sign
    for k, sign in _EXTRA_SIGNS.items():
        cst[len(names) + k] = sign
    return cst


class _Model:
    def __init__(self, gbms, logit, forest, weights, calib=(0.0, 1.0)):
        self.gbms = gbms
        self.logit = logit
        self.forest = forest
        self.weights = weights
        self.calib = calib


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _fit_calibration(p, y, shrink=0.5):
    """Logistic recalibration a + b * logit(p) of out-of-fold blended probabilities:
    the slope is kept in a sane range and shrunk toward 1, then the intercept is
    refitted for that slope (Newton steps on log loss) so the mean stays calibrated."""
    if len(np.unique(y)) < 2:
        return (0.0, 1.0)
    t = _logit(p)
    lr = LogisticRegression(C=100.0, max_iter=1000).fit(t[:, None], y)
    b = float(lr.coef_[0, 0])
    if not np.isfinite(b):
        return (0.0, 1.0)
    b = shrink * float(np.clip(b, 0.7, 1.5)) + (1.0 - shrink)
    a = 0.0
    for _ in range(50):
        q = 1.0 / (1.0 + np.exp(-(a + b * t)))
        step = np.sum(y - q) / max(np.sum(q * (1.0 - q)), 1e-9)
        a += step
        if abs(step) < 1e-8:
            break
    return (float(np.clip(a, -1.0, 1.0)) if np.isfinite(a) else 0.0, b)


def _make_gbm(cst, n_iter, seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        monotonic_cst=cst,
        random_state=seed,
    )


def _link_tracks(basin, doy, lat, lon, v0, v6, v12, max_deg):
    """Chain each case to at most one predecessor one 6-h step earlier: same basin, on
    the same or previous day, within max_deg degrees, and with current and 6-h-old
    intensities equal to this case's 6-h- and 12-h-old ones (a missing 12-h-old value
    matches anything). Links are accepted nearest first and each case keeps at most
    two neighbours with no cycles (the order of cases within one day is unknown), so
    a stray match joins two track pieces at most. The resulting chains approximate individual cyclone tracks."""
    n = len(doy)
    order = np.lexsort((doy, basin))
    sb, sd = basin[order], doy[order]
    pairs = []
    for a in range(n):
        hi = np.searchsorted(sd[a:], sd[a] + 1.0, side="right") + a
        idx = np.arange(a + 1, hi)
        idx = order[idx[sb[idx] == sb[a]]]
        if len(idx) == 0:
            continue
        i = order[a]
        dlon = (lon[idx] - lon[i]) * np.cos(np.radians(lat[i]))
        dist = np.hypot(lat[idx] - lat[i], dlon)
        near = dist <= max_deg
        later = (doy[idx] > doy[i]) | (doy[idx] == doy[i])
        succ = later & (v6[idx] == v0[i]) & ((v12[idx] == v6[i]) | (v12[idx] < 0))
        pred = (doy[idx] == doy[i]) & (v6[i] == v0[idx]) & ((v12[i] == v6[idx]) | (v12[i] < 0))
        for j in np.flatnonzero(near & succ):
            pairs.append((dist[j], i, idx[j]))
        for j in np.flatnonzero(near & pred & ~succ):
            pairs.append((dist[j], idx[j], i))
    parent = np.arange(n)

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    degree = np.zeros(n, dtype=int)
    for _, p, q in sorted(pairs, key=lambda t: t[0]):
        if degree[p] >= 2 or degree[q] >= 2:
            continue
        rp, rq = find(p), find(q)
        if rp == rq:
            continue
        degree[p] += 1
        degree[q] += 1
        parent[rq] = rp
    return np.array([find(k) for k in range(n)])


def _storm_groups(x, feature_names):
    """Approximate storm identity, so successive 6-hourly cases of one cyclone
    (near-duplicates) stay on the same side of a CV split. Cases are chained into
    tracks by time, position and best-track intensity continuity; a week-of-year block is the
    fallback when position is unavailable or the chaining merges too much."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=2.0)
    weekly = (basin * 1000 + np.floor(doy / 7.0)).astype(int)
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    v0 = np.nan_to_num(_col(x, names, "init_intensity_kt"), nan=-1.0)
    v6 = np.nan_to_num(_col(x, names, "intensity_6h_before_kt"), nan=-2.0)
    v12 = np.nan_to_num(_col(x, names, "intensity_12h_before_kt"), nan=-3.0)
    if not (np.all(np.isfinite(lat)) and np.all(np.isfinite(lon))):
        return weekly
    for max_deg in (2.0, 1.0):
        groups = _link_tracks(basin, doy, lat, lon, v0, v6, v12, max_deg)
        if np.max(np.bincount(groups)) <= max(60, 0.03 * len(groups)):
            return groups
    return weekly


# Logistic member variants compared by grouped out-of-fold Brier score: plain linear
# terms, or an additive spline expansion (cubic B-splines on quantile-ranked values)
# that lets each predictor act nonlinearly, each at several L2 strengths.
_LOGIT_CONFIGS = (
    ("linear", 0.05),
    ("linear", 0.01),
    ("linear", 0.2),
    ("spline", 0.003),
    ("spline", 0.01),
    ("spline", 0.03),
)


def _make_logit(n_features, config=("linear", 0.05)):
    kind, c = config
    if kind == "linear":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=c, max_iter=2000),
        )
    knots = np.repeat(np.linspace(0.0, 1.0, 5)[:, None], n_features, axis=1)
    return make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(n_quantiles=200, output_distribution="uniform"),
        SplineTransformer(degree=3, knots=knots, extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_forest():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


_PRIOR_WEIGHTS = np.array([0.6, 0.25, 0.15])


def _blend_weights(oof, y, shrink=0.5):
    """Simplex weights minimising out-of-fold Brier score, shrunk toward the prior."""
    def loss(w):
        return np.mean((oof @ w - y) ** 2)

    best_w, best_l = _PRIOR_WEIGHTS, loss(_PRIOR_WEIGHTS)
    grid = np.arange(0.0, 1.0001, 0.05)
    for a in grid:
        for b in grid:
            if a + b <= 1.0 + 1e-9:
                w = np.array([a, b, max(0.0, 1.0 - a - b)])
                cur = loss(w)
                if cur < best_l:
                    best_w, best_l = w, cur
    w = shrink * best_w + (1.0 - shrink) * _PRIOR_WEIGHTS
    return tuple(w / w.sum())


def _cv_select(z, y, groups, cst, max_iter=900):
    """Boosting rounds and blend weights from grouped out-of-fold Brier score."""
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return 300, tuple(_PRIOR_WEIGHTS), _LOGIT_CONFIGS[0], (0.0, 1.0)
    zf = np.where(np.isfinite(z), z, np.nan)
    staged = np.zeros((max_iter, len(y)), dtype=np.float32)
    oof_lr = np.zeros((len(_LOGIT_CONFIGS), len(y)))
    oof_et = np.zeros(len(y))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(z, y, groups)):
        if len(np.unique(y[tr])) < 2:
            return 300, tuple(_PRIOR_WEIGHTS), _LOGIT_CONFIGS[0], (0.0, 1.0), (0.0, 1.0)
        m = _make_gbm(cst, max_iter, 1000 + k).fit(z[tr], y[tr])
        for i, p in enumerate(m.staged_predict_proba(z[te])):
            staged[i, te] = p[:, 1]
        for j, config in enumerate(_LOGIT_CONFIGS):
            lr = _make_logit(z.shape[1], config).fit(zf[tr], y[tr])
            oof_lr[j, te] = lr.predict_proba(zf[te])[:, 1]
        oof_et[te] = _make_forest().fit(zf[tr], y[tr]).predict_proba(zf[te])[:, 1]
    curve = np.sum((staged - y[None, :]) ** 2, axis=1)
    best = int(np.argmin(curve))
    j = int(np.argmin(np.mean((oof_lr - y[None, :]) ** 2, axis=1)))
    oof = np.column_stack([staged[best].astype(np.float64), oof_lr[j], oof_et])
    weights = _blend_weights(oof, y)
    calib = _fit_calibration(oof @ np.asarray(weights), y)
    # Full data is ~25% larger than each training fold, so allow slightly more rounds.
    n_iter = int(np.clip(round((best + 1) * 1.1), 30, max_iter))
    return n_iter, weights, _LOGIT_CONFIGS[j], calib


def _fit_bagged_gbm(z, y, groups, cst, n_iter, seed, frac=0.85):
    """Boosted trees fitted on a random subset of whole storm tracks, so the bagged
    members differ in which cyclones they see, not only in their column subsamples."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    keep = rng.random(len(uniq)) < frac
    rows = np.isin(groups, uniq[keep])
    if len(np.unique(y[rows])) < 2:
        rows = np.ones(len(y), dtype=bool)
    return _make_gbm(cst, n_iter, seed).fit(z[rows], y[rows])


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    cst = _monotonic(feature_names, z.shape[1])
    groups = _storm_groups(fit_x, feature_names)
    n_iter, weights, logit_config, calib = _cv_select(z, y, groups, cst)
    gbms = [_fit_bagged_gbm(z, y, groups, cst, n_iter, seed) for seed in range(10)]
    zf = np.where(np.isfinite(z), z, np.nan)
    logit = _make_logit(z.shape[1], logit_config).fit(zf, y)
    forest = _make_forest().fit(zf, y)
    return _Model(gbms, logit, forest, weights, calib)


def predict(model, x, feature_names):
    z = _features(x, feature_names)
    p_gbm = np.mean([m.predict_proba(z)[:, 1] for m in model.gbms], axis=0)
    zf = np.where(np.isfinite(z), z, np.nan)
    p_lr = model.logit.predict_proba(zf)[:, 1]
    p_et = model.forest.predict_proba(zf)[:, 1]
    w_gbm, w_lr, w_et = model.weights
    p = np.clip(w_gbm * p_gbm + w_lr * p_lr + w_et * p_et, 0.0, 1.0)
    a, b = model.calib
    p = 1.0 / (1.0 + np.exp(-(a + b * _logit(p))))
    return np.clip(p, 0.0, 1.0)
