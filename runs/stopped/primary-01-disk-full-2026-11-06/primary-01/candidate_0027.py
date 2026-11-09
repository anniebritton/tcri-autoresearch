"""Rapid-intensification probability: blend of a regularised logistic regression and a
gradient-boosted tree model, both on raw SHIPS-style predictors plus physically
motivated derived features (recent intensity trend, MPI headroom, shear, moisture).
The logistic regularisation strength is chosen by cross-validated Brier score, the tree
model is bagged over seeds, an extremely randomised forest adds a third, less
correlated view, and the three are combined by a logit-space stacker fitted on
out-of-fold predictions from the fitting data only.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, key):
    if key in names:
        return x[:, names.index(key)].astype(np.float64)
    return np.full(x.shape[0], np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    d200 = _col(x, names, "D200_h+000")
    irsd = _col(x, names, "IRM1_p03")
    irsd = np.where(np.isnan(irsd), _col(x, names, "IRM3_p03"), irsd)
    cold = _col(x, names, "IRM1_p10")
    cold = np.where(np.isnan(cold), _col(x, names, "IRM3_p10"), cold)
    irmean = _col(x, names, "IRM1_p02")
    irmean = np.where(np.isnan(irmean), _col(x, names, "IRM3_p02"), irmean)
    pw = _col(x, names, "PW21_h+000")
    epos = _col(x, names, "EPOS_h+000")
    dist = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    px30 = _col(x, names, "IRM1_p08")
    px30 = np.where(np.isnan(px30), _col(x, names, "IRM3_p08"), px30)
    pw01 = _col(x, names, "PW01_h+000")
    basin = _col(x, names, "basin_is_al")
    sst = _col(x, names, "NSST_h+000")
    sst = np.where(np.isnan(sst), _col(x, names, "DSST_h+000"), sst)
    # Inner-core IR structure: eye (r=0-30 km mean) minus coldest ring (r=20-120 km min),
    # and the convective trend between the 3 h and 1.5 h images.
    eye = _col(x, names, "IRM1_p13")
    eye = np.where(np.isnan(eye), _col(x, names, "IRM3_p13"), eye)
    ring = _col(x, names, "IRM1_p15")
    ring = np.where(np.isnan(ring), _col(x, names, "IRM3_p15"), ring)
    cold_trend = _col(x, names, "IRM1_p10") - _col(x, names, "IRM3_p10")
    mean_trend = _col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02")

    with np.errstate(invalid="ignore", divide="ignore"):
        dv12 = v0 - v12
        dv6 = v0 - v6
        dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
        pot = vmpi - v0
        extra = np.column_stack([
            dv12,
            dv6,
            pot,
            np.clip(pot, 0, None) ** 2 / 100.0,
            np.log1p(np.clip(v0, 0, None)),
            (v0 - 65.0) ** 2 / 100.0,
            shrd * np.clip(pot, 0, None) / 100.0,
            shdc,
            np.log1p(np.clip(shrd, 0, None)),
            (rhlo + rhmd) / 2.0,
            np.log1p(np.clip(ohc, 0, None)),
            d200 * np.clip(pot, 0, None) / 100.0,
            irsd,
            cold,
            np.log1p(np.clip(dist, 0, None)),
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
            np.isnan(v12).astype(float),
            np.isnan(irsd).astype(float),
            irmean / 10.0,
            pw / 10.0,
            epos / 10.0,
            dv12 * (shrd < 15.0),
            px30,
            pw01 / 10.0,
            sst / 10.0,
            dv12 * basin,
            shrd * basin,
            # SHIPS-RII style favourability count: how many classic thresholds are met.
            ((dv12 >= 10).astype(float) + (shrd <= 10).astype(float)
             + (pot >= 70).astype(float) + (rhlo >= 70).astype(float)
             + (ohc >= 50).astype(float) + (px30 >= 70).astype(float)
             + (d200 >= 50).astype(float)),
            (eye - ring) / 10.0,
            cold_trend,
            mean_trend / 10.0,
            cold * np.clip(pot, 0, None) / 100.0,
        ])
    return np.column_stack([x, extra])


def _storm_groups(x, feature_names):
    """Approximate storm identities by chaining each case to the case 6 h earlier:
    same basin, within 3 degrees, at most a day apart, and whose initial intensity
    equals this case's best-track intensity 6 h before. Cases with no link are their
    own group."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    doy = _col(x, names, "day_of_year")
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    basin = _col(x, names, "basin_is_al")
    ok = np.flatnonzero(np.isfinite(lat) & np.isfinite(lon) & np.isfinite(doy))
    rows, cols = [], []
    if len(ok) > 1:
        pts = np.column_stack([lat[ok], lon[ok] * np.cos(np.deg2rad(lat[ok]))])
        pairs = cKDTree(pts).query_pairs(3.0, output_type="ndarray")
        if len(pairs):
            a, b = ok[pairs[:, 0]], ok[pairs[:, 1]]
            dd = doy[b] - doy[a]
            same_basin = (basin[a] == basin[b]) | np.isnan(basin[a]) | np.isnan(basin[b])
            near = np.abs(dd) <= 1.01
            a_first = (dd >= 0) & (np.abs(v6[b] - v0[a]) < 0.5)
            b_first = (dd <= 0) & (np.abs(v6[a] - v0[b]) < 0.5)
            keep = same_basin & near & (a_first | b_first)
            rows, cols = a[keep], b[keep]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _folds(f_raw, feature_names, y, n_splits):
    """Storm-grouped stratified folds, so out-of-fold predictions (used to pick the
    logistic penalty and fit the stacker) are not inflated by near-duplicate cases
    from the same storm; falls back to plain stratified folds if grouping fails."""
    groups = _storm_groups(f_raw, feature_names)
    sizes = np.bincount(groups)
    if len(sizes) >= 5 * n_splits and sizes.max() <= len(y) / (2 * n_splits):
        sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        return list(sgk.split(f_raw, y, groups))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    return list(skf.split(f_raw, y))


def _linear(c):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _trees(n, seed=0):
    leaf = int(max(20, min(80, n // 60)))
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=leaf,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _forest(n):
    leaf = int(max(10, min(40, n // 150)))
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=leaf,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


_SEEDS = (0, 1, 2, 3, 4)


def _bag_fit(f, y):
    return [_trees(len(y), s).fit(f, y) for s in _SEEDS]


def _bag_predict(models, f):
    return np.mean([m.predict_proba(f)[:, 1] for m in models], axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(p_lin, p_tree, p_et):
    return np.column_stack([_logit(p_lin), _logit(p_tree), _logit(p_et)])


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int).ravel()
    n = len(y)
    if len(np.unique(y)) < 2:
        return {"const": float(np.mean(y)) if n else 0.0}

    cs = [0.003, 0.01, 0.03, 0.1]
    n_splits = int(min(5, max(2, np.bincount(y).min())))
    folds = _folds(fit_x, feature_names, y, n_splits)
    oof_lin = np.zeros((len(cs), n))
    oof_tree = np.zeros(n)
    oof_et = np.zeros(n)
    for tr, te in folds:
        for i, c in enumerate(cs):
            oof_lin[i, te] = _linear(c).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        oof_tree[te] = _bag_predict(_bag_fit(f[tr], y[tr]), f[te])
        oof_et[te] = _forest(len(tr)).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]

    briers = [float(np.mean((oof_lin[i] - y) ** 2)) for i in range(len(cs))]
    i_best = int(np.argmin(briers))
    c = cs[i_best]

    # Stack the three models in logit space with a lightly regularised logistic
    # regression on out-of-fold predictions; this both weights and recalibrates.
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(_stack_x(oof_lin[i_best], oof_tree, oof_et), y)

    return {
        "lin": _linear(c).fit(f, y),
        "tree": _bag_fit(f, y),
        "et": _forest(n).fit(f, y),
        "stack": stacker,
    }


def predict(model, x, feature_names):
    if "const" in model:
        return np.full(len(x), model["const"])
    f = _features(x, feature_names)
    p_lin = model["lin"].predict_proba(f)[:, 1]
    p_tree = _bag_predict(model["tree"], f)
    p_et = model["et"].predict_proba(f)[:, 1]
    p = model["stack"].predict_proba(_stack_x(p_lin, p_tree, p_et))[:, 1]
    return np.clip(p, 0.0, 1.0)
