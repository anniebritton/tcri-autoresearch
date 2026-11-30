"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features (recent intensity trend, intensification potential,
shear, ocean heat, inner-core convection) are added to the raw predictors. A
LightGBM ensemble (settings chosen from two candidates by out-of-fold Brier) and a CatBoost ensemble, each with round count cross-validated on
folds grouped by reconstructed storm tracks (repeated with shifted window
boundaries, so fixes of one storm do not leak), are blended with an L2-regularised logistic regression using weights chosen to
minimise out-of-fold Brier score. Leading principal components of the IR and TPW
predictor blocks, learned at fit time, are appended as features. The cross-validation fold models are kept and
averaged with the full-data refits for extra bagging. A shallow XGBoost ensemble
is a fourth blend member.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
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
    mpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhmd = _col(x, names, "RHMD_h+000")
    rhlo = _col(x, names, "RHLO_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    dsst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    ir_eye = _col(x, names, "IRM1_p13") / 10.0
    ir_ring = _col(x, names, "IRM1_p15") / 10.0
    ir_cold60 = _col(x, names, "IRM1_p11")
    ir_cold60_3 = _col(x, names, "IRM3_p11")
    d200 = _col(x, names, "D200_h+000")
    pw_dry = _col(x, names, "PW19_h+000")
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    lat = _col(x, names, "init_lat")
    px30 = _col(x, names, "IRM1_p08")
    ir_sd_out = _col(x, names, "IRM1_p05") / 10.0
    shrs = _col(x, names, "SHRS_h+000") / 10.0
    sddc = _col(x, names, "SDDC_h+000")
    twac = _col(x, names, "TWAC_h+000") / 10.0

    with np.errstate(invalid="ignore", divide="ignore"):
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            mpi - v0,
            (mpi - v0) / np.maximum(mpi, 1.0),
            v0 ** 2,
            shdc * (mpi - v0),
            np.log1p(np.maximum(shdc, 0.0)),
            np.log1p(np.maximum(shrd, 0.0)),
            np.log1p(np.maximum(ohc, 0.0)),
            np.where(np.isnan(sst), dsst, sst),
            rhmd + rhlo,
            ir_sd,
            ir_cold - ir_cold3,
            ir_mean - ir_mean3,
            np.minimum(land, 1000.0),
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
            ir_eye - ir_ring,
            ir_cold60 - ir_cold60_3,
            (mpi - v0) / (1.0 + shdc),
            ohc * (mpi - v0) / 100.0,
            d200 / (1.0 + shdc),
            pw_dry,
            shgc - shdc,
            np.abs(lat),
            _rii_count(v0 - v12, shrd, d200, mpi - v0, rhlo, ohc, ir_sd, px30),
            np.log1p(np.maximum(shrs, 0.0)),
            np.sin(np.deg2rad(sddc)),
            np.cos(np.deg2rad(sddc)),
            ir_sd_out,
            twac - v0 / 1.944,
            (v0 - v6) - (v6 - v12),
        ])
    out = np.hstack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _rii_count(dv12, shrd, d200, pot, rhlo, ohc, ir_sd, px30):
    """Number of SHIPS-RII-style favourable-condition thresholds met (NaN counts as unmet)."""
    with np.errstate(invalid="ignore"):
        conds = [
            dv12 >= 10.0,
            shrd <= 10.0,
            d200 >= 30.0,
            pot >= 60.0,
            rhlo >= 70.0,
            ohc >= 60.0,
            ir_sd <= 12.0,
            px30 >= 70.0,
        ]
    return np.sum(conds, axis=0).astype(np.float64)


def _storm_groups(x, feature_names, offset=0.0):
    """Storm groups: fixes chained into tracks, with leftovers in basin x 10-day windows.

    A fix is linked to a later fix of the same basin within a day when the later
    fix's 6h and 12h earlier intensities match this fix's current and 6h earlier ones and the
    position is close, so consecutive fixes of one storm share a fold.
    """
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=2.0)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=-10.0)
    window = (basin * 100 + np.floor((doy + offset) / 10.0)).astype(np.int64)
    comp = _track_components(x, names)
    sizes = np.bincount(comp)
    linked = sizes[comp] > 1
    if linked.mean() < 0.5:
        return window
    # Unlinked fixes keep their window group, offset away from track labels.
    return np.where(linked, comp, window + len(x) + 1000).astype(np.int64)


def _track_components(x, names):
    n = len(x)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    basin = _col(x, names, "basin_is_al")
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    ok = np.isfinite(basin) & np.isfinite(doy) & np.isfinite(lat) & np.isfinite(lon) & np.isfinite(v0)
    links6, links12 = [], []
    for b in np.unique(basin[ok]):
        idx = np.where(ok & (basin == b))[0]
        idx = idx[np.argsort(doy[idx], kind="stable")]
        d = doy[idx]
        lo = np.searchsorted(d, d - 1.01, side="left")
        hi = np.searchsorted(d, d + 1.01, side="right")
        for a in range(len(idx)):
            i = idx[a]
            cand = idx[lo[a]:hi[a]]
            cand = cand[cand != i]
            if len(cand) == 0:
                continue
            dlat = np.abs(lat[cand] - lat[i])
            dlon = np.abs((lon[cand] - lon[i] + 180.0) % 360.0 - 180.0)
            near = (dlat <= 2.0) & (dlon <= 2.5)
            # A 6h-later fix must also carry this fix's 6h-earlier intensity as its 12h value.
            with np.errstate(invalid="ignore"):
                hist = ~(np.abs(v12[cand] - v6[i]) >= 0.5)
            m6 = near & hist & (np.abs(v6[cand] - v0[i]) < 0.5)
            links6.extend((i, j) for j in cand[m6])
            m12 = (dlat <= 3.5) & (dlon <= 4.5) & (np.abs(v12[cand] - v0[i]) < 0.5)
            links12.extend((i, j) for j in cand[m12])
    has_next = np.zeros(n, dtype=bool)
    has_prev = np.zeros(n, dtype=bool)
    for i, j in links6:
        has_next[i] = True
        has_prev[j] = True
    # Bridge a single missing fix only between a track end and a track start.
    bridges = [(i, j) for i, j in links12 if not has_next[i] and not has_prev[j]]
    for i, j in links6 + bridges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


_PC_BLOCKS = ("IRM1_", "IRM3_", "PW")


class _BlockPCA:
    """Leading principal components of each correlated predictor block (IR profiles, TPW).

    SHIPS-RII summarises the IR imagery by its leading principal components; the same is
    done here for the two IR blocks and the TPW block, with medians, scaling and loadings
    learned once at fit time so each row is transformed independently.
    """

    def __init__(self, x, feature_names, n_comp=3):
        names = list(feature_names)
        self.blocks = []
        for prefix in _PC_BLOCKS:
            idx = [i for i, n in enumerate(names) if n.startswith(prefix)]
            if len(idx) < 4:
                continue
            z = np.asarray(x, dtype=np.float64)[:, idx]
            z = np.where(np.isfinite(z), z, np.nan)
            med = np.nanmedian(z, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            z = np.where(np.isnan(z), med, z)
            mu = z.mean(axis=0)
            sd = z.std(axis=0)
            sd = np.where(sd > 1e-9, sd, 1.0)
            z = (z - mu) / sd
            k = min(n_comp, len(idx))
            comps = np.linalg.svd(z, full_matrices=False)[2][:k]
            self.blocks.append((np.array(idx), med, mu, sd, comps))

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        out = []
        for idx, med, mu, sd, comps in self.blocks:
            z = x[:, idx]
            z = np.where(np.isfinite(z), z, med)
            out.append(((z - mu) / sd) @ comps.T)
        if not out:
            return np.zeros((len(x), 0))
        return np.hstack(out)


def _design(x, feature_names, pca):
    X = _features(x, feature_names)
    if pca is None:
        return X
    return np.hstack([X, pca.transform(x)])


class Model:
    def __init__(self, boosters, linear, base_rate, weight, cats=(), weights=None,
                 fold_boosters=(), fold_cats=(), xgbs=()):
        self.boosters = boosters
        self.fold_boosters = list(fold_boosters)
        self.fold_cats = list(fold_cats)
        self.linear = linear
        self.base_rate = base_rate
        self.weight = weight
        self.cats = list(cats)
        self.weights = weights
        self.pca = None
        self.xgbs = list(xgbs)


_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=15,
    max_depth=5,
    min_child_samples=40,
    feature_fraction=0.5,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    min_gain_to_split=0.0,
    verbose=-1,
    num_threads=2,
)

# Candidate LightGBM settings, picked by storm-grouped out-of-fold Brier score: the
# baseline and a shallower, more strongly regularised variant that generalises
# better across storms when fold leakage no longer rewards memorising tracks.
_LGB_CONFIGS = (
    {},
    dict(num_leaves=7, max_depth=3, min_child_samples=80, feature_fraction=0.35,
         lambda_l2=30.0, min_sum_hessian_in_leaf=1.0),
)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
    base_rate = float(np.mean(y))
    if y.min() == y.max() or len(y) < 50:
        return Model([], None, base_rate, 0.0)
    pca = _BlockPCA(fit_x, feature_names)
    X = _design(fit_x, feature_names, pca)
    y_int = y.astype(int)

    n_splits = int(min(5, max(2, min(np.bincount(y_int)))))
    best_iters = [[] for _ in _LGB_CONFIGS]
    oof_gbms = np.zeros((len(_LGB_CONFIGS), len(y)))
    oof_lin = np.zeros(len(y))
    oof_cat = np.zeros(len(y))
    oof_xgb = np.zeros(len(y))
    xgb_iters = []
    fold_xgbs = []
    cat_iters = []
    fold_boosters = [[] for _ in _LGB_CONFIGS]
    fold_cats = []
    # Repeat the grouped CV with shifted window boundaries, so a storm split by one
    # boundary is intact in another repeat, and average the out-of-fold predictions.
    offsets = (0.0, 3.0, 7.0)
    for r, offset in enumerate(offsets):
        groups = _storm_groups(fit_x, feature_names, offset)
        if len(np.unique(groups)) < 2 * n_splits:
            groups = np.arange(len(y))
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
        for k, (tr, va) in enumerate(skf.split(X, y_int, groups)):
            seed = 10 * r + k
            for c, config in enumerate(_LGB_CONFIGS):
                params = dict(_PARAMS, seed=seed, **config)
                booster = lgb.train(
                    params,
                    lgb.Dataset(X[tr], y[tr]),
                    num_boost_round=3000,
                    valid_sets=[lgb.Dataset(X[va], y[va])],
                    callbacks=[lgb.early_stopping(150, verbose=False)],
                )
                it = max(booster.best_iteration, 50)
                best_iters[c].append(it)
                fold_boosters[c].append((booster, it))
                oof_gbms[c, va] += booster.predict(X[va], num_iteration=it) / len(offsets)
            lin = _linear()
            lin.fit(X[tr], y_int[tr])
            oof_lin[va] += lin.predict_proba(X[va])[:, 1] / len(offsets)
            cat = _catboost(3000, seed)
            cat.fit(X[tr], y_int[tr], eval_set=(X[va], y_int[va]),
                    early_stopping_rounds=200, verbose=False)
            cat_iters.append(max(cat.get_best_iteration() or 0, 50))
            fold_cats.append(cat)
            oof_cat[va] += cat.predict_proba(X[va])[:, 1] / len(offsets)
            dtr = xgb.DMatrix(X[tr], label=y[tr])
            dva = xgb.DMatrix(X[va], label=y[va])
            xb = xgb.train(dict(_XGB_PARAMS, seed=seed), dtr, num_boost_round=3000,
                           evals=[(dva, "va")], early_stopping_rounds=150, verbose_eval=False)
            it = max(xb.best_iteration + 1, 50)
            xgb_iters.append(it)
            fold_xgbs.append(xb[:it])
            oof_xgb[va] += xb.predict(dva, iteration_range=(0, it)) / len(offsets)

    config_scores = np.mean((oof_gbms - y) ** 2, axis=1)
    c_best = int(np.argmin(config_scores))
    lgb_params = dict(_PARAMS, **_LGB_CONFIGS[c_best])
    oof_gbm = oof_gbms[c_best]
    rounds = int(np.mean(best_iters[c_best]) * 1.1)
    cat_rounds = int(np.mean(cat_iters) * 1.1)
    xgb_rounds = int(np.mean(xgb_iters) * 1.1)
    oof = np.column_stack([oof_gbm, oof_cat, oof_lin, oof_xgb])
    best = (np.inf, None)
    grid = np.linspace(0.0, 1.0, 21)
    for a in grid:
        for b in grid:
            for d in grid:
                if a + b + d > 1.0 + 1e-9:
                    continue
                w = np.array([a, b, max(1.0 - a - b - d, 0.0), d])
                score = np.mean((oof @ w - y) ** 2)
                if score < best[0] - 1e-12:
                    best = (score, w)
    weights = best[1]

    boosters = []
    for seed in range(5):
        params = dict(lgb_params, seed=100 + seed)
        boosters.append(lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds))
    cats = []
    if weights[1] > 0:
        for seed in range(3):
            cat = _catboost(cat_rounds, 200 + seed)
            cat.fit(X, y_int, verbose=False)
            cats.append(cat)
    xgbs = []
    if weights[3] > 0:
        dall = xgb.DMatrix(X, label=y)
        for seed in range(5):
            xgbs.append(xgb.train(dict(_XGB_PARAMS, seed=300 + seed), dall,
                                  num_boost_round=xgb_rounds))
    linear = _linear()
    linear.fit(X, y_int)
    # Keep the cross-validation fold models too: each saw a different subset of storms,
    # so averaging them with the full-data refits adds bagging-style variance reduction.
    model = Model(boosters, linear, base_rate, float(weights[0]), cats, weights,
                  [_trim(b, it) for b, it in fold_boosters[c_best]],
                  fold_cats if weights[1] > 0 else [],
                  (xgbs, fold_xgbs) if weights[3] > 0 else ())
    model.pca = pca
    return model


# Shallow, heavily regularised XGBoost member: a third, differently built tree
# ensemble (level-wise depth-3 trees, column sampling per level) for blend diversity.
_XGB_PARAMS = dict(
    objective="binary:logistic",
    eval_metric="logloss",
    eta=0.02,
    max_depth=3,
    min_child_weight=5.0,
    subsample=0.8,
    colsample_bytree=0.6,
    colsample_bylevel=0.7,
    reg_lambda=20.0,
    tree_method="hist",
    nthread=2,
)


def _trim(booster, it):
    """Fold booster cut to its early-stopping round so predict needs no round count."""
    return lgb.Booster(model_str=booster.model_to_string(num_iteration=it))


def _catboost(iterations, seed):
    return CatBoostClassifier(
        iterations=iterations,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=5.0,
        rsm=0.5,
        random_seed=seed,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )


def _linear():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def predict(model, x, feature_names):
    n = len(x)
    if not model.boosters:
        return np.full(n, model.base_rate)
    X = _design(x, feature_names, model.pca)
    p_gbm = np.mean([b.predict(X) for b in model.boosters], axis=0)
    fold_boosters = model.fold_boosters
    if fold_boosters:
        p_gbm = 0.5 * p_gbm + 0.5 * np.mean([b.predict(X) for b in fold_boosters], axis=0)
    p_lin = model.linear.predict_proba(X)[:, 1]
    if model.weights is None:
        p = model.weight * p_gbm + (1 - model.weight) * p_lin
    else:
        w = model.weights
        p = w[0] * p_gbm + w[2] * p_lin
        if model.cats:
            p_cat = np.mean([c.predict_proba(X)[:, 1] for c in model.cats], axis=0)
            fold_cats = model.fold_cats
            if fold_cats:
                p_cat = 0.5 * p_cat + 0.5 * np.mean(
                    [c.predict_proba(X)[:, 1] for c in fold_cats], axis=0)
            p = p + w[1] * p_cat
        xgbs = model.xgbs
        if len(w) > 3 and xgbs:
            full, folds = xgbs
            D = xgb.DMatrix(X)
            p_x = np.mean([b.predict(D) for b in full], axis=0)
            if folds:
                p_x = 0.5 * p_x + 0.5 * np.mean([b.predict(D) for b in folds], axis=0)
            p = p + w[3] * p_x
    return np.clip(np.nan_to_num(p, nan=model.base_rate), 0.0, 1.0)
