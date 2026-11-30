"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features (recent intensity trend, intensification potential,
shear, ocean heat, inner-core convection) are added to the raw predictors. A
LightGBM ensemble, a shallow monotone-constrained LightGBM ensemble and a CatBoost
ensemble, each with round count cross-validated on
folds grouped by basin and 10-day window (repeated with shifted window
boundaries, so fixes of one storm do not leak), are blended with an L2-regularised logistic regression using weights chosen to
minimise out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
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
    """Pseudo-storm groups (basin x 10-day window) so consecutive fixes of one storm share a fold."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=2.0)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=-10.0)
    return (basin * 100 + np.floor((doy + offset) / 10.0)).astype(np.int64)


class Model:
    def __init__(self, boosters, linear, base_rate, weight, cats=(), weights=None, monos=()):
        self.boosters = boosters
        self.linear = linear
        self.base_rate = base_rate
        self.weight = weight
        self.cats = list(cats)
        self.weights = weights
        self.monos = list(monos)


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

# Shallow, heavily regularised booster constrained to respond monotonically to
# predictors whose RI effect has a well-established sign.
_MONO_PARAMS = dict(
    _PARAMS,
    num_leaves=7,
    max_depth=3,
    min_child_samples=100,
    lambda_l2=20.0,
    monotone_constraints_method="advanced",
)

# (index within the engineered block, sign): 6h and 12h intensity trend, MPI minus
# intensity, log deep shear (two analyses), shear-damped potential, OHC-weighted
# potential, and the RII favourable-condition count.
_MONO_SIGNS = ((0, 1), (1, 1), (2, 1), (6, -1), (7, -1), (19, 1), (20, 1), (25, 1))
_N_EXTRA = 31


def _mono_params(n_cols, seed):
    cons = [0] * n_cols
    for i, sign in _MONO_SIGNS:
        cons[n_cols - _N_EXTRA + i] = sign
    return dict(_MONO_PARAMS, seed=seed, monotone_constraints=cons)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
    base_rate = float(np.mean(y))
    if y.min() == y.max() or len(y) < 50:
        return Model([], None, base_rate, 0.0)
    X = _features(fit_x, feature_names)
    y_int = y.astype(int)

    n_splits = int(min(5, max(2, min(np.bincount(y_int)))))
    best_iters = []
    oof_gbm = np.zeros(len(y))
    oof_lin = np.zeros(len(y))
    oof_cat = np.zeros(len(y))
    cat_iters = []
    oof_mono = np.zeros(len(y))
    mono_iters = []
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
            params = dict(_PARAMS, seed=seed)
            booster = lgb.train(
                params,
                lgb.Dataset(X[tr], y[tr]),
                num_boost_round=3000,
                valid_sets=[lgb.Dataset(X[va], y[va])],
                callbacks=[lgb.early_stopping(150, verbose=False)],
            )
            it = max(booster.best_iteration, 50)
            best_iters.append(it)
            oof_gbm[va] += booster.predict(X[va], num_iteration=it) / len(offsets)
            mono = lgb.train(
                _mono_params(X.shape[1], 50 + seed),
                lgb.Dataset(X[tr], y[tr]),
                num_boost_round=3000,
                valid_sets=[lgb.Dataset(X[va], y[va])],
                callbacks=[lgb.early_stopping(150, verbose=False)],
            )
            it = max(mono.best_iteration, 50)
            mono_iters.append(it)
            oof_mono[va] += mono.predict(X[va], num_iteration=it) / len(offsets)
            lin = _linear()
            lin.fit(X[tr], y_int[tr])
            oof_lin[va] += lin.predict_proba(X[va])[:, 1] / len(offsets)
            cat = _catboost(3000, seed)
            cat.fit(X[tr], y_int[tr], eval_set=(X[va], y_int[va]),
                    early_stopping_rounds=200, verbose=False)
            cat_iters.append(max(cat.get_best_iteration() or 0, 50))
            oof_cat[va] += cat.predict_proba(X[va])[:, 1] / len(offsets)

    rounds = int(np.mean(best_iters) * 1.1)
    cat_rounds = int(np.mean(cat_iters) * 1.1)
    mono_rounds = int(np.mean(mono_iters) * 1.1)
    oof = np.column_stack([oof_gbm, oof_cat, oof_lin, oof_mono])
    best = (np.inf, None)
    grid = np.linspace(0.0, 1.0, 21)
    for a in grid:
        for b in grid:
            for c in grid:
                if a + b + c > 1.0 + 1e-9:
                    continue
                w = np.array([a, b, 1.0 - a - b - c, c])
                score = np.mean((oof @ w - y) ** 2)
                if score < best[0] - 1e-12:
                    best = (score, w)
    weights = best[1]

    boosters = []
    for seed in range(5):
        params = dict(_PARAMS, seed=100 + seed)
        boosters.append(lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds))
    cats = []
    if weights[1] > 0:
        for seed in range(3):
            cat = _catboost(cat_rounds, 200 + seed)
            cat.fit(X, y_int, verbose=False)
            cats.append(cat)
    monos = []
    if weights[3] > 0:
        for seed in range(5):
            monos.append(lgb.train(_mono_params(X.shape[1], 300 + seed),
                                   lgb.Dataset(X, y), num_boost_round=mono_rounds))
    linear = _linear()
    linear.fit(X, y_int)
    return Model(boosters, linear, base_rate, float(weights[0]), cats, weights, monos)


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
    X = _features(x, feature_names)
    p_gbm = np.mean([b.predict(X) for b in model.boosters], axis=0)
    p_lin = model.linear.predict_proba(X)[:, 1]
    if model.weights is None:
        p = model.weight * p_gbm + (1 - model.weight) * p_lin
    else:
        w = model.weights
        p = w[0] * p_gbm + w[2] * p_lin
        if model.cats:
            p = p + w[1] * np.mean([c.predict_proba(X)[:, 1] for c in model.cats], axis=0)
        if model.monos:
            p = p + w[3] * np.mean([b.predict(X) for b in model.monos], axis=0)
    return np.clip(np.nan_to_num(p, nan=model.base_rate), 0.0, 1.0)
