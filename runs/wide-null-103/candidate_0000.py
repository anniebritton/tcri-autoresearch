"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features (recent intensity trend, intensification potential,
shear, ocean heat, inner-core convection) are added to the raw predictors. A
LightGBM ensemble with cross-validated round count is averaged with an
L2-regularised logistic regression; both are well calibrated under Brier score.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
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
        ])
    out = np.hstack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


class Model:
    def __init__(self, boosters, linear, base_rate, weight):
        self.boosters = boosters
        self.linear = linear
        self.base_rate = base_rate
        self.weight = weight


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


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
    base_rate = float(np.mean(y))
    if y.min() == y.max() or len(y) < 50:
        return Model([], None, base_rate, 0.0)
    X = _features(fit_x, feature_names)
    y_int = y.astype(int)

    n_splits = int(min(5, max(2, min(np.bincount(y_int)))))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    best_iters = []
    oof_gbm = np.zeros(len(y))
    oof_lin = np.zeros(len(y))
    for k, (tr, va) in enumerate(skf.split(X, y_int)):
        params = dict(_PARAMS, seed=k)
        booster = lgb.train(
            params,
            lgb.Dataset(X[tr], y[tr]),
            num_boost_round=3000,
            valid_sets=[lgb.Dataset(X[va], y[va])],
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        it = max(booster.best_iteration, 50)
        best_iters.append(it)
        oof_gbm[va] = booster.predict(X[va], num_iteration=it)
        lin = _linear()
        lin.fit(X[tr], y_int[tr])
        oof_lin[va] = lin.predict_proba(X[va])[:, 1]

    rounds = int(np.mean(best_iters) * 1.1)
    weights = np.linspace(0.0, 1.0, 21)
    scores = [np.mean((w * oof_gbm + (1 - w) * oof_lin - y) ** 2) for w in weights]
    weight = float(weights[int(np.argmin(scores))])

    boosters = []
    for seed in range(5):
        params = dict(_PARAMS, seed=100 + seed)
        boosters.append(lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds))
    linear = _linear()
    linear.fit(X, y_int)
    return Model(boosters, linear, base_rate, weight)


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
    p = model.weight * p_gbm + (1 - model.weight) * p_lin
    return np.clip(np.nan_to_num(p, nan=model.base_rate), 0.0, 1.0)
