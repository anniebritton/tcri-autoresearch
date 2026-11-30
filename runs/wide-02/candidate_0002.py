"""Seed-bagged regularized LightGBM, a CatBoost model, and an L2 logistic regression
on raw plus SHIPS-RII-style engineered predictors (recent intensity change, potential
intensification, shear, moisture, inner-core convection, ocean heat, land).
The three-way blend weights are chosen by minimizing out-of-fold Brier score at fit
time, shrunk toward a fixed prior.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _engineer(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    mpi = _col(x, names, "VMPI_h+000")
    pot = mpi - v0
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    extra = [
        # Raw columns used by the logistic model (kept in the tail block).
        _col(x, names, "init_lat"),
        _col(x, names, "basin_is_al"),
        np.log1p(np.clip(land, 0, None)),
        np.cos(2 * np.pi * (doy - 250.0) / 365.25),
        v0,
        _col(x, names, "PENC_h+000") / 10.0,
        _col(x, names, "SHRG_h+000") / 10.0,
        _col(x, names, "PW08_h+000") / 10.0,
        np.clip(pot, 0, None) ** 2 / 100.0,
        # Original SHIPS-RII-style block.
        v0 - v6,
        v0 - v12,
        pot,
        v0 / np.where(mpi > 0, mpi, np.nan),
        _col(x, names, "SHDC_h+000") / 10.0,
        _col(x, names, "SHRD_h+000") / 10.0,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        _col(x, names, "D200_h+000"),
        _col(x, names, "IRM1_p03") / 10.0,
        _col(x, names, "IRM1_p09"),
        _col(x, names, "NOHC_h+000"),
        _col(x, names, "DSST_h+000") / 10.0,
        _col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03"),
        _col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02"),
    ]
    return np.column_stack([x] + extra)


_N_EXTRA = 24
_KEY = list(range(-_N_EXTRA, 0))
_SEEDS = (0, 1, 2)


def _gbm(seed):
    return lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.02,
        num_leaves=15,
        max_depth=5,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=5.0,
        verbose=-1,
        random_state=seed,
        n_jobs=4,
    )


def _cat(seed):
    return CatBoostClassifier(
        iterations=600,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=10.0,
        rsm=0.5,
        random_seed=seed,
        verbose=0,
        thread_count=4,
        allow_writing_files=False,
    )


def _lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def _fit_all(z, y, seeds):
    gbms = [_gbm(s).fit(z, y) for s in seeds]
    cats = [_cat(s).fit(z, y) for s in seeds[:2]]
    lr = _lr().fit(z[:, _KEY], y)
    return gbms, cats, lr


def _pred_all(gbms, cats, lr, z):
    p_gbm = np.mean([g.predict_proba(z)[:, 1] for g in gbms], axis=0)
    p_cat = np.mean([c.predict_proba(z)[:, 1] for c in cats], axis=0)
    p_lr = lr.predict_proba(z[:, _KEY])[:, 1]
    return np.column_stack([p_gbm, p_cat, p_lr])


_PRIOR_W = np.array([0.35, 0.35, 0.30])


def fit(fit_x, fit_y, feature_names):
    z = _engineer(fit_x, feature_names)
    y = np.asarray(fit_y, dtype=np.float64).astype(int)

    # Out-of-fold predictions to pick the blend weights.
    w = _PRIOR_W.copy()
    try:
        oof = np.zeros((len(y), 3))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in skf.split(z, y):
            oof[te] = _pred_all(*_fit_all(z[tr], y[tr], (0,)), z[te])
        best, best_score = None, np.inf
        steps = np.linspace(0.0, 1.0, 11)
        for a in steps:
            for b in steps:
                if a + b > 1.0 + 1e-9:
                    continue
                cand = np.array([a, b, max(0.0, 1.0 - a - b)])
                score = np.mean((oof @ cand - y) ** 2)
                if score < best_score:
                    best, best_score = cand, score
        # Shrink toward the prior weights to limit noise in the selection.
        w = 0.5 * best + 0.5 * _PRIOR_W
    except ValueError:
        pass

    gbms, cats, lr = _fit_all(z, y, _SEEDS)
    return {"gbms": gbms, "cats": cats, "lr": lr, "w": w}


def predict(model, x, feature_names):
    z = _engineer(x, feature_names)
    p = _pred_all(model["gbms"], model["cats"], model["lr"], z) @ model["w"]
    return np.clip(p, 0.0, 1.0)
