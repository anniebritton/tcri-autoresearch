"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features (potential-intensity headroom, recent intensity trend,
shear, moisture) are added to the raw SHIPS-style predictors. A regularized
histogram gradient-boosting model and an L2 logistic regression are fitted, and the
blend weight, tree shape and boosting length are chosen by stratified cross-validation on the
fitting data to minimise the Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ITER_GRID = (100, 200, 400, 700)
SHAPE_GRID = ((7, 60), (15, 40), (31, 20))
WEIGHT_GRID = np.linspace(0.0, 1.0, 21)
N_SEEDS = 5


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
    al = _col(x, names, "basin_is_al")
    ir_sd = _col(x, names, "IRM1_p03")
    ir_sd = np.where(np.isnan(ir_sd), _col(x, names, "IRM3_p03"), ir_sd) / 10.0
    ir_m = _col(x, names, "IRM1_p02")
    ir_m = np.where(np.isnan(ir_m), _col(x, names, "IRM3_p02"), ir_m) / 10.0
    land = _col(x, names, "distance_to_land_km")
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
            al * (vmpi - v0),
            al * shdc,
            ir_sd,
            ir_m,
            np.log1p(np.maximum(land, 0.0)),
        ])
    return np.hstack([x, extra])


def _hgb(n_iter, shape=(15, 40), seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=shape[0],
        min_samples_leaf=shape[1],
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _logit():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _clean(z):
    z = np.where(np.isfinite(z), z, np.nan)
    return z


def fit(fit_x, fit_y, feature_names):
    z = _clean(_features(fit_x, feature_names))
    y = np.asarray(fit_y, dtype=int)
    n_splits = 5 if min(np.bincount(y, minlength=2)) >= 5 else 2

    oof_h = {(k, sh): np.zeros(len(y)) for k in ITER_GRID for sh in SHAPE_GRID}
    oof_l = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, te in skf.split(z, y):
        for sh in SHAPE_GRID:
            m = _hgb(max(ITER_GRID), sh).fit(z[tr], y[tr])
            stages = list(m.staged_predict_proba(z[te]))
            for k in ITER_GRID:
                oof_h[(k, sh)][te] = stages[k - 1][:, 1]
        oof_l[te] = _logit().fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]

    best = (np.inf, (ITER_GRID[0], SHAPE_GRID[1]), 0.5)
    for key, ph in oof_h.items():
        for w in WEIGHT_GRID:
            p = w * ph + (1.0 - w) * oof_l
            s = np.mean((p - y) ** 2)
            if s < best[0]:
                best = (s, key, w)
    _, (n_iter, shape), w = best

    hgbs = [_hgb(n_iter, shape, seed).fit(z, y) for seed in range(N_SEEDS)]
    logit = _logit().fit(z, y)
    return {"hgb": hgbs, "logit": logit, "w": float(w), "names": list(feature_names)}


def predict(model, x, feature_names):
    z = _clean(_features(x, feature_names))
    ph = np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0)
    pl = model["logit"].predict_proba(z)[:, 1]
    p = model["w"] * ph + (1.0 - model["w"]) * pl
    return np.clip(p, 0.0, 1.0)
