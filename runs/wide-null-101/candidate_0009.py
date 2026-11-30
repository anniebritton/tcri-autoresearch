"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style predictors and a shallow, slowly-learned gradient-boosted tree model
on all features plus physically motivated derived features.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _derived(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    shear = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    irsd = _col(x, names, "IRM1_p05")
    irsd = np.where(np.isnan(irsd), _col(x, names, "IRM3_p05"), irsd) / 10.0
    cold = _col(x, names, "IRM1_p09")
    cold = np.where(np.isnan(cold), _col(x, names, "IRM3_p09"), cold)
    d200 = _col(x, names, "D200_h+000")
    sst = _col(x, names, "NSST_h+000")
    sst = np.where(np.isnan(sst), _col(x, names, "DSST_h+000"), sst) / 10.0
    land = _col(x, names, "distance_to_land_km")
    pw = _col(x, names, "PW08_h+000")
    eneg = _col(x, names, "ENEG_h+000")
    return np.column_stack([
        dv12, dv6, pot, pot * (pot > 0), shear, shear * np.nan_to_num(v0, nan=50.0),
        rhlo, ohc, irsd, cold, d200, sst, np.log1p(np.clip(land, 0, None)),
        v0, v0 ** 2, pw, eneg,
    ])


def _make_lin():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def _make_gbm(n):
    return lgb.LGBMClassifier(
        n_estimators=600 if n > 3000 else 400,
        learning_rate=0.02,
        num_leaves=15,
        max_depth=4,
        min_child_samples=max(20, n // 200),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=5.0,
        verbose=-1,
        n_jobs=1,
        random_state=0,
    )


def _make_et(n):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=max(10, n // 300),
            max_features=0.3,
            n_jobs=1,
            random_state=0,
        ),
    )


def _members(x, d, models):
    dc = np.clip(d, -1e6, 1e6)
    full = np.column_stack([x, d])
    return np.column_stack([
        models[0].predict_proba(dc)[:, 1],
        models[1].predict_proba(full)[:, 1],
        models[2].predict_proba(np.clip(full, -1e6, 1e6))[:, 1],
    ])


def _fit_members(x, d, y):
    n = len(y)
    full = np.column_stack([x, d])
    lin = _make_lin().fit(np.clip(d, -1e6, 1e6), y)
    gbm = _make_gbm(n).fit(full, y)
    et = _make_et(n).fit(np.clip(full, -1e6, 1e6), y)
    return [lin, gbm, et]


def _blend_weights(oof, y):
    """Grid search simplex weights minimizing out-of-fold Brier score."""
    best_w, best_s = np.array([0.4, 0.6, 0.0]), np.inf
    grid = np.arange(0.0, 1.0001, 0.05)
    for a in grid:
        for b in grid:
            c = 1.0 - a - b
            if c < -1e-9:
                continue
            w = np.array([a, b, max(c, 0.0)])
            s = np.mean((oof @ w - y) ** 2)
            if s < best_s:
                best_s, best_w = s, w
    # shrink toward the proven 40/60 blend to limit overfitting of the weights
    return 0.5 * best_w + 0.5 * np.array([0.4, 0.6, 0.0])


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=float)
    d = _derived(fit_x, names)

    oof = np.zeros((len(y), 3))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in skf.split(fit_x, y.astype(int)):
        ms = _fit_members(fit_x[tr], d[tr], y[tr])
        oof[te] = _members(fit_x[te], d[te], ms)
    w = _blend_weights(oof, y)

    return {"names": names, "models": _fit_members(fit_x, d, y), "w": w}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    d = _derived(x, model["names"])
    p = _members(x, d, model["models"]) @ model["w"]
    return np.clip(p, 0.0, 1.0)
