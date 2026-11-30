"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style predictors and a shallow, slowly-learned gradient-boosted tree model
on all features plus physically motivated derived features.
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


def _lin_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def _gbm_model(n, n_estimators, seed=0):
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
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
        random_state=seed,
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(fit_x, fit_y, feature_names):
    """Out-of-fold CV picks the boosting length, blend weight, and a Platt recalibration."""
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=float)
    d = np.clip(_derived(fit_x, names), -1e6, 1e6)
    full = np.column_stack([fit_x, d])
    n = len(y)

    grid = list(range(100, 1501, 50))
    oof_lin = np.zeros(n)
    oof_gbm = np.zeros((len(grid), n))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, va in skf.split(full, y.astype(int)):
        lin = _lin_model().fit(d[tr], y[tr])
        oof_lin[va] = lin.predict_proba(d[va])[:, 1]
        gbm = _gbm_model(len(tr), grid[-1]).fit(full[tr], y[tr])
        for i, k in enumerate(grid):
            oof_gbm[i, va] = gbm.predict_proba(full[va], num_iteration=k)[:, 1]

    briers = ((oof_gbm - y) ** 2).mean(axis=1)
    best_i = int(np.argmin(briers))
    n_trees = int(round(grid[best_i] * 1.1))
    p_g = oof_gbm[best_i]

    weights = np.linspace(0.0, 1.0, 21)
    wb = [(((1 - w) * oof_lin + w * p_g - y) ** 2).mean() for w in weights]
    w = float(weights[int(np.argmin(wb))])
    blend = (1 - w) * oof_lin + w * p_g

    cal = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(blend)[:, None], y)
    cal_p = cal.predict_proba(_logit(blend)[:, None])[:, 1]
    use_cal = ((cal_p - y) ** 2).mean() < ((blend - y) ** 2).mean()

    lin = _lin_model().fit(d, y)
    gbms = [_gbm_model(n, n_trees, seed).fit(full, y) for seed in range(3)]
    return {"names": names, "lin": lin, "gbms": gbms, "w": w,
            "cal": cal if use_cal else None}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    d = np.clip(_derived(x, model["names"]), -1e6, 1e6)
    full = np.column_stack([x, d])
    p_lin = model["lin"].predict_proba(d)[:, 1]
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    w = model["w"]
    p = (1 - w) * p_lin + w * p_gbm
    if model["cal"] is not None:
        p = model["cal"].predict_proba(_logit(p)[:, None])[:, 1]
    return np.clip(p, 0.0, 1.0)
