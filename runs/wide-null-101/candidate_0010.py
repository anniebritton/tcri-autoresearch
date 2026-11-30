"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style predictors and a shallow, slowly-learned gradient-boosted tree model
on all features plus physically motivated derived features.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler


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


def _binned(dc, med, bins):
    miss = np.isnan(dc).astype(float)
    return np.column_stack([bins.transform(np.where(np.isnan(dc), med, dc)), miss])


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=float)
    d = _derived(fit_x, names)

    lin = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )
    lin.fit(np.clip(d, -1e6, 1e6), y)

    # SHIPS-RII-Bayesian-style additive model: each predictor binned at quantiles,
    # one-hot, with a missing-value indicator, under strong L2.
    dc = np.clip(d, -1e6, 1e6)
    med = np.nanmedian(dc, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    bins = KBinsDiscretizer(n_bins=6, encode="onehot-dense", strategy="quantile")
    bins.fit(np.where(np.isnan(dc), med, dc))
    add = LogisticRegression(C=0.05, max_iter=3000)
    add.fit(_binned(dc, med, bins), y)

    full = np.column_stack([fit_x, d])
    n = len(y)
    gbm = lgb.LGBMClassifier(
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
    gbm.fit(full, y)
    return {"names": names, "lin": lin, "gbm": gbm, "med": med, "bins": bins, "add": add}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    d = _derived(x, model["names"])
    p_lin = model["lin"].predict_proba(np.clip(d, -1e6, 1e6))[:, 1]
    p_gbm = model["gbm"].predict_proba(np.column_stack([x, d]))[:, 1]
    dc = np.clip(d, -1e6, 1e6)
    p_add = model["add"].predict_proba(_binned(dc, model["med"], model["bins"]))[:, 1]
    p = 0.2 * p_lin + 0.2 * p_add + 0.6 * p_gbm
    return np.clip(p, 0.0, 1.0)
