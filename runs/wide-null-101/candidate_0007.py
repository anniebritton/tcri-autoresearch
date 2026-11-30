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
from sklearn.model_selection import StratifiedKFold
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
    rhmd = _col(x, names, "RHMD_h+000")
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    frac = v0 / np.where(vmpi > 0, vmpi, np.nan)
    return np.column_stack([
        dv12, dv6, pot, pot * (pot > 0), shear, shear * np.nan_to_num(v0, nan=50.0),
        rhlo, ohc, irsd, cold, d200, sst, np.log1p(np.clip(land, 0, None)),
        v0, v0 ** 2, pw, eneg, rhmd, shgc, frac,
    ])


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _make_lin():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def _make_gbm(n, seed):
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
        random_state=seed,
    )


def _base_logits(lin, gbms, d, full):
    p_lin = lin.predict_proba(np.clip(d, -1e6, 1e6))[:, 1]
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in gbms], axis=0)
    return np.column_stack([_logit(p_lin), _logit(p_gbm)])


def fit(fit_x, fit_y, feature_names):
    """Base models plus a logistic stacker fitted on out-of-fold logits."""
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=float)
    d = _derived(fit_x, names)
    full = np.column_stack([fit_x, d])
    n = len(y)

    oof = np.zeros((n, 2))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in skf.split(full, y):
        lin_k = _make_lin().fit(np.clip(d[tr], -1e6, 1e6), y[tr])
        gbm_k = _make_gbm(len(tr), 0).fit(full[tr], y[tr])
        oof[te] = _base_logits(lin_k, [gbm_k], d[te], full[te])
    stack = LogisticRegression(C=1.0, max_iter=1000).fit(oof, y)

    lin = _make_lin().fit(np.clip(d, -1e6, 1e6), y)
    gbms = [_make_gbm(n, seed).fit(full, y) for seed in range(3)]
    return {"names": names, "lin": lin, "gbms": gbms, "stack": stack}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    d = _derived(x, model["names"])
    z = _base_logits(model["lin"], model["gbms"], d, np.column_stack([x, d]))
    p = model["stack"].predict_proba(z)[:, 1]
    return np.clip(p, 0.0, 1.0)
