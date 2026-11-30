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


def _gbm(n, seed, mono=None):
    kw = {}
    if mono is not None:
        kw = {"monotone_constraints": mono, "monotone_constraints_method": "advanced"}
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
        **kw,
    )


def _lin():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# Physically expected sign of each derived column's effect on RI probability
# (0 = unconstrained), in _derived order.
_MONO = [1, 1, 1, 1, -1, -1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]


def fit(fit_x, fit_y, feature_names):
    """Logistic + LightGBM blend, plus a monotone-constrained LightGBM boosted
    from the cross-fitted logistic logit (residual boosting)."""
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=float)
    d = np.clip(_derived(fit_x, names), -1e6, 1e6)
    n = len(y)

    lin = _lin()
    lin.fit(d, y)

    full = np.column_stack([fit_x, d])
    gbm = _gbm(n, 0)
    gbm.fit(full, y)

    # Cross-fitted logistic logits as offset so the residual booster does not
    # learn from in-sample linear fits.
    off = np.zeros(n)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in folds.split(d, y.astype(int)):
        m = _lin()
        m.fit(d[tr], y[tr])
        off[te] = _logit(m.predict_proba(d[te])[:, 1])
    mono = [0] * fit_x.shape[1] + _MONO
    res = _gbm(n, 1, mono)
    res.set_params(n_estimators=300 if n > 3000 else 200, learning_rate=0.02)
    res.fit(full, y, init_score=off)
    return {"names": names, "lin": lin, "gbm": gbm, "res": res}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    d = np.clip(_derived(x, model["names"]), -1e6, 1e6)
    full = np.column_stack([x, d])
    p_lin = model["lin"].predict_proba(d)[:, 1]
    p_gbm = model["gbm"].predict_proba(full)[:, 1]
    p_old = 0.4 * p_lin + 0.6 * p_gbm
    z = _logit(p_lin) + model["res"].predict(full, raw_score=True)
    p_res = 1.0 / (1.0 + np.exp(-z))
    p = 0.5 * p_old + 0.5 * p_res
    return np.clip(p, 0.0, 1.0)
