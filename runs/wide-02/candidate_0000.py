"""Blend of a regularized LightGBM and an L2 logistic regression on raw plus
SHIPS-RII-style engineered predictors (recent intensity change, potential
intensification, shear, moisture, inner-core convection, ocean heat).
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
    extra = [
        v0 - v6,
        v0 - v12,
        mpi - v0,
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


_KEY = [-15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1]


def fit(fit_x, fit_y, feature_names):
    z = _engineer(fit_x, feature_names)
    y = np.asarray(fit_y, dtype=np.float64)

    gbm = lgb.LGBMClassifier(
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
        random_state=0,
        n_jobs=4,
    )
    gbm.fit(z, y)

    # Logistic regression on the compact physically motivated set plus a few raw columns.
    zl = z[:, _KEY]
    lr = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )
    lr.fit(zl, y)
    return {"gbm": gbm, "lr": lr}


def predict(model, x, feature_names):
    z = _engineer(x, feature_names)
    p_gbm = model["gbm"].predict_proba(z)[:, 1]
    p_lr = model["lr"].predict_proba(z[:, _KEY])[:, 1]
    p = 0.6 * p_gbm + 0.4 * p_lr
    return np.clip(p, 0.0, 1.0)
