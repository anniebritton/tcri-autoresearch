"""Rapid-intensification probability: blend of regularized logistic regression and
gradient boosting on SHIPS predictors plus engineered intensity-trend features.

The blend weight is chosen by out-of-fold Brier score on the fitting data, then both
models are refit on all fitting rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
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
    vmpi = _col(x, names, "VMPI_h+000")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12_fill = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    extra = np.column_stack([
        dv6,
        dv12_fill,
        pot,
        np.log1p(np.clip(pot, 0, None)),
        v0 ** 2 / 100.0,
        np.isnan(v12).astype(float),
        np.isnan(_col(x, names, "IRM1_p02")).astype(float),
    ])
    return np.hstack([x, extra])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _make_gb():
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
    )


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    oof_lr = np.zeros(len(y))
    oof_gb = np.zeros(len(y))
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, te in skf.split(X, y):
            oof_lr[te] = _make_lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            oof_gb[te] = _make_gb().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        weights = np.linspace(0.0, 1.0, 11)
        scores = [np.mean((w * oof_gb + (1 - w) * oof_lr - y) ** 2) for w in weights]
        w = float(weights[int(np.argmin(scores))])
    else:
        w = 0.5

    lr = _make_lr().fit(X, y)
    gb = _make_gb().fit(X, y)
    return {"const": None, "lr": lr, "gb": gb, "w": w}


def predict(model, x, feature_names):
    if model["const"] is not None:
        return np.full(len(x), model["const"])
    X = _features(x, feature_names)
    p_lr = model["lr"].predict_proba(X)[:, 1]
    p_gb = model["gb"].predict_proba(X)[:, 1]
    p = model["w"] * p_gb + (1 - model["w"]) * p_lr
    return np.clip(p, 0.0, 1.0)
