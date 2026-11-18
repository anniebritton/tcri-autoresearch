"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features are added to the raw SHIPS-style predictors (intensity
trend, distance below potential intensity, shear components, inner-core convection),
then a bagged HistGradientBoosting classifier (native NaN handling) is averaged with a
regularized logistic regression on median-imputed, standardized inputs.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    doy = _col(x, names, "day_of_year")
    extra = [
        v0 - v6,
        v0 - v12,
        mpi - v0,
        (mpi - v0) / np.maximum(mpi, 1.0),
        shdc * np.sin(sddc),
        shdc * np.cos(sddc),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        _col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03"),
        _col(x, names, "IRM1_p09") - _col(x, names, "IRM3_p09"),
        _col(x, names, "NSST_h+000") - _col(x, names, "XNST_h+000"),
        np.log1p(np.maximum(_col(x, names, "distance_to_land_km"), 0.0)),
        (v0 - 65.0) ** 2 / 100.0,
        shdc * (mpi - v0) / 100.0,
        _col(x, names, "SHRD_h+000") / 10.0 - shdc,
        _col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02"),
        _col(x, names, "RHMD_h+000") - _col(x, names, "RHLO_h+000"),
        np.log1p(np.maximum(_col(x, names, "NOHC_h+000"), 0.0)),
        (v0 - v6) * (mpi - v0) / 100.0,
    ]
    return np.column_stack([x] + extra)


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    boosters = []
    for seed in range(8):
        clf = HistGradientBoostingClassifier(
            learning_rate=0.02,
            max_iter=450,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=False,
            random_state=seed,
        )
        clf.fit(X, y)
        boosters.append(clf)
    finite = np.isfinite(X).any(axis=0)
    linear = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )
    linear.fit(X[:, finite], y)
    return {"boosters": boosters, "linear": linear, "finite": finite,
            "prior": float(np.mean(y))}


def predict(model, x, feature_names):
    X = _features(x, feature_names)
    p_gb = np.mean([b.predict_proba(X)[:, 1] for b in model["boosters"]], axis=0)
    p_lr = model["linear"].predict_proba(X[:, model["finite"]])[:, 1]
    p = 0.6 * p_gb + 0.4 * p_lr
    p = np.where(np.isfinite(p), p, model["prior"])
    return np.clip(p, 0.001, 0.999)
