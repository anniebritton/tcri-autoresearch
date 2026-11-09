"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived features (recent intensity trend, potential-intensity
gap, unit-scaled shear and SST) are added to the raw predictors. A regularised
logistic regression on a compact SHIPS-RII-style predictor set and a shallow,
early-stopped gradient-boosting model on all predictors are averaged. The logistic
member sees each predictor through a quantile-knot cubic spline basis (an additive
GAM), so non-monotone effects such as the mid-intensity RI peak are captured without
the variance of a tree model; short-term infrared cooling trends (1.5 h minus 3 h
image) are added as derived features for both members. The boosting length is chosen
on a contiguous hold-out at the end of the fitting rows (keeping storms together), then
the booster is refit on all rows with that length.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

LINEAR_RAW = [
    "SHDC_h+000", "SHRD_h+000", "SHRG_h+000", "RHLO_h+000", "RHMD_h+000",
    "D200_h+000", "Z850_h+000", "NOHC_h+000", "DSST_h+000", "VMPI_h+000",
    "IRM1_p03", "IRM1_p09", "IRM1_p11", "IRM1_p16", "EPOS_h+000", "TWXC_h+000",
    "PW01_h+000", "PW19_h+000", "init_intensity_kt", "init_lat",
    "distance_to_land_km", "basin_is_al", "U200_h+000", "G200_h+000", "IRM1_p05", "IRM1_p08",
]
HOLDOUT = 0.2
MIN_ITER = 30
MAX_ITER = 600
DEFAULT_ITER = 150
IR_TREND = ["p02", "p03", "p05", "p08", "p09", "p11", "p16"]
DERIVED = ["dv6", "dv12", "pot", "pot2", "v2", "pot_frac", "log_land", "doy_sin", "doy_cos"] + [
    "ir_trend_" + p for p in IR_TREND
]


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _derived(x, names):
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    mpi = _col(x, names, "VMPI_h+000")
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    pot = mpi - v0
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = v0 / np.where(mpi > 1, mpi, np.nan)
    ang = 2 * np.pi * doy / 365.25
    trends = [_col(x, names, "IRM1_" + p) - _col(x, names, "IRM3_" + p) for p in IR_TREND]
    return np.column_stack([
        v0 - v6, v0 - v12, pot, pot ** 2 / 100.0, v0 ** 2 / 100.0, frac,
        np.log1p(np.clip(land, 0, None)), np.sin(ang), np.cos(ang),
    ] + trends)


def _full(x, names):
    x = np.asarray(x, dtype=np.float64)
    return np.hstack([x, _derived(x, names)])


def _linear(x, names):
    x = np.asarray(x, dtype=np.float64)
    raw = np.column_stack([_col(x, names, n) for n in LINEAR_RAW])
    return np.hstack([raw, _derived(x, names)])


def _gbm(n_iter):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
    )


def _boost_length(xf, y):
    n_tr = int(round(len(y) * (1 - HOLDOUT)))
    y_tr, y_ho = y[:n_tr], y[n_tr:]
    if len(np.unique(y_tr)) < 2 or np.sum(y_ho) < 5:
        return DEFAULT_ITER
    gbm = _gbm(MAX_ITER).fit(xf[:n_tr], y_tr)
    losses = []
    for p in gbm.staged_predict_proba(xf[n_tr:]):
        q = np.clip(p[:, 1], 1e-6, 1 - 1e-6)
        losses.append(-np.mean(y_ho * np.log(q) + (1 - y_ho) * np.log(1 - q)))
    best = int(np.argmin(losses)) + 1
    # Scale up for the larger refit sample, within sensible bounds.
    return int(np.clip(round(best / (1 - HOLDOUT)), MIN_ITER, MAX_ITER))


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    if len(np.unique(y)) < 2:
        return {"const": float(np.mean(y)) if len(y) else 0.1}

    xl = _linear(fit_x, names)
    keep = ~np.all(np.isnan(xl), axis=0)
    lin = make_pipeline(
        SimpleImputer(strategy="median"),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=5000),
    )
    lin.fit(xl[:, keep], y)

    # Choose the boosting length on a contiguous (storm-preserving) hold-out instead of the
    # built-in random split, whose rows share storms with the training rows and so stop late.
    xf = _full(fit_x, names)
    n_iter = _boost_length(xf, y)
    gbm = _gbm(n_iter).fit(xf, y)
    return {"lin": lin, "keep": keep, "gbm": gbm, "w": 0.6}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    p_lin = model["lin"].predict_proba(_linear(x, names)[:, model["keep"]])[:, 1]
    p_gbm = model["gbm"].predict_proba(_full(x, names))[:, 1]
    p = model["w"] * p_gbm + (1 - model["w"]) * p_lin
    return np.clip(p, 0.0, 1.0)
