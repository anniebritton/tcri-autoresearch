"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived features (recent intensity trend, potential-intensity
gap, unit-scaled shear and SST) are added to the raw predictors. A regularised
logistic regression on a compact SHIPS-RII-style predictor set and a shallow,
early-stopped gradient-boosting model on all predictors are averaged. The logistic
member sees each predictor through a quantile-knot cubic spline basis (an additive
GAM), so non-monotone effects such as the mid-intensity RI peak are captured without
the variance of a tree model; short-term infrared cooling trends (1.5 h minus 3 h
image) are added as derived features for both members. The blend weight and a
two-parameter logistic recalibration of the blended log-odds are chosen from 5-fold
out-of-fold predictions on the fitting data, minimising the Brier score directly.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

LINEAR_RAW = [
    "SHDC_h+000", "SHRD_h+000", "SHRG_h+000", "RHLO_h+000", "RHMD_h+000",
    "D200_h+000", "Z850_h+000", "NOHC_h+000", "DSST_h+000", "VMPI_h+000",
    "IRM1_p03", "IRM1_p09", "IRM1_p11", "IRM1_p16", "EPOS_h+000", "TWXC_h+000",
    "PW01_h+000", "PW19_h+000", "init_intensity_kt", "init_lat",
    "distance_to_land_km", "basin_is_al", "U200_h+000", "G200_h+000", "IRM1_p05", "IRM1_p08",
]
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


def _fit_members(fit_x, y, names):
    xl = _linear(fit_x, names)
    keep = ~np.all(np.isnan(xl), axis=0)
    lin = make_pipeline(
        SimpleImputer(strategy="median"),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=5000),
    )
    lin.fit(xl[:, keep], y)

    gbm = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=600,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        scoring="loss",
        random_state=0,
    )
    gbm.fit(_full(fit_x, names), y)
    return {"lin": lin, "keep": keep, "gbm": gbm}


def _member_probs(model, x, names):
    p_lin = model["lin"].predict_proba(_linear(x, names)[:, model["keep"]])[:, 1]
    p_gbm = model["gbm"].predict_proba(_full(x, names))[:, 1]
    return p_gbm, p_lin


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _blend_and_calibrate(p_gbm, p_lin, y):
    """Blend weight and log-odds recalibration minimising out-of-fold Brier score."""
    best = (np.inf, 0.6)
    for w in np.linspace(0.0, 1.0, 21):
        b = np.mean((w * p_gbm + (1 - w) * p_lin - y) ** 2)
        if b < best[0] - 1e-6 or (abs(b - best[0]) <= 1e-6 and abs(w - 0.6) < abs(best[1] - 0.6)):
            best = (b, w)
    w = best[1]
    z = _logit(w * p_gbm + (1 - w) * p_lin)
    cal = LogisticRegression(C=10.0, max_iter=1000).fit(z[:, None], y)
    a, c = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    p_cal = 1 / (1 + np.exp(-(a * z + c)))
    if not (0.5 < a < 2.0) or np.mean((p_cal - y) ** 2) >= best[0]:
        a, c = 1.0, 0.0
    return float(w), a, c


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    if len(np.unique(y)) < 2:
        return {"const": float(np.mean(y)) if len(y) else 0.1}

    model = _fit_members(fit_x, y, names)
    model.update({"w": 0.6, "a": 1.0, "c": 0.0})
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits >= 2:
        oof = np.zeros((len(y), 2))
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, te in folds.split(fit_x, y):
            if len(np.unique(y[tr])) < 2:
                return model
            sub = _fit_members(fit_x[tr], y[tr], names)
            oof[te] = np.column_stack(_member_probs(sub, fit_x[te], names))
        w, a, c = _blend_and_calibrate(oof[:, 0], oof[:, 1], y)
        model.update({"w": w, "a": a, "c": c})
    return model


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    p_gbm, p_lin = _member_probs(model, x, names)
    p = model["w"] * p_gbm + (1 - model["w"]) * p_lin
    if model["a"] != 1.0 or model["c"] != 0.0:
        p = 1 / (1 + np.exp(-(model["a"] * _logit(p) + model["c"])))
    return np.clip(p, 0.0, 1.0)
