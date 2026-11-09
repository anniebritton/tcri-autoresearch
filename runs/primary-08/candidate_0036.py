"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived features (recent intensity trend, potential-intensity
gap, unit-scaled shear and SST) are added to the raw predictors. A regularised
logistic regression on a compact SHIPS-RII-style predictor set and a shallow,
early-stopped gradient-boosting model on all predictors are averaged. The logistic
member sees each predictor through a quantile-knot cubic spline basis (an additive
GAM), so non-monotone effects such as the mid-intensity RI peak are captured without
the variance of a tree model; short-term infrared cooling trends (1.5 h minus 3 h
image) are added as derived features for both members. The booster's number of
rounds, the GAM penalty and the blend weight are chosen by out-of-fold Brier score on
contiguous (storm-preserving) folds rather than by a random early-stopping split.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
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


N_FOLDS = 5
MAX_ITER = 700
C_GRID = [0.01, 0.03, 0.1]
W_GRID = [0.4, 0.5, 0.6, 0.7, 0.8]


def _make_lin(c):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=5000),
    )


def _make_gbm(n_iter):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
    )


def _tune(xl, xf, y):
    """Choose booster rounds, GAM penalty and blend weight by out-of-fold Brier score.

    Folds are contiguous so each storm's highly autocorrelated rows stay together;
    the random split used by built-in early stopping leaks across neighbouring rows.
    """
    n = len(y)
    stage_sse = np.zeros(MAX_ITER)
    oof_lin = np.full((len(C_GRID), n), np.nan)
    oof_gbm = np.full((MAX_ITER, n), np.nan, dtype=np.float32)
    for tr, te in KFold(n_splits=N_FOLDS, shuffle=False).split(xl):
        if len(np.unique(y[tr])) < 2:
            return None
        for i, c in enumerate(C_GRID):
            oof_lin[i, te] = _make_lin(c).fit(xl[tr], y[tr]).predict_proba(xl[te])[:, 1]
        gbm = _make_gbm(MAX_ITER).fit(xf[tr], y[tr])
        k = 0
        for k, p in enumerate(gbm.staged_predict_proba(xf[te])):
            oof_gbm[k, te] = p[:, 1]
            stage_sse[k] += np.sum((p[:, 1] - y[te]) ** 2)
        # A fold that finished early keeps its last stage for the remaining rounds.
        for j in range(k + 1, MAX_ITER):
            oof_gbm[j, te] = oof_gbm[k, te]
            stage_sse[j] += np.sum((oof_gbm[k, te] - y[te]) ** 2)
    best_iter = int(np.argmin(stage_sse)) + 1
    best_c = C_GRID[int(np.argmin([np.mean((o - y) ** 2) for o in oof_lin]))]
    p_g = oof_gbm[best_iter - 1].astype(np.float64)
    p_l = oof_lin[C_GRID.index(best_c)]
    best_w = W_GRID[int(np.argmin([np.mean((w * p_g + (1 - w) * p_l - y) ** 2) for w in W_GRID]))]
    # Refit on all rows, which is about 1.25x a training fold, so allow slightly more rounds.
    return max(20, int(round(best_iter * 1.1))), best_c, best_w


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    if len(np.unique(y)) < 2:
        return {"const": float(np.mean(y)) if len(y) else 0.1}

    xl = _linear(fit_x, names)
    keep = ~np.all(np.isnan(xl), axis=0)
    xl = xl[:, keep]
    xf = _full(fit_x, names)
    tuned = None
    if np.sum(y) >= 50 and len(y) >= 500:
        tuned = _tune(xl, xf, y)
    n_iter, c, w = tuned if tuned is not None else (250, 0.03, 0.6)
    lin = _make_lin(c).fit(xl, y)
    gbm = _make_gbm(n_iter).fit(xf, y)
    return {"lin": lin, "keep": keep, "gbm": gbm, "w": w}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    p_lin = model["lin"].predict_proba(_linear(x, names)[:, model["keep"]])[:, 1]
    p_gbm = model["gbm"].predict_proba(_full(x, names))[:, 1]
    p = model["w"] * p_gbm + (1 - model["w"]) * p_lin
    return np.clip(p, 0.0, 1.0)
