"""Rapid-intensification probability: stacked blend of five diverse members.

Physically motivated features (potential-intensity headroom, recent intensity trend,
shear, moisture) are added to the raw SHIPS-style predictors. Members are regularized
histogram gradient boosting, an L2 logistic regression, an additive spline-logistic
model on a few key physical predictors, extremely randomized trees, and a small
booster restricted to SHIPS-RII-style predictors. Boosting
length and non-negative blend weights (summing to one) are chosen by stratified
cross-validation on the fitting data to minimise the Brier score.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

ITER_GRID = (100, 200, 400)
N_SEEDS = 5
N_REPEATS = 2
# Columns of the engineered block used by the additive spline model: headroom,
# 6 h trend, log deep shear, mid-level moisture, log ocean heat content, init intensity.
SPLINE_COLS = (0, 4, 5, 7, 8)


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
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhmd = _col(x, names, "RHMD_h+000")
    rhlo = _col(x, names, "RHLO_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    with np.errstate(invalid="ignore", divide="ignore"):
        extra = np.column_stack([
            vmpi - v0,
            (vmpi - v0) / np.maximum(vmpi, 1.0),
            v0 - v6,
            v0 - v12,
            np.where(np.isnan(v6), (v0 - v12) / 2.0, v0 - v6),
            np.log1p(np.maximum(shdc, 0.0)),
            np.log1p(np.maximum(shrd, 0.0)),
            (rhmd + rhlo) / 2.0,
            np.log1p(np.maximum(ohc, 0.0)),
            sst,
            (vmpi - v0) / (1.0 + shdc),
            v0 * (vmpi - v0),
        ])
    return np.hstack([x, extra])


def _hgb(n_iter, seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _logit():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _spline_inputs(z, n_raw, names):
    v0 = _col(z, list(names), "init_intensity_kt")
    cols = [z[:, n_raw + c] for c in SPLINE_COLS] + [v0]
    return np.column_stack(cols)


def _spline_logit():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3, extrapolation="constant"),
        LogisticRegression(C=0.1, max_iter=3000),
    )


def _extra(seed=0):
    return ExtraTreesClassifier(
        n_estimators=600,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=seed,
    )


# SHIPS-RII-style predictors for the compact booster member.
RII_RAW = (
    "SHRD_h+000", "SHDC_h+000", "D200_h+000", "RHLO_h+000", "RHMD_h+000", "NOHC_h+000",
    "VMPI_h+000", "DSST_h+000", "IRM1_p03", "IRM1_p09", "IRM1_p16", "PW21_h+000",
    "PW19_h+000", "TLAT_h+000", "init_intensity_kt", "basin_is_al", "distance_to_land_km",
)


def _rii_inputs(z, n_raw, names):
    names = list(names)
    cols = [_col(z, names, c) for c in RII_RAW]
    cols += [z[:, n_raw + c] for c in (0, 1, 3, 4)]
    return np.column_stack(cols)


def _hgb_rii(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=250,
        max_leaf_nodes=8,
        min_samples_leaf=60,
        l2_regularization=2.0,
        max_features=0.7,
        early_stopping=False,
        random_state=seed,
    )


def _impute():
    return SimpleImputer(strategy="median")


def _blend_weights(p, y):
    """Non-negative weights summing to one that minimise Brier score of p @ w."""
    k = p.shape[1]

    def loss(w):
        return np.mean((p @ w - y) ** 2)

    res = minimize(
        loss, np.full(k, 1.0 / k), method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w = np.clip(res.x if res.success else np.full(k, 1.0 / k), 0.0, None)
    return w / w.sum()


def _clean(z):
    z = np.where(np.isfinite(z), z, np.nan)
    return z


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    z = _clean(_features(fit_x, names))
    n_raw = np.asarray(fit_x).shape[1]
    zs = _spline_inputs(z, n_raw, names)
    zr = _rii_inputs(z, n_raw, names)
    y = np.asarray(fit_y, dtype=int)
    n_splits = 5 if min(np.bincount(y, minlength=2)) >= 5 else 2

    # Out-of-fold predictions are averaged over repeated splits so the boosting length
    # and blend weights are chosen from less noisy held-out estimates.
    oof_h = {k: np.zeros(len(y)) for k in ITER_GRID}
    oof_o = np.zeros((len(y), 4))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=N_REPEATS, random_state=0)
    for tr, te in cv.split(z, y):
        m = _hgb(max(ITER_GRID)).fit(z[tr], y[tr])
        stages = list(m.staged_predict_proba(z[te]))
        for k in ITER_GRID:
            oof_h[k][te] += stages[k - 1][:, 1] / N_REPEATS
        oof_o[te, 0] += _logit().fit(z[tr], y[tr]).predict_proba(z[te])[:, 1] / N_REPEATS
        oof_o[te, 1] += _spline_logit().fit(zs[tr], y[tr]).predict_proba(zs[te])[:, 1] / N_REPEATS
        imp = _impute().fit(z[tr])
        et = _extra().fit(imp.transform(z[tr]), y[tr])
        oof_o[te, 2] += et.predict_proba(imp.transform(z[te]))[:, 1] / N_REPEATS
        oof_o[te, 3] += _hgb_rii().fit(zr[tr], y[tr]).predict_proba(zr[te])[:, 1] / N_REPEATS

    best = (np.inf, ITER_GRID[0], None)
    for k in ITER_GRID:
        p = np.column_stack([oof_h[k], oof_o])
        w = _blend_weights(p, y)
        s = np.mean((p @ w - y) ** 2)
        if s < best[0]:
            best = (s, k, w)
    _, n_iter, w = best

    imp = _impute().fit(z)
    return {
        "hgb": [_hgb(n_iter, seed).fit(z, y) for seed in range(N_SEEDS)],
        "logit": _logit().fit(z, y),
        "spline": _spline_logit().fit(zs, y),
        "imp": imp,
        "extra": _extra().fit(imp.transform(z), y),
        "rii": [_hgb_rii(seed).fit(zr, y) for seed in range(N_SEEDS)],
        "w": [float(v) for v in w],
        "n_raw": n_raw,
    }


def predict(model, x, feature_names):
    names = list(feature_names)
    z = _clean(_features(x, names))
    zs = _spline_inputs(z, model["n_raw"], names)
    zr = _rii_inputs(z, model["n_raw"], names)
    p = np.column_stack([
        np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0),
        model["logit"].predict_proba(z)[:, 1],
        model["spline"].predict_proba(zs)[:, 1],
        model["extra"].predict_proba(model["imp"].transform(z))[:, 1],
        np.mean([m.predict_proba(zr)[:, 1] for m in model["rii"]], axis=0),
    ])
    return np.clip(p @ np.asarray(model["w"]), 0.0, 1.0)
