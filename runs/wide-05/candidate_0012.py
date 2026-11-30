"""Rapid-intensification probability: blend of a regularized LightGBM, a
spline-additive logistic regression (GAM) on SHIPS-RII-style physical
predictors, and a random forest.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, deep shear, low-level humidity, ocean heat content,
upper divergence, and IR convective structure. Boosting rounds are chosen by
stratified cross-validation inside `fit`, then a final model is refit.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer


def _col(x, names, name):
    idx = {n: i for i, n in enumerate(names)}
    if name in idx:
        return x[:, idx[name]].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineer(x, names):
    c = lambda n: _col(x, names, n)
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    extra = {
        "dv12": v0 - v12,
        "dv6": v0 - v6,
        "pot": vmpi - v0,
        "pot_ratio": v0 / np.where(vmpi > 1, vmpi, np.nan),
        "shdc": c("SHDC_h+000") / 10.0,
        "shrd": c("SHRD_h+000") / 10.0,
        "rhlo": c("RHLO_h+000"),
        "rhmd": c("RHMD_h+000"),
        "ohc": c("NOHC_h+000"),
        "d200": c("D200_h+000"),
        "ir_sd": c("IRM1_p03") / 10.0,
        "ir_cold": c("IRM1_p09"),
        "ir_cold3": c("IRM3_p09"),
        "ir_trend": c("IRM1_p09") - c("IRM3_p09"),
        "ir_mean": c("IRM1_p02") / 10.0,
        "sst": c("NSST_h+000") / 10.0,
        "land": c("distance_to_land_km"),
        "lat": c("init_lat"),
        "v0": v0,
    }
    keys = list(extra)
    eng = np.column_stack([extra[k] for k in keys])
    return eng, keys


def _full(x, names):
    eng, _ = _engineer(x, names)
    return np.hstack([np.asarray(x, dtype=np.float64), eng])


_LIN_KEYS = ["dv12", "pot", "shdc", "rhlo", "ohc", "d200", "ir_sd",
             "ir_cold", "ir_trend", "land", "v0", "sst", "lat"]

# Predictors whose RI response is strongly non-monotone or saturating (e.g.
# RI peaks for moderate initial intensity, shear acts as a threshold); these
# get a cubic-spline expansion so the logistic part becomes an additive GAM.
_SPLINE_KEYS = ["v0", "dv12", "pot", "shdc", "rhlo", "ohc", "ir_cold", "land"]
_C_GRID = (0.03, 0.1, 0.3)

_LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=12,
    max_depth=5,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=5.0,
    min_split_gain=0.0,
    verbose=-1,
    n_jobs=4,
)


def _lin_matrix(x, names, stats):
    eng, keys = _engineer(x, names)
    sel = np.column_stack([eng[:, keys.index(k)] for k in _LIN_KEYS])
    med, mu, sd = stats
    sel = np.where(np.isfinite(sel), sel, med)
    sel = np.clip((sel - mu) / sd, -5, 5)
    return sel


def _gam_matrix(z, spl):
    cols = [_LIN_KEYS.index(k) for k in _SPLINE_KEYS]
    return np.hstack([z, spl.transform(z[:, cols])])


def _fit_gam(z, y, n_splits):
    """Spline-expanded logistic regression, ridge strength chosen by CV Brier."""
    cols = [_LIN_KEYS.index(k) for k in _SPLINE_KEYS]
    spl = SplineTransformer(n_knots=5, degree=3, knots="quantile",
                            extrapolation="constant", include_bias=False)
    spl.fit(z[:, cols])
    g = _gam_matrix(z, spl)
    best_c = 0.1
    if n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)
        scores = []
        for c in _C_GRID:
            err = 0.0
            for tr, va in skf.split(g, y):
                m = LogisticRegression(C=c, max_iter=5000).fit(g[tr], y[tr])
                err += np.sum((m.predict_proba(g[va])[:, 1] - y[va]) ** 2)
            scores.append(err)
        best_c = _C_GRID[int(np.argmin(scores))]
    lr = LogisticRegression(C=best_c, max_iter=5000).fit(g, y)
    return lr, spl


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    xf = _full(fit_x, names)

    # Linear part.
    eng, keys = _engineer(fit_x, names)
    sel = np.column_stack([eng[:, keys.index(k)] for k in _LIN_KEYS])
    med = np.nanmedian(sel, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(sel), sel, med)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    stats = (med, mu, sd)

    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos // 10)) if n_pos >= 20 else 0
    lr, spl = _fit_gam(_lin_matrix(fit_x, names, stats), y, n_splits)

    # Boosting: choose rounds by CV.
    best_iters = []
    if n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, va in skf.split(xf, y):
            m = lgb.LGBMClassifier(n_estimators=3000, random_state=0, **_LGB_PARAMS)
            m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
            best_iters.append(m.best_iteration_ or 100)
    n_rounds = int(np.clip(np.mean(best_iters) * 1.1, 50, 3000)) if best_iters else 200

    boosters = []
    for seed in range(3):
        m = lgb.LGBMClassifier(n_estimators=n_rounds, random_state=seed, **_LGB_PARAMS)
        m.fit(xf, y)
        boosters.append(m)

    # Random forest: a bagged, averaging member whose leaf-frequency
    # probabilities are shrunk toward local base rates, adding diversity and
    # damping the variance of the boosted trees on rare RI positives.
    rf_med = np.nanmedian(xf, axis=0)
    rf_med = np.where(np.isfinite(rf_med), rf_med, 0.0)
    xr = np.where(np.isfinite(xf), xf, rf_med)
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=15,
                                max_features=0.3, max_samples=0.7,
                                n_jobs=2, random_state=0).fit(xr, y)

    return {"lr": lr, "spl": spl, "stats": stats, "gbm": boosters,
            "rf": rf, "rf_med": rf_med, "w": (0.5, 0.3, 0.2)}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    z = _lin_matrix(x, names, model["stats"])
    p_lin = model["lr"].predict_proba(_gam_matrix(z, model["spl"]))[:, 1]
    xf = _full(x, names)
    p_gbm = np.mean([m.predict_proba(xf)[:, 1] for m in model["gbm"]], axis=0)
    xr = np.where(np.isfinite(xf), xf, model["rf_med"])
    p_rf = model["rf"].predict_proba(xr)[:, 1]
    w_gbm, w_lin, w_rf = model["w"]
    p = w_gbm * p_gbm + w_lin * p_lin + w_rf * p_rf
    return np.clip(p, 0.0, 1.0)
