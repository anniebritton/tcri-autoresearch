"""Rapid-intensification probability: stacked logistic regression and seed-bagged
gradient boosting on SHIPS predictors plus engineered RI-relevant features.

Out-of-fold predictions of both base models are combined by a logistic stacker on
their logits (which also recalibrates them), then base models are refit on all rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_GB_SEEDS = (0, 1, 2, 3, 4)


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    c = lambda n: _col(x, names, n)
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12_fill = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    shdc = c("SHDC_h+000") / 10.0
    rhmd = c("RHMD_h+000")
    ohc = np.where(np.isnan(c("NOHC_h+000")), c("COHC_h+000"), c("NOHC_h+000"))
    doy = c("day_of_year")
    ang = 2.0 * np.pi * doy / 365.25
    ir_trend = [c("IRM1_p%02d" % k) - c("IRM3_p%02d" % k) for k in (2, 3, 8, 10, 16)]
    with np.errstate(divide="ignore", invalid="ignore"):
        pot_frac = pot / np.where(vmpi > 0, vmpi, np.nan)
    # Inner-core convective structure (SHIPS-RII style): cold-cloud coverage,
    # eye signal (warm core inside a cold ring), and TPW moisture/dry-air upshear.
    eye = c("IRM1_p12") - c("IRM1_p15")
    cold_cov = c("IRM1_p09")
    ir_sd = c("IRM1_p03") / 10.0
    pw_in = c("PW01_h+000") / 10.0
    pw_dry_up = c("PW19_h+000")
    extra = np.column_stack([
        eye,
        c("IRM1_p13") - c("IRM1_p16"),
        cold_cov * (1.0 - np.clip(ir_sd, 0, 30) / 30.0),
        cold_cov / (1.0 + shdc),
        pw_in / (1.0 + shdc),
        pw_dry_up * shdc / 10.0,
        (c("IRM1_p12") - c("IRM3_p12")),
        dv6,
        dv12_fill,
        pot,
        np.log1p(np.clip(pot, 0, None)),
        pot_frac,
        v0 ** 2 / 100.0,
        np.isnan(v12).astype(float),
        np.isnan(c("IRM1_p02")).astype(float),
        np.log1p(np.clip(shdc, 0, None)),
        np.clip(pot, 0, None) / (1.0 + shdc),
        rhmd / (1.0 + shdc),
        np.log1p(np.clip(ohc, 0, None)),
        np.log1p(np.clip(c("distance_to_land_km"), 0, None)),
        np.sin(ang),
        np.cos(ang),
        dv12_fill * np.clip(pot, 0, None) / 100.0,
    ] + ir_trend)
    return np.hstack([x, extra])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=3000),
    )


def _make_gb(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _fit_gb(X, y):
    return [_make_gb(s).fit(X, y) for s in _GB_SEEDS]


def _pred_gb(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(p_lr, p_gb):
    return np.column_stack([_logit(p_lr), _logit(p_gb)])


def _pseudo_storms(x, feature_names):
    """Coarse space-time buckets standing in for storm identity, so out-of-fold
    predictions are not inflated by near-duplicate rows of the same storm."""
    names = list(feature_names)
    c = lambda n: _col(np.asarray(x, dtype=np.float64), names, n)
    parts = [
        np.nan_to_num(c("basin_is_al"), nan=-1.0),
        np.floor(np.nan_to_num(c("day_of_year"), nan=-10.0) / 5.0),
        np.floor(np.nan_to_num(c("init_lat"), nan=-99.0) / 8.0),
        np.floor(np.nan_to_num(c("init_lon"), nan=-999.0) / 12.0),
    ]
    _, groups = np.unique(np.column_stack(parts), axis=0, return_inverse=True)
    return np.asarray(groups).reshape(-1)


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    stacker = None
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits >= 2:
        oof_lr = np.zeros(len(y))
        oof_gb = np.zeros(len(y))
        groups = _pseudo_storms(fit_x, feature_names)
        if len(np.unique(groups)) >= 4 * n_splits:
            skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
            splits = list(skf.split(X, y, groups))
        else:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
            splits = list(skf.split(X, y))
        if any(y[tr].min() == y[tr].max() for tr, _ in splits):
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
            splits = list(skf.split(X, y))
        for tr, te in splits:
            oof_lr[te] = _make_lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            oof_gb[te] = _pred_gb(_fit_gb(X[tr], y[tr]), X[te])
        S = _stack_x(oof_lr, oof_gb)
        stacker = LogisticRegression(C=1.0, max_iter=1000).fit(S, y)
        # Fall back to a simple average if stacking doesn't beat it out of fold.
        avg = 0.5 * (oof_lr + oof_gb)
        if np.mean((stacker.predict_proba(S)[:, 1] - y) ** 2) > np.mean((avg - y) ** 2):
            stacker = None

    lr = _make_lr().fit(X, y)
    gb = _fit_gb(X, y)
    return {"const": None, "lr": lr, "gb": gb, "stacker": stacker}


def predict(model, x, feature_names):
    if model["const"] is not None:
        return np.full(len(x), model["const"])
    X = _features(x, feature_names)
    p_lr = model["lr"].predict_proba(X)[:, 1]
    p_gb = _pred_gb(model["gb"], X)
    if model["stacker"] is not None:
        p = model["stacker"].predict_proba(_stack_x(p_lr, p_gb))[:, 1]
    else:
        p = 0.5 * (p_lr + p_gb)
    return np.clip(p, 0.0, 1.0)
