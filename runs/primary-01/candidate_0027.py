"""Rapid-intensification probability: stacked logistic regression, seed-bagged
gradient boosting, and a random forest on SHIPS predictors plus engineered
RI-relevant features.

The logistic regression's C and the boosting length are chosen by out-of-fold Brier
score in the same cross-validation that produces the stacker's inputs.

Out-of-fold predictions of the three base models are combined by a logistic stacker on
their logits (which also recalibrates them), then base models are refit on all rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_GB_SEEDS = (0, 1, 2, 3, 4)
_GB_MAX_ITER = 800
_GB_DEFAULT_ITER = 400
_LR_CS = (0.003, 0.01, 0.03, 0.1, 0.3)
_LR_DEFAULT_C = 0.03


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
    extra = np.column_stack([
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


def _make_lr(C=_LR_DEFAULT_C):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=3000),
    )


def _make_gb(seed, n_iter=_GB_DEFAULT_ITER):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_rf():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


def _fit_gb(X, y, n_iter=_GB_DEFAULT_ITER):
    return [_make_gb(s, n_iter).fit(X, y) for s in _GB_SEEDS]


def _staged_gb(models, X):
    """Seed-averaged probabilities after every boosting iteration, shape (n_iter, n)."""
    return np.mean(
        [np.array([p[:, 1] for p in m.staged_predict_proba(X)]) for m in models], axis=0
    )


def _pred_gb(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(p_lr, p_gb, p_rf):
    return np.column_stack([_logit(p_lr), _logit(p_gb), _logit(p_rf)])


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    stacker = None
    lr_c = _LR_DEFAULT_C
    gb_iter = _GB_DEFAULT_ITER
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits >= 2:
        oof_lr = np.zeros((len(_LR_CS), len(y)))
        oof_gb = np.zeros((_GB_MAX_ITER, len(y)))
        oof_rf = np.zeros(len(y))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, te in skf.split(X, y):
            for k, C in enumerate(_LR_CS):
                oof_lr[k, te] = _make_lr(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            oof_gb[:, te] = _staged_gb(_fit_gb(X[tr], y[tr], _GB_MAX_ITER), X[te])
            oof_rf[te] = _make_rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        # Choose LR strength and boosting length by out-of-fold Brier score.
        k_lr = int(np.argmin(np.mean((oof_lr - y) ** 2, axis=1)))
        lr_c = _LR_CS[k_lr]
        gb_curve = np.mean((oof_gb - y) ** 2, axis=1)
        gb_iter = int(np.argmin(gb_curve)) + 1
        gb_iter = int(max(50, min(_GB_MAX_ITER, round(gb_iter * n_splits / (n_splits - 1)))))
        oof_lr = oof_lr[k_lr]
        oof_gb = oof_gb[int(np.argmin(gb_curve))]
        S = _stack_x(oof_lr, oof_gb, oof_rf)
        stacker = LogisticRegression(C=1.0, max_iter=1000).fit(S, y)
        # Fall back to a simple average if stacking doesn't beat it out of fold.
        avg = 0.5 * (oof_lr + oof_gb)
        if np.mean((stacker.predict_proba(S)[:, 1] - y) ** 2) > np.mean((avg - y) ** 2):
            stacker = None

    lr = _make_lr(lr_c).fit(X, y)
    gb = _fit_gb(X, y, gb_iter)
    rf = _make_rf().fit(X, y)
    return {"const": None, "lr": lr, "gb": gb, "rf": rf, "stacker": stacker}


def predict(model, x, feature_names):
    if model["const"] is not None:
        return np.full(len(x), model["const"])
    X = _features(x, feature_names)
    p_lr = model["lr"].predict_proba(X)[:, 1]
    p_gb = _pred_gb(model["gb"], X)
    p_rf = model["rf"].predict_proba(X)[:, 1]
    if model["stacker"] is not None:
        p = model["stacker"].predict_proba(_stack_x(p_lr, p_gb, p_rf))[:, 1]
    else:
        p = 0.5 * (p_lr + p_gb)
    return np.clip(p, 0.0, 1.0)
