"""Rapid-intensification probability: stacked logistic regression and seed-bagged
gradient boosting on SHIPS predictors plus engineered RI-relevant features.

Out-of-fold predictions of both base models are combined by a logistic stacker on
their logits (which also recalibrates them), then base models are refit on all rows.
The LR penalty and the number of boosting iterations are chosen by out-of-fold Brier
score on folds grouped by basin and week of year (a proxy for storm identity).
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
_LR_CS = (0.003, 0.01, 0.03, 0.1, 0.3)
_GB_CHECKPOINTS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 800)
_CKPT_INDEX = {n: i for i, n in enumerate(_GB_CHECKPOINTS)}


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


def _make_lr(C=0.03):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=3000),
    )


def _make_gb(seed, n_iter=400):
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


def _fit_gb(X, y, n_iter=400):
    return [_make_gb(s, n_iter).fit(X, y) for s in _GB_SEEDS]


def _pred_gb(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(p_lr, p_gb):
    return np.column_stack([_logit(p_lr), _logit(p_gb)])


def _groups(x, feature_names):
    """Coarse basin x week-of-year buckets standing in for storm identity, so that
    near-duplicate 6-hourly rows of one storm don't sit on both sides of a fold
    and reward overfitting when tuning on out-of-fold skill."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=-1.0)
    week = np.floor(np.nan_to_num(_col(x, names, "day_of_year"), nan=-7.0) / 7.0)
    _, g = np.unique(np.column_stack([basin, week]), axis=0, return_inverse=True)
    return np.asarray(g).reshape(-1)


def _splits(X, y, groups, n_splits):
    if len(np.unique(groups)) >= 3 * n_splits:
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        splits = list(skf.split(X, y, groups))
        if all(y[tr].min() != y[tr].max() and len(te) > 0 for tr, te in splits):
            return splits
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    return list(skf.split(X, y))


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    stacker = None
    lr_c = 0.03
    gb_iter = 400
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits >= 2:
        splits = _splits(X, y, _groups(fit_x, feature_names), n_splits)
        # Tune the LR penalty and the boosting length on grouped out-of-fold
        # Brier score instead of fixing them by hand.
        n_ckpt = len(_GB_CHECKPOINTS)
        oof_lr = np.zeros((len(_LR_CS), len(y)))
        oof_gb = np.zeros((n_ckpt, len(y)))
        for tr, te in splits:
            for i, C in enumerate(_LR_CS):
                oof_lr[i, te] = _make_lr(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            acc = np.zeros((n_ckpt, len(te)))
            for m in _fit_gb(X[tr], y[tr], _GB_CHECKPOINTS[-1]):
                for k, p in enumerate(m.staged_predict_proba(X[te])):
                    j = _CKPT_INDEX.get(k + 1)
                    if j is not None:
                        acc[j] = acc[j] + p[:, 1]
            oof_gb[:, te] = acc / len(_GB_SEEDS)
        i_lr = int(np.argmin([_brier(p, y) for p in oof_lr]))
        i_gb = int(np.argmin([_brier(p, y) for p in oof_gb]))
        lr_c = _LR_CS[i_lr]
        gb_iter = _GB_CHECKPOINTS[i_gb]
        o_lr, o_gb = oof_lr[i_lr], oof_gb[i_gb]
        S = _stack_x(o_lr, o_gb)
        stacker = LogisticRegression(C=1.0, max_iter=1000).fit(S, y)
        # Fall back to a simple average if stacking doesn't beat it out of fold.
        if _brier(stacker.predict_proba(S)[:, 1], y) > _brier(0.5 * (o_lr + o_gb), y):
            stacker = None

    lr = _make_lr(lr_c).fit(X, y)
    gb = _fit_gb(X, y, gb_iter)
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
