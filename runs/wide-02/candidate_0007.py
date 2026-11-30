"""Seed-bagged regularized LightGBM blended with an L2 logistic regression on raw
plus SHIPS-RII-style engineered predictors (recent intensity change, potential
intensification, shear, moisture, inner-core convection, ocean heat, land).
GBM tree count, LR penalty and blend weight are chosen by out-of-fold Brier score at fit time,
shrunk toward fixed defaults. The blended probability is then recalibrated with a
Platt-style logistic map on its logit, fitted to out-of-fold blends and shrunk
halfway toward the identity. Logistic-regression inputs are winsorized at their
fit-time 1st/99th percentiles so heavy-tailed predictors cannot dominate.
The GBM uses SHIPS-RII-signed monotone constraints on shear, potential and recent
intensification, moisture, divergence and ocean heat when out-of-fold Brier allows.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _engineer(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    mpi = _col(x, names, "VMPI_h+000")
    pot = mpi - v0
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    extra = [
        # Raw columns used by the logistic model (kept in the tail block).
        _col(x, names, "init_lat"),
        _col(x, names, "basin_is_al"),
        np.log1p(np.clip(land, 0, None)),
        np.cos(2 * np.pi * (doy - 250.0) / 365.25),
        v0,
        _col(x, names, "PENC_h+000") / 10.0,
        _col(x, names, "SHRG_h+000") / 10.0,
        _col(x, names, "PW08_h+000") / 10.0,
        np.clip(pot, 0, None) ** 2 / 100.0,
        # Original SHIPS-RII-style block.
        v0 - v6,
        v0 - v12,
        pot,
        v0 / np.where(mpi > 0, mpi, np.nan),
        _col(x, names, "SHDC_h+000") / 10.0,
        _col(x, names, "SHRD_h+000") / 10.0,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        _col(x, names, "D200_h+000"),
        _col(x, names, "IRM1_p03") / 10.0,
        _col(x, names, "IRM1_p09"),
        _col(x, names, "NOHC_h+000"),
        _col(x, names, "DSST_h+000") / 10.0,
        _col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03"),
        _col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02"),
    ]
    return np.column_stack([x] + extra)


_N_EXTRA = 24
_KEY = list(range(-_N_EXTRA, 0))
_SEEDS = (0, 1, 2)


_N_TREES = 500
_TREE_GRID = (200, 300, 400, 500, 650, 800, 1000, 1300)
_C_GRID = (0.03, 0.1, 0.3)


# Physically signed predictors (SHIPS-RII): shear hurts, while potential
# intensification, recent intensification, moisture, upper divergence and
# ocean heat help.  Indices refer to the engineered extra block.
_MONO_RAW = {
    "SHDC_h+000": -1, "SHRD_h+000": -1, "SHRG_h+000": -1,
    "RHLO_h+000": 1, "RHMD_h+000": 1, "D200_h+000": 1, "NOHC_h+000": 1,
}
_MONO_EXTRA = {6: -1, 8: 1, 9: 1, 10: 1, 11: 1, 13: -1, 14: -1,
               15: 1, 16: 1, 17: 1, 20: 1}


def _mono(feature_names):
    names = list(feature_names)
    m = [_MONO_RAW.get(n, 0) for n in names] + [0] * _N_EXTRA
    for k, v in _MONO_EXTRA.items():
        m[len(names) + k] = v
    return m


def _gbm(seed, n_trees=_N_TREES, mono=None):
    extra = {}
    if mono is not None:
        extra = {"monotone_constraints": mono,
                 "monotone_constraints_method": "advanced"}
    return lgb.LGBMClassifier(
        **extra,
        n_estimators=n_trees,
        learning_rate=0.02,
        num_leaves=15,
        max_depth=5,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=5.0,
        verbose=-1,
        random_state=seed,
        n_jobs=4,
    )


class _Winsor(BaseEstimator, TransformerMixin):
    """Clip each column to its fit-time 1st..99th percentile range (NaN kept)."""

    def __init__(self, q=1.0):
        self.q = q

    def fit(self, x, y=None):
        x = np.asarray(x, dtype=np.float64)
        with np.errstate(all="ignore"):
            self.lo_ = np.nanpercentile(x, self.q, axis=0)
            self.hi_ = np.nanpercentile(x, 100.0 - self.q, axis=0)
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        lo = np.where(np.isfinite(self.lo_), self.lo_, -np.inf)
        hi = np.where(np.isfinite(self.hi_), self.hi_, np.inf)
        return np.clip(x, lo, hi)


def _lr(c=0.1):
    return make_pipeline(
        _Winsor(1.0),
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(t):
    return 1.0 / (1.0 + np.exp(-t))


def _fit_all(z, y, seeds, n_trees=_N_TREES, c=0.1, mono=None):
    gbms = [_gbm(s, n_trees, mono).fit(z, y) for s in seeds]
    lr = _lr(c).fit(z[:, _KEY], y)
    return gbms, lr


def _pred_all(gbms, lr, z):
    p_gbm = np.mean([g.predict_proba(z)[:, 1] for g in gbms], axis=0)
    p_lr = lr.predict_proba(z[:, _KEY])[:, 1]
    return p_gbm, p_lr


def fit(fit_x, fit_y, feature_names):
    z = _engineer(fit_x, feature_names)
    y = np.asarray(fit_y, dtype=np.float64).astype(int)

    # Out-of-fold predictions to pick the GBM tree count, the LR penalty and
    # the blend weight; each choice is shrunk toward the previous default.
    w, n_trees, c = 0.6, _N_TREES, 0.1
    cal_ab = (1.0, 0.0)
    mono = _mono(feature_names)
    use_mono = False
    try:
        n = len(y)
        oof_g = np.zeros((len(_TREE_GRID), n))
        oof_m = np.zeros((len(_TREE_GRID), n))
        oof_l = np.zeros((len(_C_GRID), n))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in skf.split(z, y):
            g = _gbm(0, max(_TREE_GRID)).fit(z[tr], y[tr])
            for i, k in enumerate(_TREE_GRID):
                oof_g[i, te] = g.predict_proba(z[te], num_iteration=k)[:, 1]
            gm = _gbm(0, max(_TREE_GRID), mono).fit(z[tr], y[tr])
            for i, k in enumerate(_TREE_GRID):
                oof_m[i, te] = gm.predict_proba(z[te], num_iteration=k)[:, 1]
            for j, cc in enumerate(_C_GRID):
                lr = _lr(cc).fit(z[tr][:, _KEY], y[tr])
                oof_l[j, te] = lr.predict_proba(z[te][:, _KEY])[:, 1]
        # Keep the monotone-constrained GBM unless it scores clearly worse.
        s_g = np.mean((oof_g - y) ** 2, axis=1)
        s_m = np.mean((oof_m - y) ** 2, axis=1)
        if s_m.min() <= s_g.min() * 1.002:
            use_mono, oof_g = True, oof_m
        bi = int(np.argmin(np.mean((oof_g - y) ** 2, axis=1)))
        bj = int(np.argmin(np.mean((oof_l - y) ** 2, axis=1)))
        n_trees = int(round(np.sqrt(_TREE_GRID[bi] * _N_TREES)))
        c = float(np.sqrt(_C_GRID[bj] * 0.1))
        pg = oof_g[_TREE_GRID.index(min(_TREE_GRID, key=lambda k: abs(k - n_trees)))]
        pl = oof_l[bj]
        grid = np.linspace(0.0, 1.0, 21)
        scores = [np.mean((a * pg + (1 - a) * pl - y) ** 2) for a in grid]
        best = float(grid[int(np.argmin(scores))])
        w = 0.5 * best + 0.5 * 0.6
        pb = w * pg + (1 - w) * pl
        lb = _logit(pb).reshape(-1, 1)
        cal = LogisticRegression(C=1.0, max_iter=1000).fit(lb, y)
        a_fit, b_fit = float(cal.coef_[0, 0]), float(cal.intercept_[0])
        a, b = 0.5 * a_fit + 0.5, 0.5 * b_fit
        p_cal = _sigmoid(a * lb[:, 0] + b)
        if np.mean((p_cal - y) ** 2) < np.mean((pb - y) ** 2):
            cal_ab = (a, b)
    except ValueError:
        pass

    gbms, lr = _fit_all(z, y, _SEEDS + (3, 4), n_trees, c,
                        mono if use_mono else None)
    return {"gbms": gbms, "lr": lr, "w": w, "cal": cal_ab}


def predict(model, x, feature_names):
    z = _engineer(x, feature_names)
    p_gbm, p_lr = _pred_all(model["gbms"], model["lr"], z)
    w = model["w"]
    p = w * p_gbm + (1.0 - w) * p_lr
    a, b = model.get("cal", (1.0, 0.0))
    p = _sigmoid(a * _logit(p) + b)
    return np.clip(p, 0.0, 1.0)
