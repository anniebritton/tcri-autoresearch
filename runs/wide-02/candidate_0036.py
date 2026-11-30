"""Seed-bagged regularized LightGBM blended with an L2 logistic regression on raw
plus SHIPS-RII-style engineered predictors (recent intensity change, potential
intensification, shear, moisture, inner-core convection, ocean heat, land).
GBM tree count, LR penalty and blend weight are chosen by out-of-fold Brier score at fit time,
shrunk toward fixed defaults. The blended probability is then recalibrated with a
Platt or beta calibration map, fitted to out-of-fold blends, with the form and
its shrinkage toward the identity chosen by cross-fitting on those blends. Logistic-regression inputs are winsorized at their
fit-time 1st/99th percentiles so heavy-tailed predictors cannot dominate.
The logistic member may instead use additive cubic-spline expansions of those
inputs when that wins on out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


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
        # SHIPS-RII TPW predictors: % of the upshear 0-500 km area with TPW
        # < 45 mm, and the 0-500 km mean TPW (PW08 is an outer-annulus s.d.).
        _col(x, names, "PW19_h+000"),
        _col(x, names, "PW21_h+000") / 10.0,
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


def _storm_groups(x, feature_names):
    """Approximate storm ids for grouped CV by chaining forecasts of one track.

    Row b continues row a if they share a basin, lie within a day and 4 deg of
    each other, and b's 6 h (or 12 h) prior intensity equals a's initial
    intensity, so one storm's near-duplicate forecasts stay in one fold.
    """
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    bas = _col(x, names, "basin_is_al")
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ok = np.isfinite(doy) & np.isfinite(lat) & np.isfinite(lon) & np.isfinite(v0)
    idx = np.where(ok)[0]
    idx = idx[np.argsort(doy[idx], kind="stable")]
    d = doy[idx]
    for k, b in enumerate(idx):
        lo = np.searchsorted(d, d[k] - 1.0, side="left")
        a = idx[lo:k + 1]
        a = a[a != b]
        if len(a) == 0:
            continue
        near = (np.abs(lat[a] - lat[b]) <= 4.0) & (np.abs(lon[a] - lon[b]) <= 4.0)
        same = (bas[a] == bas[b]) | ~np.isfinite(bas[a]) | ~np.isfinite(bas[b])
        match = (np.abs(v6[b] - v0[a]) < 0.5) | (np.abs(v12[b] - v0[a]) < 0.5)
        for j in a[near & same & match]:
            ri, rj = find(int(j)), find(int(b))
            if ri != rj:
                parent[ri] = rj
    return np.array([find(i) for i in range(n)])


def _folds(z, y, groups, seed):
    """Storm-grouped stratified 5-fold split; plain stratified if grouping fails."""
    _, counts = np.unique(groups, return_counts=True)
    if len(counts) >= 50 and counts.max() <= 0.1 * len(y):
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(sgk.split(z, y, groups))
        if all(0 < y[te].sum() < len(te) for _, te in folds):
            return folds
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(skf.split(z, y))


_N_EXTRA = 25
_KEY = list(range(-_N_EXTRA, 0))
_SEEDS = (0, 1, 2)


_N_TREES = 500
_N_REPEATS = 2
_TREE_GRID = (200, 300, 400, 500, 650, 800, 1000, 1300)
_C_GRID = (0.03, 0.1, 0.3)
# (spline?, C) options for the logistic member; the spline variant is used
# only if its out-of-fold Brier beats the best linear one.
_LR_GRID = tuple((False, c) for c in _C_GRID) + ((True, 0.003), (True, 0.01), (True, 0.03))


def _gbm(seed, n_trees=_N_TREES):
    return lgb.LGBMClassifier(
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


def _lr(c=0.1, spline=False):
    steps = [_Winsor(1.0), SimpleImputer(strategy="median"), StandardScaler()]
    if spline:
        # Additive cubic splines with quantile knots let each SHIPS-RII-style
        # predictor bend (thresholds, saturation) while staying additive.
        steps += [
            SplineTransformer(n_knots=4, degree=3, knots="quantile",
                              extrapolation="constant"),
            StandardScaler(),
        ]
    steps.append(LogisticRegression(C=c, max_iter=3000))
    return make_pipeline(*steps)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(t):
    return 1.0 / (1.0 + np.exp(-t))


def _cal_feats(p):
    # ln p and -ln(1-p): a*logit+b is the Platt map; free weights on each
    # give beta calibration, which can fix the two tails separately.
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.column_stack([np.log(p), -np.log1p(-p)])


def _apply_cal(p, cal):
    f = _cal_feats(p)
    return _sigmoid(cal[0] * f[:, 0] + cal[1] * f[:, 1] + cal[2])


def _fit_cal(p, y, beta, lam):
    """Platt or beta map fitted to (p, y), shrunk by lam toward the identity."""
    f = _cal_feats(p)
    if not beta:
        f = f.sum(axis=1, keepdims=True)
    m = LogisticRegression(C=100.0, max_iter=2000).fit(f, y)
    co = m.coef_[0]
    c1, c2 = (co[0], co[1]) if beta else (co[0], co[0])
    b = float(m.intercept_[0])
    return (lam * c1 + (1 - lam), lam * c2 + (1 - lam), lam * b)


_CAL_OPTS = tuple((bt, lam) for bt in (False, True) for lam in (0.25, 0.5, 0.75, 1.0))


def _choose_cal(pb, y, groups):
    """Pick calibration form and shrinkage by cross-fitting on the OOF blend."""
    err = np.zeros(len(_CAL_OPTS) + 1)
    for rep in range(2):
        for tr, te in _folds(pb.reshape(-1, 1), y, groups, 10 + rep):
            err[0] += np.sum((pb[te] - y[te]) ** 2)
            for i, (bt, lam) in enumerate(_CAL_OPTS):
                cal = _fit_cal(pb[tr], y[tr], bt, lam)
                err[i + 1] += np.sum((_apply_cal(pb[te], cal) - y[te]) ** 2)
    k = int(np.argmin(err))
    if k == 0:
        return (1.0, 1.0, 0.0)
    bt, lam = _CAL_OPTS[k - 1]
    return _fit_cal(pb, y, bt, lam)


def _fit_all(z, y, seeds, n_trees=_N_TREES, c=0.1, spline=False):
    gbms = [_gbm(s, n_trees).fit(z, y) for s in seeds]
    lr = _lr(c, spline).fit(z[:, _KEY], y)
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
    w, n_trees, c, spline = 0.6, _N_TREES, 0.1, False
    cal_ab = (1.0, 1.0, 0.0)
    try:
        n = len(y)
        oof_g = np.zeros((len(_TREE_GRID), n))
        oof_l = np.zeros((len(_LR_GRID), n))
        # Two repeats of storm-grouped 5-fold CV (different splits and GBM
        # seeds), averaged, so the selections below rest on less noisy
        # out-of-fold estimates that are not inflated by same-storm leakage.
        groups = _storm_groups(fit_x, feature_names)
        for rep in range(_N_REPEATS):
            for tr, te in _folds(z, y, groups, rep):
                g = _gbm(rep, max(_TREE_GRID)).fit(z[tr], y[tr])
                for i, k in enumerate(_TREE_GRID):
                    oof_g[i, te] += g.predict_proba(z[te], num_iteration=k)[:, 1] / _N_REPEATS
                for j, (sp, cc) in enumerate(_LR_GRID):
                    lr = _lr(cc, sp).fit(z[tr][:, _KEY], y[tr])
                    oof_l[j, te] += lr.predict_proba(z[te][:, _KEY])[:, 1] / _N_REPEATS
        bi = int(np.argmin(np.mean((oof_g - y) ** 2, axis=1)))
        bj = int(np.argmin(np.mean((oof_l - y) ** 2, axis=1)))
        n_trees = int(round(np.sqrt(_TREE_GRID[bi] * _N_TREES)))
        spline, cj = _LR_GRID[bj]
        c = float(np.sqrt(cj * (0.01 if spline else 0.1)))
        pg = oof_g[_TREE_GRID.index(min(_TREE_GRID, key=lambda k: abs(k - n_trees)))]
        pl = oof_l[bj]
        grid = np.linspace(0.0, 1.0, 21)
        scores = [np.mean((a * pg + (1 - a) * pl - y) ** 2) for a in grid]
        best = float(grid[int(np.argmin(scores))])
        w = 0.5 * best + 0.5 * 0.6
        pb = w * pg + (1 - w) * pl
        cal_ab = _choose_cal(pb, y, groups)
    except ValueError:
        pass

    gbms, lr = _fit_all(z, y, _SEEDS + (3, 4), n_trees, c, spline)
    return {"gbms": gbms, "lr": lr, "w": w, "cal": cal_ab}


def predict(model, x, feature_names):
    z = _engineer(x, feature_names)
    p_gbm, p_lr = _pred_all(model["gbms"], model["lr"], z)
    w = model["w"]
    p = w * p_gbm + (1.0 - w) * p_lr
    p = _apply_cal(p, model.get("cal", (1.0, 1.0, 0.0)))
    return np.clip(p, 0.0, 1.0)
