"""Rapid-intensification probability: CV-tuned blend of gradient boosting and logistic regression.

Raw SHIPS-style predictors are augmented with physically motivated features used by the
SHIPS-RII (recent intensity change, intensification potential MPI - Vmax, shear, moisture,
convective structure). A histogram gradient-boosting model (native NaN handling) and an
L2 logistic regression on standardized, median-imputed inputs are blended. The logistic
member may also get cubic B-spline expansions of key predictors (intensity, MPI, shear,
moisture, ocean heat, land proximity, IR structure, recent intensity change), so it can
represent the strongly nonlinear RI climatology; CV decides whether these are used.

Consecutive rows come from the same storm and are strongly correlated, so the boosting
model's built-in early stopping on a random row split overstates skill and picks too many
trees. Instead, contiguous (storm-preserving) folds choose the boosting configuration and
tree count, the logistic-regression penalty and the blend weight by out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer

_GB_CONFIGS = [
    {"max_leaf_nodes": 7, "min_samples_leaf": 60, "l2_regularization": 2.0},
    {"max_leaf_nodes": 15, "min_samples_leaf": 40, "l2_regularization": 1.0},
    {"max_leaf_nodes": 31, "min_samples_leaf": 80, "l2_regularization": 3.0},
]
_GB_LR = 0.03
_GB_MAX_ITER = 800
_STRIDE = 10
_LR_CS = [0.01, 0.05, 0.2]
# (C, use_splines) grid for the logistic member; splines let it bend on key predictors.
_LR_GRID = [(c, False) for c in _LR_CS] + [(c, True) for c in _LR_CS]
# Names of physically key predictors whose effect on RI is strongly nonlinear
# (e.g. RI is most likely at moderate intensity and falls off sharply with shear).
_SPLINE_COLS = [
    "init_intensity_kt", "VMPI_h+000", "SHDC_h+000", "SHRD_h+000", "RHMD_h+000",
    "RHLO_h+000", "NOHC_h+000", "distance_to_land_km", "TLAT_h+000", "IRM1_p05",
    "IRM1_p15", "IRM1_p09", "D200_h+000", "PW19_h+000",
]
# Engineered columns (offset past the raw ones) also expanded: dv12, dv6, potential.
_SPLINE_EXTRA = [0, 1, 2]
_WEIGHTS = np.linspace(0.0, 1.0, 11)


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
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    ohc = _col(x, names, "NOHC_h+000")
    d200 = _col(x, names, "D200_h+000")
    tlat = _col(x, names, "TLAT_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v12,
        v0 - v6,
        pot,
        np.log1p(np.clip(pot, 0, None)),
        shrd * v0 / 100.0,
        pot * np.exp(-shdc / 20.0),
        rhlo * np.clip(pot, 0, None) / 100.0,
        ir_cold - ir_cold3,
        ir_sd,
        np.log1p(np.clip(ohc, 0, None)),
        d200 / 10.0,
        np.abs(tlat),
        (v0 >= 35) & (v0 <= 100),
        np.log1p(np.clip(land, 0, None)),
        pot / np.where(np.abs(vmpi) > 1, vmpi, np.nan),
    ]).astype(np.float64)
    return np.hstack([x, extra])


def _spline_idx(feature_names):
    names = list(feature_names)
    idx = [names.index(c) for c in _SPLINE_COLS if c in names]
    return idx + [len(names) + k for k in _SPLINE_EXTRA]


def _prep(f, spline_idx=None):
    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fi = np.where(np.isnan(f), med, f)
    lo = np.percentile(fi, 1, axis=0)
    hi = np.percentile(fi, 99, axis=0)
    fi = np.clip(fi, lo, hi)
    mu = fi.mean(axis=0)
    sd = fi.std(axis=0)
    ok_sd = sd > 1e-9
    sd = np.where(ok_sd, sd, 1.0)
    prep = {"med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "spl": None, "sidx": []}
    if spline_idx:
        sidx = [i for i in spline_idx if ok_sd[i] and hi[i] > lo[i]]
        if sidx:
            z = (fi[:, sidx] - mu[sidx]) / sd[sidx]
            prep["spl"] = SplineTransformer(n_knots=5, degree=3, knots="uniform",
                                            extrapolation="constant").fit(z)
            prep["sidx"] = sidx
    return prep


def _design(prep, f, splines=False):
    fi = np.where(np.isnan(f), prep["med"], f)
    fi = np.clip(fi, prep["lo"], prep["hi"])
    z = (fi - prep["mu"]) / prep["sd"]
    if splines and prep["spl"] is not None:
        b = prep["spl"].transform(z[:, prep["sidx"]])
        z = np.hstack([z, b])
    return z


def _make_gb(cfg, max_iter):
    return HistGradientBoostingClassifier(
        learning_rate=_GB_LR,
        max_iter=max_iter,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
        **cfg,
    )


def _tune(f, y, sidx):
    """Pick GB config / tree count, LR penalty and blend weight on contiguous folds."""
    n = len(y)
    n_keep = _GB_MAX_ITER // _STRIDE
    oof_gb = np.full((len(_GB_CONFIGS), n_keep, n), np.nan)
    oof_lr = np.full((len(_LR_GRID), n), np.nan)
    ok = np.zeros(n, dtype=bool)
    for tr, te in KFold(n_splits=5, shuffle=False).split(f):
        if y[tr].min() == y[tr].max():
            continue
        prep = _prep(f[tr], sidx)
        for j, (c, spl) in enumerate(_LR_GRID):
            xtr, xte = _design(prep, f[tr], spl), _design(prep, f[te], spl)
            lr = LogisticRegression(C=c, max_iter=5000).fit(xtr, y[tr])
            oof_lr[j, te] = lr.predict_proba(xte)[:, 1]
        for i, cfg in enumerate(_GB_CONFIGS):
            gb = _make_gb(cfg, _GB_MAX_ITER).fit(f[tr], y[tr])
            for k, p in enumerate(gb.staged_predict_proba(f[te])):
                if (k + 1) % _STRIDE == 0:
                    oof_gb[i, k // _STRIDE, te] = p[:, 1]
        ok[te] = True
    if ok.sum() < 100:
        return None
    yo = y[ok]
    gb_brier = np.mean((oof_gb[:, :, ok] - yo) ** 2, axis=2)
    i, k = np.unravel_index(np.argmin(gb_brier), gb_brier.shape)
    lr_brier = np.mean((oof_lr[:, ok] - yo) ** 2, axis=1)
    j = int(np.argmin(lr_brier))
    pg, pl = oof_gb[i, k, ok], oof_lr[j, ok]
    wb = [np.mean((w * pg + (1 - w) * pl - yo) ** 2) for w in _WEIGHTS]
    w = float(_WEIGHTS[int(np.argmin(wb))])
    # Slightly more trees for the full fit, which has 25% more data than each fold.
    n_iter = int(min(_GB_MAX_ITER, round((k + 1) * _STRIDE * 1.1)))
    c, spl = _LR_GRID[j]
    return {"cfg": _GB_CONFIGS[i], "n_iter": max(n_iter, 20), "C": c, "spl": spl, "w": w}


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    sidx = _spline_idx(feature_names)
    best = _tune(f, y, sidx)
    if best is None:
        best = {"cfg": _GB_CONFIGS[1], "n_iter": 200, "C": 0.05, "spl": False, "w": 0.5}

    prep = _prep(f, sidx)
    lr = LogisticRegression(C=best["C"], max_iter=5000).fit(_design(prep, f, best["spl"]), y)
    gb = _make_gb(best["cfg"], best["n_iter"]).fit(f, y)
    return {"prep": prep, "lr": lr, "gb": gb, "w": best["w"], "spl": best["spl"]}


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p_lr = model["lr"].predict_proba(_design(model["prep"], f, model["spl"]))[:, 1]
    p_gb = model["gb"].predict_proba(f)[:, 1]
    w = model["w"]
    p = w * p_gb + (1 - w) * p_lr
    return np.clip(p, 0.0, 1.0)
