"""Rapid-intensification probability: CV-tuned blend of gradient boosting and logistic regression.

Raw SHIPS-style predictors are augmented with physically motivated features used by the
SHIPS-RII (recent intensity change, intensification potential MPI - Vmax, shear, moisture,
convective structure, relative intensity V0 / MPI, SST excess over 26 C, inner-core moisture,
mid-level moisture damped by shear, land proximity). A histogram gradient-boosting model (native NaN handling) and an
L2 logistic regression on standardized, median-imputed inputs are blended. The linear member is
either that full-feature regression or a compact SHIPS-RII-style spline-additive logistic model on a
dozen established predictors, whichever scores better out of fold.

Consecutive rows come from the same storm and are strongly correlated, so the boosting
model's built-in early stopping on a random row split overstates skill and picks too many
trees. Instead, contiguous (storm-preserving) folds choose the boosting configuration and
tree count, the linear member and its penalty, and the blend weight by out-of-fold Brier score.
The boosting grid includes shallow, heavily regularized trees suited to a rare, noisy target.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

_GB_CONFIGS = [
    {"max_depth": 2, "max_leaf_nodes": 4, "min_samples_leaf": 100, "l2_regularization": 5.0},
    {"max_leaf_nodes": 7, "min_samples_leaf": 150, "l2_regularization": 10.0},
    {"max_leaf_nodes": 7, "min_samples_leaf": 60, "l2_regularization": 2.0},
    {"max_leaf_nodes": 15, "min_samples_leaf": 40, "l2_regularization": 1.0},
    {"max_leaf_nodes": 31, "min_samples_leaf": 80, "l2_regularization": 3.0},
]
_GB_LR = 0.03
_GB_MAX_ITER = 800
_STRIDE = 10
_LR_CS = [0.01, 0.05, 0.2]
_RII_CS = [0.02, 0.1, 0.5]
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
    rhmd = _col(x, names, "RHMD_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    pw_in = _col(x, names, "PW01_h+000") / 10.0
    pw_out = _col(x, names, "PW05_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    basin = _col(x, names, "basin_is_al")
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
        v0 / np.where(vmpi > 1, vmpi, np.nan),
        sst - 26.0,
        pw_in - pw_out,
        rhmd * np.exp(-shdc / 20.0),
        np.log1p(np.clip(land, 0, None)),
        basin * pot,
    ]).astype(np.float64)
    return np.hstack([x, extra])


def _rii(x, feature_names):
    """Compact SHIPS-RII-style predictor set for a spline-additive logistic member."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    return np.column_stack([
        v0 - _col(x, names, "intensity_12h_before_kt"),
        vmpi - v0,
        v0,
        _col(x, names, "SHDC_h+000") / 10.0,
        _col(x, names, "SHRD_h+000") / 10.0,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        np.log1p(np.clip(ohc, 0, None)),
        _col(x, names, "D200_h+000") / 10.0,
        _col(x, names, "IRM1_p05") / 10.0,
        _col(x, names, "IRM1_p09"),
        _col(x, names, "PW01_h+000") / 10.0,
        np.abs(_col(x, names, "TLAT_h+000") / 10.0),
    ])


def _make_rii(c):
    return make_pipeline(
        SplineTransformer(n_knots=4, degree=2, knots="quantile", extrapolation="constant"),
        LogisticRegression(C=c, max_iter=5000),
    )


def _prep(f):
    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fi = np.where(np.isnan(f), med, f)
    lo = np.percentile(fi, 1, axis=0)
    hi = np.percentile(fi, 99, axis=0)
    fi = np.clip(fi, lo, hi)
    mu = fi.mean(axis=0)
    sd = fi.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return {"med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd}


def _design(prep, f):
    fi = np.where(np.isnan(f), prep["med"], f)
    fi = np.clip(fi, prep["lo"], prep["hi"])
    return (fi - prep["mu"]) / prep["sd"]


def _make_gb(cfg, max_iter):
    return HistGradientBoostingClassifier(
        learning_rate=_GB_LR,
        max_iter=max_iter,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
        **cfg,
    )


def _tune(f, r, y):
    """Pick GB config / tree count, LR penalty and blend weight on contiguous folds."""
    n = len(y)
    n_keep = _GB_MAX_ITER // _STRIDE
    oof_gb = np.full((len(_GB_CONFIGS), n_keep, n), np.nan)
    oof_lr = np.full((len(_LR_CS) + len(_RII_CS), n), np.nan)
    ok = np.zeros(n, dtype=bool)
    for tr, te in KFold(n_splits=5, shuffle=False).split(f):
        if y[tr].min() == y[tr].max():
            continue
        prep = _prep(f[tr])
        xtr, xte = _design(prep, f[tr]), _design(prep, f[te])
        for j, c in enumerate(_LR_CS):
            lr = LogisticRegression(C=c, max_iter=5000).fit(xtr, y[tr])
            oof_lr[j, te] = lr.predict_proba(xte)[:, 1]
        rprep = _prep(r[tr])
        rtr, rte = _design(rprep, r[tr]), _design(rprep, r[te])
        for j, c in enumerate(_RII_CS):
            m = _make_rii(c).fit(rtr, y[tr])
            oof_lr[len(_LR_CS) + j, te] = m.predict_proba(rte)[:, 1]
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
    return {"cfg": _GB_CONFIGS[i], "n_iter": max(n_iter, 20), "lin": j, "w": w}


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    r = _rii(fit_x, feature_names)
    best = _tune(f, r, y)
    if best is None:
        best = {"cfg": _GB_CONFIGS[3], "n_iter": 200, "lin": 1, "w": 0.5}

    j = best["lin"]
    use_rii = j >= len(_LR_CS)
    prep = _prep(r if use_rii else f)
    if use_rii:
        lr = _make_rii(_RII_CS[j - len(_LR_CS)]).fit(_design(prep, r), y)
    else:
        lr = LogisticRegression(C=_LR_CS[j], max_iter=5000).fit(_design(prep, f), y)
    gb = _make_gb(best["cfg"], best["n_iter"]).fit(f, y)
    return {"prep": prep, "lr": lr, "gb": gb, "w": best["w"], "rii": use_rii}


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    lin_x = _rii(x, feature_names) if model["rii"] else f
    p_lr = model["lr"].predict_proba(_design(model["prep"], lin_x))[:, 1]
    p_gb = model["gb"].predict_proba(f)[:, 1]
    w = model["w"]
    p = w * p_gb + (1 - w) * p_lr
    return np.clip(p, 0.0, 1.0)
