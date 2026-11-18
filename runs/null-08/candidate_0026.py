"""Rapid-intensification probability: CV-tuned blend of gradient boosting and logistic regression.

Raw SHIPS-style predictors are augmented with physically motivated features used by the
SHIPS-RII (recent intensity change, intensification potential MPI - Vmax, shear, moisture,
convective structure, relative intensity V0 / MPI, SST excess over 26 C, inner-core moisture,
mid-level moisture damped by shear, land proximity). A histogram gradient-boosting model (native NaN handling) and an
L2 logistic regression on standardized, median-imputed inputs are blended.

Consecutive rows come from the same storm and are strongly correlated, so the boosting
model's built-in early stopping on a random row split overstates skill and picks too many
trees. Instead, contiguous (storm-preserving) folds choose the boosting configuration and
tree count per boosting configuration and the logistic-regression penalty; non-negative least
squares on the out-of-fold predictions then weights all boosting configurations and the
logistic model, rather than keeping only the single best configuration. The boosting grid includes shallow, heavily regularized trees suited to a rare, noisy target.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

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


def _tune(f, y):
    """Pick per-config tree counts, LR penalty and stacking weights on contiguous folds."""
    n = len(y)
    n_keep = _GB_MAX_ITER // _STRIDE
    oof_gb = np.full((len(_GB_CONFIGS), n_keep, n), np.nan)
    oof_lr = np.full((len(_LR_CS), n), np.nan)
    ok = np.zeros(n, dtype=bool)
    for tr, te in KFold(n_splits=5, shuffle=False).split(f):
        if y[tr].min() == y[tr].max():
            continue
        prep = _prep(f[tr])
        xtr, xte = _design(prep, f[tr]), _design(prep, f[te])
        for j, c in enumerate(_LR_CS):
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
    ks = np.argmin(gb_brier, axis=1)
    lr_brier = np.mean((oof_lr[:, ok] - yo) ** 2, axis=1)
    j = int(np.argmin(lr_brier))
    # Stack every boosting config (at its own best tree count) and the logistic model with
    # non-negative weights; least squares on 0/1 outcomes is Brier-score minimisation.
    members = np.column_stack(
        [oof_gb[i, ks[i], ok] for i in range(len(_GB_CONFIGS))] + [oof_lr[j, ok]]
    )
    wts, _ = nnls(members, yo.astype(np.float64))
    if wts.sum() <= 0:
        wts = np.zeros(members.shape[1])
        wts[int(np.argmin(np.append(gb_brier.min(axis=1), lr_brier[j])))] = 1.0
    # Slightly more trees for the full fit, which has 25% more data than each fold.
    n_iters = [
        max(int(min(_GB_MAX_ITER, round((k + 1) * _STRIDE * 1.1))), 20) for k in ks
    ]
    return {"n_iters": n_iters, "C": _LR_CS[j], "wts": wts}


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    best = _tune(f, y)
    if best is None:
        wts = np.zeros(len(_GB_CONFIGS) + 1)
        wts[3], wts[-1] = 0.5, 0.5
        best = {"n_iters": [200] * len(_GB_CONFIGS), "C": 0.05, "wts": wts}

    prep = _prep(f)
    lr = LogisticRegression(C=best["C"], max_iter=5000).fit(_design(prep, f), y)
    gbs = [
        (wt, _make_gb(cfg, n).fit(f, y))
        for cfg, n, wt in zip(_GB_CONFIGS, best["n_iters"], best["wts"][:-1])
        if wt > 0
    ]
    return {"prep": prep, "lr": lr, "gbs": gbs, "w_lr": float(best["wts"][-1])}


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p = model["w_lr"] * model["lr"].predict_proba(_design(model["prep"], f))[:, 1]
    for wt, gb in model["gbs"]:
        p = p + wt * gb.predict_proba(f)[:, 1]
    return np.clip(p, 0.0, 1.0)
