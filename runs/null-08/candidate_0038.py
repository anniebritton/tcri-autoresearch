"""Rapid-intensification probability: CV-tuned blend of gradient boosting and logistic regression.

Raw SHIPS-style predictors are augmented with physically motivated features used by the
SHIPS-RII (recent intensity change, intensification potential MPI - Vmax, shear, moisture,
convective structure, relative intensity V0 / MPI, SST excess over 26 C, inner-core moisture,
mid-level moisture damped by shear, land proximity). A histogram gradient-boosting model (native NaN handling) and an
L2 logistic regression on standardized, median-imputed inputs are blended.

Consecutive rows come from the same storm and are strongly correlated, so the boosting
model's built-in early stopping on a random row split overstates skill and picks too many
trees. Instead, contiguous (storm-preserving) folds choose the boosting configuration and
tree count, the logistic-regression penalty and the blend weight by out-of-fold Brier score.
The boosting grid includes shallow, heavily regularized trees suited to a rare, noisy target.
To cut variance, the boosting member averages the top configurations (when that helps out of
fold) and bags each over random seeds; the blend is then Platt-recalibrated on out-of-fold
predictions when that lowers the out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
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
_WEIGHTS = np.linspace(0.0, 1.0, 11)
_TOP_CONFIGS = 3
_SEEDS = 3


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


def _make_gb(cfg, max_iter, seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=_GB_LR,
        max_iter=max_iter,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
        **cfg,
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _tune(f, y):
    """Pick GB configs / tree counts, LR penalty, blend weight and recalibration on contiguous folds."""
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
    # Best tree count per config; average the top configs if that beats the single best
    # out of fold (averaging damps the selection noise of a large grid on a rare target).
    best_k = np.argmin(gb_brier, axis=1)
    order = np.argsort(gb_brier[np.arange(len(_GB_CONFIGS)), best_k])
    members, pg, best_b = None, None, np.inf
    for m in range(1, _TOP_CONFIGS + 1):
        sel = [(int(i), int(best_k[i])) for i in order[:m]]
        p = np.mean([oof_gb[i, k, ok] for i, k in sel], axis=0)
        b = np.mean((p - yo) ** 2)
        if b < best_b:
            members, pg, best_b = sel, p, b
    lr_brier = np.mean((oof_lr[:, ok] - yo) ** 2, axis=1)
    j = int(np.argmin(lr_brier))
    pl = oof_lr[j, ok]
    wb = [np.mean((w * pg + (1 - w) * pl - yo) ** 2) for w in _WEIGHTS]
    w = float(_WEIGHTS[int(np.argmin(wb))])
    # Platt recalibration of the blend (two parameters fit on the out-of-fold blend).
    z = _logit(w * pg + (1 - w) * pl).reshape(-1, 1)
    cal = LogisticRegression(C=100.0, max_iter=1000).fit(z, yo)
    pc = cal.predict_proba(z)[:, 1]
    if np.mean((pc - yo) ** 2) >= min(wb):
        cal = None
    # Slightly more trees for the full fit, which has 25% more data than each fold.
    gbs = [
        (_GB_CONFIGS[i], max(int(min(_GB_MAX_ITER, round((k + 1) * _STRIDE * 1.1))), 20))
        for i, k in members
    ]
    return {"gbs": gbs, "C": _LR_CS[j], "w": w, "cal": cal}


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    best = _tune(f, y)
    if best is None:
        best = {"gbs": [(_GB_CONFIGS[3], 200)], "C": 0.05, "w": 0.5, "cal": None}

    prep = _prep(f)
    lr = LogisticRegression(C=best["C"], max_iter=5000).fit(_design(prep, f), y)
    # Seed-bag each selected configuration (max_features=0.5 makes trees seed-dependent).
    gbs = [
        _make_gb(cfg, n_iter, seed).fit(f, y)
        for cfg, n_iter in best["gbs"]
        for seed in range(_SEEDS)
    ]
    return {"prep": prep, "lr": lr, "gbs": gbs, "w": best["w"], "cal": best["cal"]}


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p_lr = model["lr"].predict_proba(_design(model["prep"], f))[:, 1]
    p_gb = np.mean([gb.predict_proba(f)[:, 1] for gb in model["gbs"]], axis=0)
    w = model["w"]
    p = w * p_gb + (1 - w) * p_lr
    if model["cal"] is not None:
        p = model["cal"].predict_proba(_logit(p).reshape(-1, 1))[:, 1]
    return np.clip(p, 0.0, 1.0)
