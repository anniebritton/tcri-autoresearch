"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Raw SHIPS-style predictors are augmented with physically motivated features used by the
SHIPS-RII (recent intensity change, intensification potential MPI - Vmax, shear, moisture,
convective structure). A histogram gradient-boosting model (native NaN handling) and an
L2 logistic regression on standardized, median-imputed inputs are combined by a stacking
logistic regression on their logits, fit to out-of-fold predictions (contiguous folds, so
rows from the same storm tend to stay together), which learns blend weights and calibration.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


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
    ]).astype(np.float64)
    return np.hstack([x, extra])


def _make_gb():
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=0,
    )


def _fit_base(f, y):
    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fi = np.where(np.isnan(f), med, f)
    lo = np.percentile(fi, 1, axis=0)
    hi = np.percentile(fi, 99, axis=0)
    fi = np.clip(fi, lo, hi)
    mu = fi.mean(axis=0)
    sd = fi.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    lr = LogisticRegression(C=0.05, max_iter=5000)
    lr.fit((fi - mu) / sd, y)
    gb = _make_gb()
    gb.fit(f, y)
    return {"med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "lr": lr, "gb": gb}


def _base_logits(base, f):
    fi = np.where(np.isnan(f), base["med"], f)
    fi = np.clip(fi, base["lo"], base["hi"])
    p_lr = base["lr"].predict_proba((fi - base["mu"]) / base["sd"])[:, 1]
    p_gb = base["gb"].predict_proba(f)[:, 1]
    p = np.clip(np.column_stack([p_lr, p_gb]), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    oof = np.zeros((len(y), 2))
    ok = np.zeros(len(y), dtype=bool)
    for tr, te in KFold(n_splits=5, shuffle=False).split(f):
        if y[tr].min() == y[tr].max():
            continue
        oof[te] = _base_logits(_fit_base(f[tr], y[tr]), f[te])
        ok[te] = True

    stack = None
    if ok.sum() > 50 and y[ok].min() != y[ok].max():
        stack = LogisticRegression(C=1.0, max_iter=1000)
        stack.fit(oof[ok], y[ok])
        if np.any(stack.coef_ < 0):
            stack = None
    return {"base": _fit_base(f, y), "stack": stack}


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    z = _base_logits(model["base"], f)
    if model["stack"] is None:
        p = 0.5 * (1 / (1 + np.exp(-z[:, 0]))) + 0.5 * (1 / (1 + np.exp(-z[:, 1])))
    else:
        p = model["stack"].predict_proba(z)[:, 1]
    return np.clip(p, 0.0, 1.0)
