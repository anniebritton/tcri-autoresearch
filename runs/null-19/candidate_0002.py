"""Rapid-intensification probability: blend of regularized logistic regression and
gradient-boosted trees on SHIPS predictors plus physically motivated derived features
(intensification potential, recent intensity trend, shear, IR convection).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shear = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    irsd = _col(x, names, "IRM1_p05") / 10.0
    ircold = _col(x, names, "IRM1_p09")
    d200 = _col(x, names, "D200_h+000")
    irsd0 = _col(x, names, "IRM1_p03") / 10.0
    irmean = _col(x, names, "IRM1_p02") / 10.0
    pw = _col(x, names, "PW21_h+000") / 10.0
    pot = vmpi - v0
    extra = np.column_stack([
        irsd0,
        irmean,
        irmean - _col(x, names, "IRM3_p02") / 10.0,
        ircold - _col(x, names, "IRM3_p09"),
        pw,
        np.clip(pot, 0, None) * rhmd / 100.0 / (1.0 + shear),
        pot,
        np.clip(pot, 0, None) / np.maximum(vmpi, 1.0),
        v0 - v12,
        v0 - v6,
        v6 - v12,
        shear,
        np.log1p(np.clip(shear, 0, None)),
        pot / (1.0 + shear),
        rhlo,
        rhmd,
        ohc,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        irsd,
        ircold,
        d200,
        v0,
        (v0 < 35).astype(float),
        ((v0 >= 35) & (v0 < 90)).astype(float),
    ])
    return np.column_stack([x, extra])


def _key_features(x, feature_names):
    """Compact, physically chosen subset for the linear model."""
    f = _features(x, feature_names)
    n = len(list(feature_names))
    return f[:, n:]


def _make_gbm(seed, n_iter):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _pick_n_iter(full, y, max_iter=600):
    """Choose the boosting length on a contiguous tail block rather than a random
    split: rows from the same storm are adjacent, so a random holdout leaks and
    early stopping runs too long."""
    n = len(y)
    cut = int(n * 0.8)
    tr, va = slice(0, cut), slice(cut, n)
    if y[tr].min() == y[tr].max() or y[va].min() == y[va].max():
        return 150
    losses = np.zeros(max_iter)
    for seed in range(2):
        g = _make_gbm(seed, max_iter).fit(full[tr], y[tr])
        for i, p in enumerate(g.staged_predict_proba(full[va])):
            q = np.clip(p[:, 1], 1e-6, 1 - 1e-6)
            losses[i] += -np.mean(y[va] * np.log(q) + (1 - y[va]) * np.log(1 - q))
    best = int(np.argmin(losses)) + 1
    return int(np.clip(best / 0.8, 40, max_iter))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full = _features(fit_x, feature_names)
    key = _key_features(fit_x, feature_names)

    n_iter = _pick_n_iter(full, y)
    gbms = [_make_gbm(seed, n_iter).fit(full, y) for seed in range(5)]

    lin_full = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.02, max_iter=3000),
    )
    lin_full.fit(np.nan_to_num(full, nan=np.nan, posinf=np.nan, neginf=np.nan), y)

    lin_key = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=3000),
    )
    lin_key.fit(np.nan_to_num(key, nan=np.nan, posinf=np.nan, neginf=np.nan), y)

    return {"gbms": gbms, "lin_full": lin_full, "lin_key": lin_key}


def predict(model, x, feature_names):
    full = _features(x, feature_names)
    key = _key_features(x, feature_names)
    clean = lambda a: np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    p_lf = model["lin_full"].predict_proba(clean(full))[:, 1]
    p_lk = model["lin_key"].predict_proba(clean(key))[:, 1]
    p = 0.5 * p_gbm + 0.3 * p_lf + 0.2 * p_lk
    return np.clip(p, 0.0, 1.0)
