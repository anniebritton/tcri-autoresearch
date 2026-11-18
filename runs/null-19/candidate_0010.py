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
    pot = vmpi - v0
    extra = np.column_stack([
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


# Signs for the derived columns, in the order of `extra` in _features: more
# potential, recent intensification, moisture, ocean heat, cold cloud and upper
# divergence favour RI; stronger shear opposes it; 0 leaves a column unconstrained.
# Raw duplicates of constrained quantities are constrained too, so trees cannot route
# around a sign through an unconstrained copy; a cold, symmetric inner core favours RI.
_EXTRA_SIGNS = [1, 1, 1, 1, 0, -1, -1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0]
_RAW_SIGNS = {
    "SHDC_h+000": -1,
    "SHRD_h+000": -1,
    "SHRG_h+000": -1,
    "RHLO_h+000": 1,
    "RHMD_h+000": 1,
    "NOHC_h+000": 1,
    "D200_h+000": 1,
    "IRM1_p09": 1,
    "SHGC_h+000": -1,
    "SHRS_h+000": -1,
    "VMPI_h+000": 1,
    "RHHI_h+000": 1,
    "PW21_h+000": 1,
    "IRM1_p02": -1,
    "IRM1_p03": -1,
    "IRM1_p08": 1,
    "IRM1_p10": 1,
    "IRM1_p11": 1,
}


def _monotonic_cst(feature_names, n_cols):
    """Monotone constraints keep the trees physically consistent and reduce variance."""
    names = list(feature_names)
    cst = np.zeros(n_cols, dtype=int)
    cst[len(names):len(names) + len(_EXTRA_SIGNS)] = _EXTRA_SIGNS
    for name, sign in _RAW_SIGNS.items():
        if name in names:
            cst[names.index(name)] = sign
    return cst


def _make_gbm(seed, monotonic_cst):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        monotonic_cst=monotonic_cst,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        scoring="loss",
        random_state=seed,
    )


def _fit_linear(full, key, y):
    clean = lambda a: np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)
    lin_full = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=0.02, max_iter=3000),
    ).fit(clean(full), y)
    lin_key = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=3000),
    ).fit(clean(key), y)
    return lin_full, lin_key


def _components(gbms, lin_full, lin_key, full, key):
    clean = lambda a: np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return np.column_stack([
        np.mean([g.predict_proba(full)[:, 1] for g in gbms], axis=0),
        lin_full.predict_proba(clean(full))[:, 1],
        lin_key.predict_proba(clean(key))[:, 1],
    ])


_PRIOR_WEIGHTS = np.array([0.5, 0.3, 0.2])


def _choose_weights(full, key, y, cst, n_folds=5):
    """Blend weights by Brier score on out-of-fold predictions from contiguous blocks.

    Contiguous blocks keep each storm's near-duplicate rows on one side of the split.
    The best simplex weights are shrunk halfway toward the prior blend for stability.
    """
    n = len(y)
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    oof = np.full((n, 3), np.nan)
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        tr = np.r_[0:lo, hi:n]
        if hi <= lo or y[tr].min() == y[tr].max():
            return _PRIOR_WEIGHTS
        gbms = [_make_gbm(100 + 10 * k + s, cst).fit(full[tr], y[tr]) for s in range(2)]
        lf, lk = _fit_linear(full[tr], key[tr], y[tr])
        oof[lo:hi] = _components(gbms, lf, lk, full[lo:hi], key[lo:hi])
    best, best_loss = _PRIOR_WEIGHTS, np.inf
    grid = np.arange(0, 21) / 20.0
    for a in grid:
        for b in grid:
            if a + b > 1.0 + 1e-9:
                continue
            w = np.array([a, b, max(0.0, 1.0 - a - b)])
            loss = np.mean((oof @ w - y) ** 2)
            if loss < best_loss:
                best, best_loss = w, loss
    return 0.5 * best + 0.5 * _PRIOR_WEIGHTS


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full = _features(fit_x, feature_names)
    key = _key_features(fit_x, feature_names)
    cst = _monotonic_cst(feature_names, full.shape[1])

    weights = _choose_weights(full, key, y, cst)
    gbms = [_make_gbm(seed, cst).fit(full, y) for seed in range(5)]
    lin_full, lin_key = _fit_linear(full, key, y)

    return {"gbms": gbms, "lin_full": lin_full, "lin_key": lin_key, "weights": weights}


def predict(model, x, feature_names):
    full = _features(x, feature_names)
    key = _key_features(x, feature_names)
    comps = _components(model["gbms"], model["lin_full"], model["lin_key"], full, key)
    p = comps @ model["weights"]
    return np.clip(p, 0.0, 1.0)
