"""Rapid-intensification probability: blend of regularized logistic regression and
gradient boosting on SHIPS-style predictors plus physically motivated derived terms.

Boosting tree size, boosting iteration count, and the blend weight are all chosen
by out-of-fold Brier score on the fitting data.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    d200 = _col(x, names, "D200_h+000")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")

    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v12,
        v0 - v6,
        pot,
        pot / np.maximum(vmpi, 1.0),
        v0 ** 2 / 100.0,
        np.log1p(np.maximum(shdc, 0.0)),
        shdc * v0 / 100.0,
        shrd,
        (rhlo + rhmd) / 2.0,
        np.log1p(np.maximum(ohc, 0.0)),
        sst,
        ir_sd,
        ir_cold,
        d200,
        np.log1p(np.maximum(land, 0.0)),
        np.abs(lat),
        np.minimum(pot, 120.0) * np.exp(-np.maximum(shdc, 0.0) / 15.0),
    ])
    out = np.column_stack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _linear():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=3000),
    )


_CONFIGS = (4, 8, 16)
_MAX_ITER = 600


def _boost(seed, leaves=8, iters=300):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=iters,
        max_leaf_nodes=leaves,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _boost_ensemble(f, y, leaves=8, iters=300):
    return [_boost(s, leaves, iters).fit(f, y) for s in range(5)]


def _boost_predict(models, f):
    return np.mean([m.predict_proba(f)[:, 1] for m in models], axis=0)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    base = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    if y.min() == y.max() or min(np.bincount(y, minlength=2)) < 10:
        return {"base": base, "lin": None, "gb": None, "w": 0.0}

    weight, leaves, iters = 0.5, 8, 300
    folds = int(min(5, np.bincount(y).min()))
    if folds >= 3:
        p_lin = np.zeros(len(y))
        # Out-of-fold probabilities for every boosting size and iteration count.
        staged = np.zeros((len(_CONFIGS), _MAX_ITER, len(y)))
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
        for tr, te in cv.split(f, y):
            p_lin[te] = _linear().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
            for k, nl in enumerate(_CONFIGS):
                m = _boost(0, nl, _MAX_ITER).fit(f[tr], y[tr])
                for i, p in enumerate(m.staged_predict_proba(f[te])):
                    staged[k, i, te] = p[:, 1]
        briers = np.mean((staged - y) ** 2, axis=2)
        k, i = np.unravel_index(int(np.argmin(briers)), briers.shape)
        leaves, iters = _CONFIGS[k], int(i) + 1
        p_gb = staged[k, i]
        grid = np.linspace(0.0, 1.0, 11)
        scores = [np.mean((w * p_gb + (1 - w) * p_lin - y) ** 2) for w in grid]
        weight = float(grid[int(np.argmin(scores))])
        # Shrink toward an even blend to limit selection noise.
        weight = 0.5 * weight + 0.25

    lin = _linear().fit(f, y)
    gb = _boost_ensemble(f, y, leaves, iters)
    return {"base": base, "lin": lin, "gb": gb, "w": weight}


def predict(model, x, feature_names):
    n = len(x)
    if model["lin"] is None:
        return np.full(n, model["base"])
    f = _features(x, feature_names)
    p = model["w"] * _boost_predict(model["gb"], f) + (1 - model["w"]) * model["lin"].predict_proba(f)[:, 1]
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
