"""Rapid-intensification probability: blend of regularized logistic regression and
gradient boosting on SHIPS-style predictors plus physically motivated derived terms.

The two models are combined by a logistic stacker fit on out-of-fold logits,
which sets their weights and recalibrates the blend.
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


def _boost(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _boost_ensemble(f, y):
    return [_boost(s).fit(f, y) for s in range(3)]


def _boost_predict(models, f):
    return np.mean([m.predict_proba(f)[:, 1] for m in models], axis=0)


def _logits(p_lin, p_gb):
    p = np.clip(np.column_stack([p_lin, p_gb]), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    base = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    if y.min() == y.max() or min(np.bincount(y, minlength=2)) < 10:
        return {"base": base, "lin": None, "gb": None, "stack": None}

    stack = None
    folds = int(min(5, np.bincount(y).min()))
    if folds >= 3:
        p_lin = np.zeros(len(y))
        p_gb = np.zeros(len(y))
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
        for tr, te in cv.split(f, y):
            p_lin[te] = _linear().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
            p_gb[te] = _boost_predict(_boost_ensemble(f[tr], y[tr]), f[te])
        # Logistic stacker on out-of-fold logits both weights the models and recalibrates them.
        stack = LogisticRegression(C=1.0, max_iter=1000).fit(_logits(p_lin, p_gb), y)

    lin = _linear().fit(f, y)
    gb = _boost_ensemble(f, y)
    return {"base": base, "lin": lin, "gb": gb, "stack": stack}


def predict(model, x, feature_names):
    n = len(x)
    if model["lin"] is None:
        return np.full(n, model["base"])
    f = _features(x, feature_names)
    p_lin = model["lin"].predict_proba(f)[:, 1]
    p_gb = _boost_predict(model["gb"], f)
    if model["stack"] is None:
        p = 0.5 * (p_lin + p_gb)
    else:
        p = model["stack"].predict_proba(_logits(p_lin, p_gb))[:, 1]
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
