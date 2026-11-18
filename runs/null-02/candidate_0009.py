"""Rapid-intensification probability: blend of regularized logistic regression and
gradient boosting on SHIPS-style predictors plus physically motivated derived terms.

A third component is a spline logistic GAM on a short list of curated RI predictors,
which captures smooth nonlinear responses with far less variance than the trees.
A fourth component, heavily regularized extra-trees, adds a decorrelated nonlinear view.
Gradient boosting is held monotone in shear, humidity, persistence and potential.
The four-way blend weights are chosen by out-of-fold Brier score on the fitting data,
and a logit-space logistic stacker on the same out-of-fold predictions recalibrates it.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler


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


def _gam_features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    out = np.column_stack([
        v0,
        v0 - v12,
        vmpi - v0,
        _col(x, names, "SHDC_h+000"),
        _col(x, names, "SHRS_h+000"),
        _col(x, names, "RHMD_h+000"),
        _col(x, names, "NOHC_h+000"),
        _col(x, names, "IRM1_p05"),
        _col(x, names, "IRM1_p09"),
        _col(x, names, "IRM1_p13"),
        _col(x, names, "D200_h+000"),
        _col(x, names, "PW19_h+000"),
        _col(x, names, "EPOS_h+000"),
        _col(x, names, "distance_to_land_km"),
        np.abs(_col(x, names, "init_lat")),
    ])
    out[~np.isfinite(out)] = np.nan
    return out


def _linear():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=3000),
    )


def _gam():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileTransformer(n_quantiles=200, output_distribution="uniform"),
        SplineTransformer(n_knots=5, degree=3),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=3000),
    )


def _forest():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=20,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


# Physically expected sign of the RI response, by raw column name and by position
# within the derived block appended in _features (shear down; humidity, persistence,
# intensification potential and the shear-damped potential up).
_RAW_SIGNS = {
    "SHDC_h+000": -1,
    "SHRD_h+000": -1,
    "SHRG_h+000": -1,
    "SHRS_h+000": -1,
    "RHLO_h+000": 1,
    "RHMD_h+000": 1,
}
_EXTRA_SIGNS = {0: 1, 1: 1, 2: 1, 3: 1, 5: -1, 7: -1, 8: 1, 16: 1}
_N_EXTRA = 17


def _monotone(feature_names):
    names = list(feature_names)
    cst = [_RAW_SIGNS.get(n, 0) for n in names]
    cst += [_EXTRA_SIGNS.get(i, 0) for i in range(_N_EXTRA)]
    return np.array(cst, dtype=int)


def _boost(seed, cst=None):
    return HistGradientBoostingClassifier(
        monotonic_cst=cst,
        learning_rate=0.03,
        max_iter=300,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _boost_ensemble(f, y, cst):
    return [_boost(s, cst).fit(f, y) for s in range(3)]


def _boost_predict(models, f):
    return np.mean([m.predict_proba(f)[:, 1] for m in models], axis=0)


def _logits(parts):
    q = np.clip(np.nan_to_num(parts, nan=0.5), 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q)).T


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    g = _gam_features(fit_x, feature_names)
    base = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    if y.min() == y.max() or min(np.bincount(y, minlength=2)) < 10:
        return {"base": base, "lin": None, "gam": None, "gb": None, "et": None, "w": None, "stack": None}

    cst = _monotone(feature_names)
    if len(cst) != f.shape[1]:
        cst = None
    weights = np.array([0.2, 0.2, 0.4, 0.2])
    stack = None
    folds = int(min(5, np.bincount(y).min()))
    if folds >= 3:
        oof = np.zeros((4, len(y)))
        # Unshuffled folds keep consecutive fixes of one storm mostly together, so
        # out-of-fold scores are less inflated by near-duplicate neighbouring rows.
        cv = StratifiedKFold(n_splits=folds, shuffle=False)
        for tr, te in cv.split(f, y):
            oof[0, te] = _linear().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
            oof[1, te] = _gam().fit(g[tr], y[tr]).predict_proba(g[te])[:, 1]
            oof[2, te] = _boost(0, cst).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
            oof[3, te] = _forest().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        steps = np.linspace(0.0, 1.0, 11)
        best, best_w = np.inf, weights
        for a in steps:
            for b in steps:
                for c in steps:
                    if a + b + c > 1.0 + 1e-9:
                        continue
                    w = np.array([a, b, c, max(0.0, 1.0 - a - b - c)])
                    score = np.mean((w @ oof - y) ** 2)
                    if score < best:
                        best, best_w = score, w
        # Shrink toward an equal blend to limit selection noise.
        weights = 0.5 * best_w + 0.5 / 4.0
        # Logit-space stacker recalibrates the blend: averaging probabilities of
        # models that disagree leaves the combined forecast under-confident.
        stack = LogisticRegression(C=1.0, max_iter=1000).fit(_logits(oof), y)

    lin = _linear().fit(f, y)
    gam = _gam().fit(g, y)
    gb = _boost_ensemble(f, y, cst)
    et = _forest().fit(f, y)
    return {"base": base, "lin": lin, "gam": gam, "gb": gb, "et": et, "w": weights, "stack": stack}


def predict(model, x, feature_names):
    n = len(x)
    if model["lin"] is None:
        return np.full(n, model["base"])
    f = _features(x, feature_names)
    g = _gam_features(x, feature_names)
    parts = np.vstack([
        model["lin"].predict_proba(f)[:, 1],
        model["gam"].predict_proba(g)[:, 1],
        _boost_predict(model["gb"], f),
        model["et"].predict_proba(f)[:, 1],
    ])
    p = model["w"] @ parts
    if model["stack"] is not None:
        # Average the stacked and weighted blends to hedge against stacker overfit.
        p = 0.5 * p + 0.5 * model["stack"].predict_proba(_logits(parts))[:, 1]
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
