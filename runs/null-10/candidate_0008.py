"""Rapid-intensification probability: blend of gradient boosting and regularised logistic regression.

Both models see the raw SHIPS-style predictors plus a few physically motivated derived
features (recent intensity trend, intensification potential, shear and moisture terms).
Averaging a flexible tree model with a smooth linear model keeps the probabilities
well calibrated, which is what the Brier score rewards.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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
    sst = _col(x, names, "NSST_h+000") / 10.0
    ohc = _col(x, names, "NOHC_h+000")
    land = _col(x, names, "distance_to_land_km")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw = _col(x, names, "PW21_h+000") / 10.0
    pw_dry = _col(x, names, "PW19_h+000")
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v6,
        v0 - v12,
        pot,
        pot / np.maximum(vmpi, 1.0),
        np.clip(pot, 0, None) * np.clip(1.0 - shdc / 30.0, 0, None),
        shdc * np.clip(pot, 0, None),
        np.minimum(shdc, shrd),
        (rhlo + rhmd) / 2.0,
        sst - 26.0,
        np.log1p(np.clip(ohc, 0, None)),
        np.log1p(np.clip(land, 0, None)),
        ir_sd,
        ir_cold,
        v0 ** 2 / 100.0,
        ir_mean,
        ir_core - ir_mean,
        d200,
        pw,
        pw_dry,
        (v0 - v12) * np.clip(1.0 - shdc / 30.0, 0, None),
    ])
    return np.column_stack([x, extra])


def _make_hgb(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.02,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _make_et():
    # Heavily averaged randomized trees: a third, structurally different member
    # whose errors are only loosely correlated with the boosted trees.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _members(model, z):
    p_hgb = np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0)
    zl = z[:, model["keep"]]
    p_lr = model["lr"].predict_proba(zl)[:, 1]
    p_et = model["et"].predict_proba(zl)[:, 1]
    return np.column_stack([p_hgb, p_lr, p_et])


def _fixed_blend(p):
    return 0.5 * p[:, 0] + 0.3 * p[:, 1] + 0.2 * p[:, 2]


def _stacker(z, y, keep):
    """Fit a logistic recalibration of the fixed blend on out-of-fold predictions.

    Averaging probabilities pulls them toward the middle; refitting intercept and
    slope on the blend's logit, from predictions the members never trained on,
    restores calibration (the reliability term of the Brier score).
    """
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits < 2:
        return None
    oof = np.zeros((len(y), 3))
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(folds.split(z, y)):
        part = {
            "hgb": [_make_hgb(100 + k).fit(z[tr], y[tr])],
            "lr": _make_lr().fit(z[tr][:, keep], y[tr]),
            "et": _make_et().fit(z[tr][:, keep], y[tr]),
            "keep": keep,
        }
        oof[te] = _members(part, z[te])
    s = _logit(_fixed_blend(oof)).reshape(-1, 1)
    meta = LogisticRegression(C=1.0, max_iter=1000).fit(s, y)
    a = float(meta.intercept_[0])
    b = float(meta.coef_[0, 0])
    # Keep the recalibration within a sane range so a noisy fit cannot invert
    # or wildly stretch the blend.
    if not (np.isfinite(a) and np.isfinite(b)) or b <= 0:
        return None
    b = float(np.clip(b, 0.7, 1.5))
    return a, b


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2:
        return {"base": base, "hgb": None, "lr": None}

    keep = np.isfinite(z).any(axis=0)
    calib = _stacker(z, y, keep)
    hgb = [_make_hgb(seed).fit(z, y) for seed in range(5)]
    lr = _make_lr().fit(z[:, keep], y)
    et = _make_et().fit(z[:, keep], y)
    return {"base": base, "hgb": hgb, "lr": lr, "et": et, "keep": keep, "calib": calib}


def predict(model, x, feature_names):
    if model["hgb"] is None:
        return np.full(len(x), model["base"])
    z = _features(x, feature_names)
    p = _fixed_blend(_members(model, z))
    calib = model.get("calib")
    if calib is not None:
        a, b = calib
        p = 1.0 / (1.0 + np.exp(-(a + b * _logit(p))))
    return np.clip(p, 1e-4, 1 - 1e-4)
