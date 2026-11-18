"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, intensification
potential, shear, moisture, ocean heat) are added to the raw columns. A regularized
logistic regression and a shallow histogram gradient-boosting model are fitted; the
two are combined by a logistic stacker fitted on their out-of-fold logits.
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
    mpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = mpi - v0
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            pot,
            np.clip(pot, 0, None) / np.clip(mpi, 1.0, None),
            shdc,
            np.log1p(np.clip(shdc, 0, None)),
            shrd,
            pot * np.exp(-shdc / 15.0),
            (rhlo + rhmd) / 2.0,
            ohc,
            sst,
            np.log1p(np.clip(land, 0, None)),
            ir_sd,
            ir_cold,
            ir_cold - ir_cold3,
            np.isnan(v12).astype(float),
            (v0 - v6) * np.clip(pot, 0, None) / 100.0,
            ohc * np.exp(-shdc / 15.0),
            np.log1p(np.clip(ohc, 0, None)),
            (rhlo + rhmd) / 2.0 - shdc,
            np.clip(pot, 0, None) * (rhlo + rhmd) / 200.0,
        ])
    return np.hstack([x, extra])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _clip_finite(x):
    x = np.where(np.isinf(x), np.nan, x)
    return x


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    feats = _clip_finite(_features(fit_x, feature_names))
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    # Out-of-fold predictions for fitting the stacker.
    n_splits = int(min(5, max(2, np.bincount(y).min())))
    oof_lr = np.zeros(len(y))
    oof_gb = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, te in skf.split(feats, y):
        lr = _make_lr().fit(feats[tr], y[tr])
        oof_lr[te] = lr.predict_proba(feats[te])[:, 1]
        gb = _make_gb().fit(feats[tr], y[tr])
        oof_gb[te] = gb.predict_proba(feats[te])[:, 1]
    # Stack the two models with a logistic regression on their logits, which both
    # chooses the blend and recalibrates it.
    stack = LogisticRegression(C=1.0, max_iter=1000).fit(
        np.column_stack([_logit(oof_lr), _logit(oof_gb)]), y)

    lr = _make_lr().fit(feats, y)
    gbs = [_make_gb(seed).fit(feats, y) for seed in range(5)]
    return {"const": None, "stack": stack, "lr": lr, "gbs": gbs, "base": base}


def predict(model, x, feature_names):
    n = len(x)
    if model["const"] is not None:
        return np.full(n, model["const"])
    feats = _clip_finite(_features(x, feature_names))
    p_lr = model["lr"].predict_proba(feats)[:, 1]
    p_gb = np.mean([g.predict_proba(feats)[:, 1] for g in model["gbs"]], axis=0)
    p = model["stack"].predict_proba(
        np.column_stack([_logit(p_lr), _logit(p_gb)]))[:, 1]
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
