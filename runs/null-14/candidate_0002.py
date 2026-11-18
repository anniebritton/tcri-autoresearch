"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated derived features (intensification potential, recent intensity
trend, shear components, ocean heat) are added to the raw predictors. A regularised
logistic regression, a shallow histogram gradient-boosting model and an extra-trees
forest are fitted, and their non-negative blend weights are chosen on a simplex grid by
cross-validated Brier score on the fitting data.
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
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    mpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p08")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")

    pot = mpi - v0
    extra = np.column_stack([
        pot,
        np.log1p(np.clip(pot, 0, None)),
        v0 / np.where(mpi > 0, mpi, np.nan),
        v0 - v12,
        v0 - v6,
        v0 ** 2 / 100.0,
        shdc * np.sin(sddc),
        shdc * np.cos(sddc),
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        pot * np.exp(-shdc / 10.0),
        (rhlo + rhmd) / 2.0,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        ir_sd,
        ir_cold,
        np.log1p(np.clip(land, 0, None)),
        np.abs(lat),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
    ])
    return np.column_stack([x, extra])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=3000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_depth=3,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _make_et(seed=0):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=seed,
        ),
    )


def _clean(z):
    z = np.where(np.isfinite(z), z, np.nan)
    return np.clip(z, -1e6, 1e6)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    z = _clean(_features(fit_x, feature_names))
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    # Cross-validated blend weights over the linear, boosted and forest models.
    oof = np.zeros((len(y), 3))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in skf.split(z, y):
        oof[te, 0] = _make_lr().fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        oof[te, 1] = _make_gb().fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        oof[te, 2] = _make_et().fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
    best, w = np.inf, np.array([0.5, 0.5, 0.0])
    for a in np.linspace(0, 1, 21):
        for b in np.linspace(0, 1 - a, int(round((1 - a) * 20)) + 1):
            cand = np.array([a, b, max(1.0 - a - b, 0.0)])
            score = np.mean((oof @ cand - y) ** 2)
            if score < best - 1e-12:
                best, w = score, cand

    lr = _make_lr().fit(z, y)
    gbs = [_make_gb(seed).fit(z, y) for seed in range(3)]
    et = _make_et().fit(z, y) if w[2] > 0 else None
    return {"const": None, "lr": lr, "gbs": gbs, "et": et, "w": w}


def predict(model, x, feature_names):
    if model.get("const") is not None:
        return np.full(len(x), model["const"])
    z = _clean(_features(x, feature_names))
    p_lr = model["lr"].predict_proba(z)[:, 1]
    p_gb = np.mean([g.predict_proba(z)[:, 1] for g in model["gbs"]], axis=0)
    w = model["w"]
    p = w[0] * p_lr + w[1] * p_gb
    if model["et"] is not None:
        p = p + w[2] * model["et"].predict_proba(z)[:, 1]
    return np.clip(p, 0.001, 0.999)
