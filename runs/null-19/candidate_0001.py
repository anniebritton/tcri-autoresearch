"""Rapid-intensification probability: blend of regularized logistic regression and
gradient-boosted trees on SHIPS predictors plus physically motivated derived features
(intensification potential, recent intensity trend, shear, IR convection).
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
    irtrend = irmean - _col(x, names, "IRM3_p02") / 10.0
    coldtrend = ircold - _col(x, names, "IRM3_p09")
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    lat = np.abs(_col(x, names, "init_lat"))
    land = _col(x, names, "distance_to_land_km")
    pot = vmpi - v0
    extra = np.column_stack([
        irsd0,
        irmean,
        irtrend,
        coldtrend,
        shear * np.sin(sddc),
        shear * np.cos(sddc),
        lat,
        np.log1p(np.clip(land, 0, None)),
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


def _clean(a):
    return np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _make_gbm(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        scoring="loss",
        random_state=seed,
    )


def _make_lin(c):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _fit_base(full, key, y, n_seeds):
    gbms = [_make_gbm(s).fit(full, y) for s in range(n_seeds)]
    lin_full = _make_lin(0.02).fit(_clean(full), y)
    lin_key = _make_lin(0.1).fit(_clean(key), y)
    return {"gbms": gbms, "lin_full": lin_full, "lin_key": lin_key}


def _base_logits(base, full, key):
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in base["gbms"]], axis=0)
    p_lf = base["lin_full"].predict_proba(_clean(full))[:, 1]
    p_lk = base["lin_key"].predict_proba(_clean(key))[:, 1]
    return np.column_stack([_logit(p_gbm), _logit(p_lf), _logit(p_lk)])


def fit(fit_x, fit_y, feature_names):
    """Seed-bagged GBM plus two logistic models, combined by a logistic stacker
    trained on out-of-fold predictions so blend weights and calibration are learned."""
    y = np.asarray(fit_y).astype(int)
    full = _features(fit_x, feature_names)
    key = _key_features(fit_x, feature_names)

    oof = np.zeros((len(y), 3))
    folds = StratifiedKFold(n_splits=5)
    for tr, te in folds.split(full, y):
        base = _fit_base(full[tr], key[tr], y[tr], n_seeds=2)
        oof[te] = _base_logits(base, full[te], key[te])
    stacker = LogisticRegression(C=1.0, max_iter=1000).fit(oof, y)
    base = _fit_base(full, key, y, n_seeds=5)
    return {"base": base, "stacker": stacker}


def predict(model, x, feature_names):
    full = _features(x, feature_names)
    key = _key_features(x, feature_names)
    z = _base_logits(model["base"], full, key)
    p = model["stacker"].predict_proba(z)[:, 1]
    return np.clip(p, 0.0, 1.0)
