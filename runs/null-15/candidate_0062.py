"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear and inner-core IR structure, cyclic encodings of shear heading and season,
land proximity, SST anomaly and intensity acceleration) are added to the raw SHIPS-style columns.
Three diverse learners are averaged: a histogram gradient-boosting model (native NaN
handling), a random forest of shallow-leafed probability trees (native NaN handling),
and an L2-regularised additive logistic regression on quadratic-spline expansions of
median-imputed, standardised inputs (smooth nonlinear per-feature effects).
The members are combined by a logistic-regression stacker fitted on their
out-of-fold logits (contiguous folds, to limit leakage between neighbouring fixes
of the same storm), which learns both the blend weights and a calibration.
A fourth member is a shallow gradient-boosting model on a small curated set of
SHIPS-RII-style predictors with monotonic constraints where the physical sign is
well established (shear lowers, potential-intensity gap, moisture, ocean heat,
cold cloud and persistence raise rapid-intensification odds), giving a
lower-variance, less correlated estimate for the stacker.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import SplineTransformer, StandardScaler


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
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    sddc = _col(x, names, "SDDC_h+000")
    doy = _col(x, names, "day_of_year")
    land = _col(x, names, "distance_to_land_km")
    nsst = _col(x, names, "NSST_h+000")
    xnst = _col(x, names, "XNST_h+000")
    ir_in = _col(x, names, "IRM1_p16")
    ir_out = _col(x, names, "IRM1_p04")
    ir_eye = _col(x, names, "IRM1_p13")
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v6,
        v0 - v12,
        pot,
        pot / np.maximum(vmpi, 1.0),
        v0 * v0 / 100.0,
        shdc * shrd / 10.0,
        rhlo + rhmd,
        np.log1p(np.clip(ohc, 0, None)),
        sst - 26.0,
        ir_sd,
        ir_cold,
        ir_mean - ir_mean3,
        pot * (rhmd / 100.0) / np.maximum(shdc, 2.0),
        (v0 - v6) - (v6 - v12),
        np.sin(np.deg2rad(sddc)),
        np.cos(np.deg2rad(sddc)),
        np.sin(2.0 * np.pi * doy / 365.25),
        np.cos(2.0 * np.pi * doy / 365.25),
        np.log1p(np.clip(land, 0, None)),
        (nsst - xnst) / 10.0,
        (ir_in - ir_out) / 10.0,
        (ir_eye - ir_in) / 10.0,
        (_col(x, names, "D200_h+000") / 10.0) / np.maximum(shdc, 2.0),
    ])
    return np.column_stack([x, extra])


# (column or derived name, monotonic sign)
_CORE = [
    ("init_intensity_kt", 0),
    ("dv12", 1),
    ("pot", 1),
    ("SHDC_h+000", -1),
    ("SHRD_h+000", -1),
    ("SHRS_h+000", -1),
    ("RHLO_h+000", 1),
    ("RHMD_h+000", 1),
    ("NOHC_h+000", 1),
    ("DSST_h+000", 1),
    ("IRM1_p03", -1),
    ("IRM1_p08", 1),
    ("IRM1_p09", 1),
    ("D200_h+000", 1),
    ("distance_to_land_km", 1),
    ("PW21_h+000", 0),
    ("EPOS_h+000", 0),
    ("TWAC_h+000", 0),
    ("init_lat", 0),
    ("day_of_year", 0),
    ("basin_is_al", 0),
]


def _core(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    derived = {
        "dv12": v0 - _col(x, names, "intensity_12h_before_kt"),
        "pot": _col(x, names, "VMPI_h+000") - v0,
    }
    c = np.column_stack([derived[n] if n in derived else _col(x, names, n) for n, _ in _CORE])
    return np.where(np.isfinite(c), c, np.nan)


class Model:
    def __init__(self, gbm, rf, lr, prior, stacker, mono=None):
        self.gbm = gbm
        self.rf = rf
        self.lr = lr
        self.prior = prior
        self.stacker = stacker
        self.mono = mono


def _members(z, c, y):
    gbm = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        random_state=0,
    )
    gbm.fit(z, y)

    lr = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        VarianceThreshold(),
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=2, extrapolation="linear"),
        LogisticRegression(C=0.05, max_iter=5000),
    )
    lr.fit(z, y)

    rf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=15,
        max_features=0.3,
        max_samples=0.7,
        n_jobs=-1,
        random_state=0,
    )
    rf.fit(z, y)
    rf.n_jobs = 1

    mono = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_depth=3,
        min_samples_leaf=60,
        l2_regularization=2.0,
        monotonic_cst=[sign for _, sign in _CORE],
        early_stopping=False,
        random_state=0,
    )
    mono.fit(c, y)
    return gbm, rf, lr, mono


def _logits(gbm, rf, lr, mono, z, c):
    p = np.column_stack([
        gbm.predict_proba(z)[:, 1],
        rf.predict_proba(z)[:, 1],
        lr.predict_proba(z)[:, 1],
        mono.predict_proba(c)[:, 1],
    ])
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=int).reshape(-1)
    prior = float(np.mean(y)) if len(y) else 0.0
    if len(np.unique(y)) < 2:
        return Model(None, None, None, prior, None)
    z = _features(fit_x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    c = _core(fit_x, feature_names)

    stacker = None
    oof = np.full((len(y), 4), np.nan)
    try:
        for train, test in KFold(n_splits=5, shuffle=False).split(z):
            if len(np.unique(y[train])) < 2:
                continue
            oof[test] = _logits(*_members(z[train], c[train], y[train]), z[test], c[test])
        ok = np.all(np.isfinite(oof), axis=1)
        if ok.sum() > 50 and len(np.unique(y[ok])) == 2:
            stacker = LogisticRegression(C=1.0, max_iter=1000)
            stacker.fit(oof[ok], y[ok])
    except ValueError:
        stacker = None

    gbm, rf, lr, mono = _members(z, c, y)
    return Model(gbm, rf, lr, prior, stacker, mono)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    c = _core(x, feature_names)
    if model.stacker is not None:
        p = model.stacker.predict_proba(_logits(model.gbm, model.rf, model.lr, model.mono, z, c))[:, 1]
    else:
        p = (
            0.40 * model.gbm.predict_proba(z)[:, 1]
            + 0.20 * model.rf.predict_proba(z)[:, 1]
            + 0.25 * model.lr.predict_proba(z)[:, 1]
            + 0.15 * model.mono.predict_proba(c)[:, 1]
        )
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
