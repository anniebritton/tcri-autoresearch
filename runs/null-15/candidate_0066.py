"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear and inner-core IR structure, cyclic encodings of shear heading and season,
land proximity, SST anomaly and intensity acceleration) are added to the raw SHIPS-style columns.
Four diverse learners are combined: a histogram gradient-boosting model (native NaN
handling), a random forest of shallow-leafed probability trees (native NaN handling),
and an L2-regularised additive logistic regression on quadratic-spline expansions of
median-imputed, standardised inputs (smooth nonlinear per-feature effects), and a
compact, low-variance logistic regression on the classic SHIPS-RII predictor set.
The members are combined by a logistic-regression stacker fitted on their
out-of-fold logits (contiguous folds, to limit leakage between neighbouring fixes
of the same storm), which learns both the blend weights and a calibration.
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


def _rii(z, feature_names):
    """Compact SHIPS-RII-style predictor set for the low-variance logistic member."""
    names = list(feature_names)
    v0 = _col(z, names, "init_intensity_kt")
    return np.column_stack([
        v0 - _col(z, names, "intensity_12h_before_kt"),
        _col(z, names, "SHRD_h+000") / 10.0,
        _col(z, names, "D200_h+000") / 10.0,
        _col(z, names, "RHLO_h+000"),
        _col(z, names, "VMPI_h+000") - v0,
        _col(z, names, "IRM1_p03") / 10.0,
        _col(z, names, "IRM1_p08"),
        np.log1p(np.clip(_col(z, names, "NOHC_h+000"), 0, None)),
        v0,
        v0 * v0 / 100.0,
    ])


class Model:
    def __init__(self, gbm, rf, lr, prior, stacker, rii=None, names=None):
        self.gbm = gbm
        self.rf = rf
        self.lr = lr
        self.prior = prior
        self.stacker = stacker
        self.rii = rii
        self.names = names


def _members(z, y, names):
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

    rii = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000),
    )
    rii.fit(_rii(z, names), y)
    return gbm, rf, lr, rii, names


def _logits(gbm, rf, lr, rii, names, z):
    p = np.column_stack([
        gbm.predict_proba(z)[:, 1],
        rf.predict_proba(z)[:, 1],
        lr.predict_proba(z)[:, 1],
        rii.predict_proba(_rii(z, names))[:, 1],
    ])
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=int).reshape(-1)
    prior = float(np.mean(y)) if len(y) else 0.0
    if len(np.unique(y)) < 2:
        return Model(None, None, None, prior, None)
    names = list(feature_names)
    z = _features(fit_x, names)
    z = np.where(np.isfinite(z), z, np.nan)

    stacker = None
    oof = np.full((len(y), 4), np.nan)
    try:
        for train, test in KFold(n_splits=5, shuffle=False).split(z):
            if len(np.unique(y[train])) < 2:
                continue
            oof[test] = _logits(*_members(z[train], y[train], names), z[test])
        ok = np.all(np.isfinite(oof), axis=1)
        if ok.sum() > 50 and len(np.unique(y[ok])) == 2:
            stacker = LogisticRegression(C=1.0, max_iter=1000)
            stacker.fit(oof[ok], y[ok])
    except ValueError:
        stacker = None

    gbm, rf, lr, rii, names = _members(z, y, names)
    return Model(gbm, rf, lr, prior, stacker, rii, names)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    if model.stacker is not None:
        p = model.stacker.predict_proba(
            _logits(model.gbm, model.rf, model.lr, model.rii, list(feature_names), z)
        )[:, 1]
    else:
        p = (
            0.45 * model.gbm.predict_proba(z)[:, 1]
            + 0.25 * model.rf.predict_proba(z)[:, 1]
            + 0.30 * model.lr.predict_proba(z)[:, 1]
        )
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
