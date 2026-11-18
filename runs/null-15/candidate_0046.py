"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear and inner-core IR structure) are added to the raw SHIPS-style columns.
Three diverse learners are averaged: a histogram gradient-boosting model (native NaN
handling), a random forest of shallow-leafed probability trees (native NaN handling),
and an L2-regularised additive logistic regression on quadratic-spline expansions of
median-imputed, standardised inputs (smooth nonlinear per-feature effects).
A fourth, low-variance member is a shallow gradient-boosting model on a compact
SHIPS-RII-style predictor set with physically signed monotonic constraints.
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
    ])
    return np.column_stack([x, extra])


# Compact SHIPS-RII-style predictor set for the constrained member: (column, sign)
# where sign is the physically expected monotonic effect on RI probability.
_CORE = [
    ("dv12", 1),
    ("pot", 1),
    ("init_intensity_kt", 0),
    ("SHDC_h+000", -1),
    ("SHRD_h+000", -1),
    ("RHMD_h+000", 1),
    ("RHLO_h+000", 1),
    ("NOHC_h+000", 1),
    ("DSST_h+000", 1),
    ("D200_h+000", 1),
    ("IRM1_p05", -1),
    ("IRM1_p09", 1),
    ("init_lat", 0),
    ("distance_to_land_km", 0),
]


def _core(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    cols = []
    for name, _ in _CORE:
        if name == "dv12":
            cols.append(v0 - _col(x, names, "intensity_12h_before_kt"))
        elif name == "pot":
            cols.append(_col(x, names, "VMPI_h+000") - v0)
        else:
            cols.append(_col(x, names, name))
    c = np.column_stack(cols)
    return np.where(np.isfinite(c), c, np.nan)


class Model:
    def __init__(self, gbm, rf, lr, prior, stacker, core=None):
        self.gbm = gbm
        self.rf = rf
        self.lr = lr
        self.prior = prior
        self.stacker = stacker
        self.core = core


def _members(z, y):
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
    return gbm, rf, lr


def _core_member(c, y):
    core = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_depth=3,
        min_samples_leaf=60,
        l2_regularization=2.0,
        monotonic_cst=[sign for _, sign in _CORE],
        early_stopping=False,
        random_state=0,
    )
    core.fit(c, y)
    return core


def _logits(gbm, rf, lr, z, core=None, c=None):
    cols = [
        gbm.predict_proba(z)[:, 1],
        rf.predict_proba(z)[:, 1],
        lr.predict_proba(z)[:, 1],
    ]
    if core is not None:
        cols.append(core.predict_proba(c)[:, 1])
    p = np.column_stack(cols)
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
            oof[test] = _logits(
                *_members(z[train], y[train]), z[test],
                _core_member(c[train], y[train]), c[test],
            )
        ok = np.all(np.isfinite(oof), axis=1)
        if ok.sum() > 50 and len(np.unique(y[ok])) == 2:
            stacker = LogisticRegression(C=1.0, max_iter=1000)
            stacker.fit(oof[ok], y[ok])
    except ValueError:
        stacker = None

    gbm, rf, lr = _members(z, y)
    core = _core_member(c, y) if stacker is not None else None
    return Model(gbm, rf, lr, prior, stacker, core)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    if model.stacker is not None:
        c = _core(x, feature_names)
        p = model.stacker.predict_proba(
            _logits(model.gbm, model.rf, model.lr, z, model.core, c)
        )[:, 1]
    else:
        p = (
            0.45 * model.gbm.predict_proba(z)[:, 1]
            + 0.25 * model.rf.predict_proba(z)[:, 1]
            + 0.30 * model.lr.predict_proba(z)[:, 1]
        )
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
