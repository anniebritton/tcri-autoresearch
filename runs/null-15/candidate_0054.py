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
The same contiguous folds pick the GBM's number of boosting iterations by out-of-fold
log loss, replacing early stopping on a random (storm-leaky) validation split.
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


class Model:
    def __init__(self, gbm, rf, lr, prior, stacker):
        self.gbm = gbm
        self.rf = rf
        self.lr = lr
        self.prior = prior
        self.stacker = stacker


_MAX_ITER = 500


def _members(z, y, n_iter=None):
    if n_iter is None:
        stop = dict(max_iter=400, early_stopping=True, validation_fraction=0.15, n_iter_no_change=40)
    else:
        stop = dict(max_iter=int(n_iter), early_stopping=False)
    gbm = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=0,
        **stop,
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


def _logits(gbm, rf, lr, z):
    p = np.column_stack([
        gbm.predict_proba(z)[:, 1],
        rf.predict_proba(z)[:, 1],
        lr.predict_proba(z)[:, 1],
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

    # The GBM tree count is chosen from out-of-fold log loss on contiguous folds rather
    # than a random early-stopping split, whose neighbouring same-storm fixes leak.
    stacker = None
    n_iter = None
    oof = np.full((len(y), 3), np.nan)
    try:
        folds = []
        loss = np.zeros(_MAX_ITER)
        for train, test in KFold(n_splits=5, shuffle=False).split(z):
            if len(np.unique(y[train])) < 2:
                continue
            members = _members(z[train], y[train], _MAX_ITER)
            stages = np.array([p[:, 1] for p in members[0].staged_predict_proba(z[test])])
            stages = np.clip(stages, 1e-6, 1.0 - 1e-6)
            yt = y[test]
            loss += -(yt * np.log(stages) + (1 - yt) * np.log(1.0 - stages)).sum(axis=1)
            folds.append((test, members, stages))
        if folds:
            n_iter = int(np.argmin(loss)) + 1
            n_iter = max(n_iter, 30)
        for test, (gbm, rf, lr), stages in folds:
            logit = _logits(gbm, rf, lr, z[test])
            p = np.clip(stages[n_iter - 1], 1e-4, 1.0 - 1e-4)
            logit[:, 0] = np.log(p / (1.0 - p))
            oof[test] = logit
        ok = np.all(np.isfinite(oof), axis=1)
        if ok.sum() > 50 and len(np.unique(y[ok])) == 2:
            stacker = LogisticRegression(C=1.0, max_iter=1000)
            stacker.fit(oof[ok], y[ok])
    except ValueError:
        stacker = None
        n_iter = None

    gbm, rf, lr = _members(z, y, n_iter)
    return Model(gbm, rf, lr, prior, stacker)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    if model.stacker is not None:
        p = model.stacker.predict_proba(_logits(model.gbm, model.rf, model.lr, z))[:, 1]
    else:
        p = (
            0.45 * model.gbm.predict_proba(z)[:, 1]
            + 0.25 * model.rf.predict_proba(z)[:, 1]
            + 0.30 * model.lr.predict_proba(z)[:, 1]
        )
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
