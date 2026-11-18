"""Rapid-intensification probability: blend of gradient boosting and a SHIPS-RII-style logistic model.

Both members see physically motivated derived predictors (recent intensity change,
potential intensity minus current intensity, vortex-removed shear, mid-level humidity,
inner-core IR structure, ocean heat content). The boosted trees use all raw columns
plus these; the logistic member uses only the compact derived set, giving a stable,
well-calibrated anchor. A third member fits an additive spline logistic model
(GAM-like) on the derived set to capture smooth threshold effects, and a fourth
member is a bagged random forest whose averaged, decorrelated trees add diversity
the boosted trees lack. Members are combined by a logistic stacker on their
out-of-fold logits when that beats the fixed blend out-of-fold. Predictions depend only on each row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _derived(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = _col(x, names, "VMPI_h+000") - v0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    sst = _col(x, names, "NSST_h+000") / 10.0
    sst = np.where(np.isnan(sst), _col(x, names, "DSST_h+000") / 10.0, sst)
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_sd = np.where(np.isnan(ir_sd), _col(x, names, "IRM3_p05") / 10.0, ir_sd)
    ir_cold = _col(x, names, "IRM1_p08")
    ir_cold = np.where(np.isnan(ir_cold), _col(x, names, "IRM3_p08"), ir_cold)
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    ir_core = np.where(np.isnan(ir_core), _col(x, names, "IRM3_p13") / 10.0, ir_core)
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw = _col(x, names, "PW21_h+000") / 10.0
    pw = np.where(np.isnan(pw), _col(x, names, "PW13_h+000") / 10.0, pw)
    pw_up = _col(x, names, "PW19_h+000")
    epos = _col(x, names, "EPOS_h+000") / 10.0
    tgrd = _col(x, names, "TGRD_h+000")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    return np.column_stack([
        v0, dv12, dv6, pot, pot * np.clip(pot, 0, None) / 100.0, shdc, shrd,
        shdc * np.clip(pot, 0, None) / 100.0, rhlo, rhmd, ohc, sst, ir_sd, ir_cold,
        ir_core, d200, pw, pw_up, epos, tgrd, np.log1p(np.clip(land, 0, None)),
        np.abs(lat), np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
        np.sin(sddc), np.cos(sddc), (v0 - 65.0) ** 2 / 100.0,
    ])


class Model:
    def __init__(self, hgb, lr, gam, rf, weights, stack=None):
        self.hgb = hgb
        self.lr = lr
        self.gam = gam
        self.rf = rf
        self.weights = weights
        self.stack = stack


def _full(x, names):
    return np.column_stack([np.asarray(x, dtype=np.float64), _derived(x, names)])


def _fit_members(fit_x, y, names):
    d = _derived(fit_x, names)
    lr = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )
    lr.fit(d, y)
    # Additive spline logistic (GAM-like): smooth nonlinear effects per predictor,
    # with the L2 penalty chosen by cross-validated log loss.
    n_cv = int(min(5, max(2, np.bincount(y, minlength=2).min())))
    gam = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear"),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 8), cv=n_cv, scoring="neg_log_loss", max_iter=3000
        ),
    )
    gam.fit(d, y)
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
    )
    full = _full(fit_x, names)
    hgb.fit(full, y)
    # Random forest: probabilities from large, leaf-regularised bagged trees are smooth
    # and errors are weakly correlated with the boosted trees', so blending lowers Brier.
    rf = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            max_features=0.33,
            n_jobs=-1,
            random_state=0,
        ),
    )
    rf.fit(full, y)
    return hgb, lr, gam, rf


def _member_probs(hgb, lr, gam, rf, x, names):
    full = _full(x, names)
    d = _derived(x, names)
    return np.column_stack([
        hgb.predict_proba(full)[:, 1],
        lr.predict_proba(d)[:, 1],
        gam.predict_proba(d)[:, 1],
        rf.predict_proba(full)[:, 1],
    ])


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    weights = np.array([0.4, 0.15, 0.25, 0.2])
    stack = None
    # Stack the members on out-of-fold logits: a linear average of probabilities is
    # under-confident (RF especially), so a logistic meta-model both reweights and
    # recalibrates. Kept only if it beats the fixed blend out-of-fold.
    if np.bincount(y, minlength=2).min() >= 25:
        oof = np.zeros((len(y), 4))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(fit_x, y):
            members = _fit_members(fit_x[tr], y[tr], names)
            oof[te] = _member_probs(*members, fit_x[te], names)
        z = _logit(oof)
        meta = LogisticRegression(C=1.0, max_iter=2000)
        # Score the stacker by a second cross-validation over the OOF predictions.
        p_stack = np.zeros(len(y))
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=1).split(z, y):
            p_stack[te] = LogisticRegression(C=1.0, max_iter=2000).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        brier_stack = np.mean((p_stack - y) ** 2)
        brier_blend = np.mean((oof @ weights - y) ** 2)
        if brier_stack < brier_blend:
            stack = meta.fit(z, y)
    hgb, lr, gam, rf = _fit_members(fit_x, y, names)
    return Model(hgb, lr, gam, rf, tuple(weights), stack)


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    probs = _member_probs(model.hgb, model.lr, model.gam, model.rf, x, names)
    if model.stack is not None:
        p = model.stack.predict_proba(_logit(probs))[:, 1]
    else:
        p = probs @ np.asarray(model.weights)
    return np.clip(p, 0.0, 1.0)
