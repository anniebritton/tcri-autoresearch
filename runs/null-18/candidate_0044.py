"""Rapid-intensification probability: blend of gradient boosting and a SHIPS-RII-style logistic model.

Both members see physically motivated derived predictors (recent intensity change,
potential intensity minus current intensity, vortex-removed shear, mid-level humidity,
inner-core IR structure, ocean heat content). The boosted trees use all raw columns
plus these; the logistic member uses only the compact derived set, giving a stable,
well-calibrated anchor. A third member fits an additive spline logistic model
(GAM-like) on the derived set to capture smooth threshold effects, and a fourth
member is a bagged random forest whose averaged, decorrelated trees add diversity
the boosted trees lack. Predictions depend only on each row and the fitted model.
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
    def __init__(self, hgb, lr, gam, rf, weights):
        self.hgb = hgb
        self.lr = lr
        self.gam = gam
        self.rf = rf
        self.weights = weights


def _full(x, names):
    return np.column_stack([np.asarray(x, dtype=np.float64), _derived(x, names)])


def _members(fit_x, y, names, hgb_iter):
    """Fit the four members; the boosted trees run for ``hgb_iter`` iterations."""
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
        max_iter=hgb_iter,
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


def _simplex(step):
    k = int(round(1.0 / step))
    out = []
    for a in range(k + 1):
        for b in range(k + 1 - a):
            for c in range(k + 1 - a - b):
                out.append((a, b, c, k - a - b - c))
    return np.array(out, dtype=np.float64) / k


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    prior_w = np.array([0.4, 0.15, 0.25, 0.2])
    max_iter = 1000
    hgb_iter = 400
    weights = prior_w
    # Out-of-fold predictions choose the boosting length (by Brier over the staged
    # predictions) and the blend weights, both shrunk toward the previous fixed values.
    n_folds = int(min(5, np.bincount(y, minlength=2).min()))
    if n_folds >= 3:
        folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
        n_stage = max_iter // 10
        stage_sse = np.zeros(n_stage)
        oof = np.zeros((len(y), 4))
        for tr, te in folds.split(fit_x, y):
            hgb, lr, gam, rf = _members(fit_x[tr], y[tr], names, max_iter)
            full = _full(fit_x[te], names)
            d = _derived(fit_x[te], names)
            for i, p in enumerate(hgb.staged_predict_proba(full)):
                if (i + 1) % 10 == 0 and (i + 1) // 10 <= n_stage:
                    stage_sse[(i + 1) // 10 - 1] += np.sum((p[:, 1] - y[te]) ** 2)
            oof[te, 1] = lr.predict_proba(d)[:, 1]
            oof[te, 2] = gam.predict_proba(d)[:, 1]
            oof[te, 3] = rf.predict_proba(full)[:, 1]
        best = 10 * (int(np.argmin(stage_sse)) + 1)
        hgb_iter = int(np.clip(round(np.sqrt(best * 400)), 150, max_iter))
        # Refit each fold's boosted trees at the chosen length for the weight search.
        for tr, te in folds.split(fit_x, y):
            hgb = HistGradientBoostingClassifier(
                learning_rate=0.03, max_iter=hgb_iter, max_leaf_nodes=15,
                min_samples_leaf=40, l2_regularization=1.0, max_features=0.5,
                early_stopping=False, random_state=0,
            )
            hgb.fit(_full(fit_x[tr], names), y[tr])
            oof[te, 0] = hgb.predict_proba(_full(fit_x[te], names))[:, 1]
        grid = _simplex(0.05)
        brier = np.mean((oof @ grid.T - y[:, None]) ** 2, axis=0)
        weights = 0.5 * grid[int(np.argmin(brier))] + 0.5 * prior_w
    hgb, lr, gam, rf = _members(fit_x, y, names, hgb_iter)
    return Model(hgb, lr, gam, rf, tuple(float(w) for w in weights))


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    full = _full(x, names)
    p_h = model.hgb.predict_proba(full)[:, 1]
    p_r = model.rf.predict_proba(full)[:, 1]
    p_l = model.lr.predict_proba(_derived(x, names))[:, 1]
    p_g = model.gam.predict_proba(_derived(x, names))[:, 1]
    w_h, w_l, w_g, w_r = model.weights
    p = w_h * p_h + w_l * p_l + w_g * p_g + w_r * p_r
    return np.clip(p, 0.0, 1.0)
