"""Rapid-intensification probability: blend of gradient boosting and a SHIPS-RII-style logistic model.

Both members see physically motivated derived predictors (recent intensity change,
potential intensity minus current intensity, vortex-removed shear, mid-level humidity,
inner-core IR structure, ocean heat content). The boosted trees use all raw columns
plus these; the logistic member uses only the compact derived set, giving a stable,
well-calibrated anchor. A third member fits an additive spline logistic model
(GAM-like) on the derived set to capture smooth threshold effects. The boosting length
and blend weights are chosen by out-of-fold Brier score. Predictions depend only on each row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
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
    def __init__(self, hgb, lr, gam, weights):
        self.hgb = hgb
        self.lr = lr
        self.gam = gam
        self.weights = weights


def _full(x, names):
    return np.column_stack([np.asarray(x, dtype=np.float64), _derived(x, names)])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def _make_gam(c=None, n_cv=5):
    # Additive spline logistic (GAM-like): smooth nonlinear effects per predictor.
    if c is None:
        clf = LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 8), cv=n_cv, scoring="neg_log_loss", max_iter=3000
        )
    else:
        clf = LogisticRegression(C=c, max_iter=3000)
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear"),
        clf,
    )


def _make_hgb(n_iter):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
    )


def _simplex_weights(p, y, step=0.05):
    """Blend weights on a simplex grid minimising out-of-fold Brier score."""
    best_w, best_s = (0.5, 0.2, 0.3), np.inf
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for a in grid:
        for b in grid:
            if a + b > 1.0 + 1e-9:
                continue
            w = (a, b, max(0.0, 1.0 - a - b))
            s = np.mean((p @ np.array(w) - y) ** 2)
            if s < best_s - 1e-12:
                best_w, best_s = w, s
    return best_w


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    d = _derived(x, names)
    full = _full(x, names)
    lr = _make_lr().fit(d, y)
    n_cv = int(min(5, max(2, np.bincount(y, minlength=2).min())))
    gam = _make_gam(n_cv=n_cv).fit(d, y)
    gam_c = float(np.ravel(gam[-1].C_)[0])

    max_iter, n_iter, weights = 800, 400, (0.5, 0.2, 0.3)
    if np.bincount(y, minlength=2).min() >= 5:
        # Out-of-fold predictions choose the boosting length and the blend weights by
        # Brier score, rather than fixing both by hand.
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        oof_l = np.zeros(len(y))
        oof_g = np.zeros(len(y))
        oof_h = np.zeros((max_iter, len(y)))
        for tr, te in folds.split(x, y):
            oof_l[te] = _make_lr().fit(d[tr], y[tr]).predict_proba(d[te])[:, 1]
            oof_g[te] = _make_gam(c=gam_c).fit(d[tr], y[tr]).predict_proba(d[te])[:, 1]
            h = _make_hgb(max_iter).fit(full[tr], y[tr])
            for i, p in enumerate(h.staged_predict_proba(full[te])):
                oof_h[i, te] = p[:, 1]
        briers = np.mean((oof_h - y) ** 2, axis=1)
        # Smallest length within a hair of the best, for stability.
        n_iter = int(np.argmax(briers <= briers.min() + 1e-5) + 1)
        n_iter = int(np.clip(n_iter, 100, max_iter))
        p = np.column_stack([oof_h[n_iter - 1], oof_l, oof_g])
        weights = _simplex_weights(p, y)
    hgb = _make_hgb(n_iter).fit(full, y)
    return Model(hgb, lr, gam, weights)


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    p_h = model.hgb.predict_proba(_full(x, names))[:, 1]
    p_l = model.lr.predict_proba(_derived(x, names))[:, 1]
    p_g = model.gam.predict_proba(_derived(x, names))[:, 1]
    w_h, w_l, w_g = model.weights
    p = w_h * p_h + w_l * p_l + w_g * p_g
    return np.clip(p, 0.0, 1.0)
