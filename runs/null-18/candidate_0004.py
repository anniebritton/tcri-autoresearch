"""Rapid-intensification probability: blend of gradient boosting and a SHIPS-RII-style logistic model.

Both members see physically motivated derived predictors (recent intensity change,
potential intensity minus current intensity, vortex-removed shear, mid-level humidity,
inner-core IR structure, ocean heat content). The boosted trees use all raw columns
plus these; the logistic member uses only the compact derived set, giving a stable,
well-calibrated anchor. A third member fits an additive spline logistic model
(GAM-like) on the derived set to capture smooth threshold effects. The boosted
member is bagged over five seeds, and blend weights are set by minimizing
out-of-fold Brier score, shrunk halfway toward a fixed 0.5/0.2/0.3 prior. Predictions depend only on each row and the fitted model.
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
    def __init__(self, hgbs, lr, gam, weights):
        self.hgbs = hgbs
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


def _make_gam(n_cv):
    # Additive spline logistic (GAM-like): smooth nonlinear effects per predictor,
    # with the L2 penalty chosen by cross-validated log loss.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear"),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 8), cv=n_cv, scoring="neg_log_loss", max_iter=3000
        ),
    )


def _make_hgb(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


_SEEDS = (0, 1, 2, 3, 4)
_PRIOR_WEIGHTS = np.array([0.5, 0.2, 0.3])


def _blend_weights(oof, y):
    """Convex weights minimizing out-of-fold Brier, shrunk halfway to the prior blend."""
    best_w, best_b = _PRIOR_WEIGHTS, np.inf
    grid = np.linspace(0.0, 1.0, 21)
    for w_h in grid:
        for w_l in grid:
            if w_h + w_l > 1.0 + 1e-9:
                continue
            w = np.array([w_h, w_l, max(0.0, 1.0 - w_h - w_l)])
            b = np.mean((oof @ w - y) ** 2)
            if b < best_b:
                best_w, best_b = w, b
    return 0.5 * best_w + 0.5 * _PRIOR_WEIGHTS


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    d = _derived(fit_x, names)
    f = _full(fit_x, names)
    n_min = np.bincount(y, minlength=2).min()
    n_cv = int(min(5, max(2, n_min)))

    # Out-of-fold member predictions to set blend weights on the Brier score itself.
    weights = _PRIOR_WEIGHTS
    if n_min >= 10:
        oof = np.zeros((len(y), 3))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in skf.split(d, y):
            n_cv_k = int(min(5, max(2, np.bincount(y[tr], minlength=2).min())))
            oof[te, 0] = _make_hgb(0).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
            oof[te, 1] = _make_lr().fit(d[tr], y[tr]).predict_proba(d[te])[:, 1]
            oof[te, 2] = _make_gam(n_cv_k).fit(d[tr], y[tr]).predict_proba(d[te])[:, 1]
        weights = _blend_weights(oof, y)

    lr = _make_lr().fit(d, y)
    gam = _make_gam(n_cv).fit(d, y)
    # Seed-bagged boosting: max_features subsampling makes seeds differ, and
    # averaging them lowers variance of the tree member.
    hgbs = [_make_hgb(s).fit(f, y) for s in _SEEDS]
    return Model(hgbs, lr, gam, tuple(float(v) for v in weights))


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    f = _full(x, names)
    p_h = np.mean([m.predict_proba(f)[:, 1] for m in model.hgbs], axis=0)
    p_l = model.lr.predict_proba(_derived(x, names))[:, 1]
    p_g = model.gam.predict_proba(_derived(x, names))[:, 1]
    w_h, w_l, w_g = model.weights
    p = w_h * p_h + w_l * p_l + w_g * p_g
    return np.clip(p, 0.0, 1.0)
