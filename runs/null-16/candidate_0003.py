"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, intensification
potential, shear, moisture, ocean heat) are added to the raw columns. A regularized
logistic regression, a shallow histogram gradient-boosting model and a heavily
regularized extra-trees forest and an additive spline logistic model (a GAM-like
learner on the derived predictors) are fitted; nonnegative blend weights summing to one
are chosen by minimizing the out-of-fold Brier score on the fitting data.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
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
    mpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    ir_sd_core = _col(x, names, "IRM1_p03") / 10.0
    ir_vcold = _col(x, names, "IRM1_p11")
    pw_core = _col(x, names, "PW01_h+000") / 10.0
    d200 = _col(x, names, "D200_h+000")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")
    basin = _col(x, names, "basin_is_al")
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = mpi - v0
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            pot,
            np.clip(pot, 0, None) / np.clip(mpi, 1.0, None),
            shdc,
            np.log1p(np.clip(shdc, 0, None)),
            shrd,
            pot * np.exp(-shdc / 15.0),
            (rhlo + rhmd) / 2.0,
            ohc,
            sst,
            np.log1p(np.clip(land, 0, None)),
            ir_sd,
            ir_cold,
            ir_cold - ir_cold3,
            np.isnan(v12).astype(float),
            ir_sd_core,
            ir_vcold,
            pw_core,
            d200,
            np.abs(lat),
            np.cos(2 * np.pi * (doy - 245.0) / 365.25),
            # RI climatology peaks for tropical storms and weak hurricanes.
            np.exp(-(((v0 - 65.0) / 30.0) ** 2)),
            (v0 - v12) * np.exp(-shdc / 15.0),
            basin * shdc,
            basin * pot,
            basin * (v0 - v12),
            ohc * np.clip(pot, 0, None) / 100.0,
        ])
    return np.hstack([x, extra]), x.shape[1]


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _make_gam(n_raw, n_all):
    """Additive spline logistic model on the derived predictors, linear on the raw ones."""
    derived = list(range(n_raw, n_all))
    raw = list(range(n_raw))
    cols = ColumnTransformer([
        ("raw", StandardScaler(), raw),
        ("spl", make_pipeline(StandardScaler(),
                              SplineTransformer(n_knots=5, degree=3,
                                                extrapolation="constant")), derived),
    ])
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        cols,
        LogisticRegression(C=0.02, max_iter=3000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_et(seed=0):
    return ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=seed,
    )


def _imputer():
    return SimpleImputer(strategy="median", keep_empty_features=True)


def _blend_weights(oofs, y):
    k = oofs.shape[1]

    def loss(z):
        w = np.exp(z - z.max())
        w = w / w.sum()
        return np.mean((oofs @ w - y) ** 2)

    res = minimize(loss, np.zeros(k), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 2000})
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def _clip_finite(x):
    x = np.where(np.isinf(x), np.nan, x)
    return x


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    feats, n_raw = _features(fit_x, feature_names)
    feats = _clip_finite(feats)
    n_all = feats.shape[1]
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    # Out-of-fold predictions to choose the blend weights.
    n_splits = int(min(5, max(2, np.bincount(y).min())))
    oofs = np.zeros((len(y), 4))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, te in skf.split(feats, y):
        lr = _make_lr().fit(feats[tr], y[tr])
        oofs[te, 0] = lr.predict_proba(feats[te])[:, 1]
        gb = _make_gb().fit(feats[tr], y[tr])
        oofs[te, 1] = gb.predict_proba(feats[te])[:, 1]
        imp = _imputer().fit(feats[tr])
        et = _make_et().fit(imp.transform(feats[tr]), y[tr])
        oofs[te, 2] = et.predict_proba(imp.transform(feats[te]))[:, 1]
        gam = _make_gam(n_raw, n_all).fit(feats[tr], y[tr])
        oofs[te, 3] = gam.predict_proba(feats[te])[:, 1]
    w = _blend_weights(oofs, y)

    lr = _make_lr().fit(feats, y)
    gbs = [_make_gb(seed).fit(feats, y) for seed in range(3)]
    imp = _imputer().fit(feats)
    et = _make_et().fit(imp.transform(feats), y)
    et.set_params(n_jobs=1)
    gam = _make_gam(n_raw, n_all).fit(feats, y)
    return {"const": None, "w": w, "lr": lr, "gbs": gbs, "imp": imp, "et": et,
            "gam": gam, "base": base}


def predict(model, x, feature_names):
    n = len(x)
    if model["const"] is not None:
        return np.full(n, model["const"])
    feats = _clip_finite(_features(x, feature_names)[0])
    p_lr = model["lr"].predict_proba(feats)[:, 1]
    p_gb = np.mean([g.predict_proba(feats)[:, 1] for g in model["gbs"]], axis=0)
    p_et = model["et"].predict_proba(model["imp"].transform(feats))[:, 1]
    w = model["w"]
    p_gam = model["gam"].predict_proba(feats)[:, 1]
    p = w[0] * p_lr + w[1] * p_gb + w[2] * p_et + w[3] * p_gam
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
