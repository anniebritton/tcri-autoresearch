"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

The GBM sees the raw SHIPS-style predictors plus physically motivated derived features
(intensity trend, potential intensity headroom, shear, inner-core convection); the
logistic model is an additive spline model on a compact SHIPS-RII-style predictor set.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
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
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    pw = _col(x, names, "PW01_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")
    ir3_sd = _col(x, names, "IRM3_p03") / 10.0
    ir3_cold = _col(x, names, "IRM3_p09")
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    ir1_core = _col(x, names, "IRM1_p16") / 10.0
    ir3_core = _col(x, names, "IRM3_p16") / 10.0
    ir1_mean = _col(x, names, "IRM1_p02") / 10.0
    ir3_mean = _col(x, names, "IRM3_p02") / 10.0
    ir1_p50 = _col(x, names, "IRM1_p10")
    ir3_p50 = _col(x, names, "IRM3_p10")
    d200 = _col(x, names, "D200_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    ir1_warm = _col(x, names, "IRM1_p12") / 10.0
    ir1_eye = _col(x, names, "IRM1_p13") / 10.0
    ir1_ring = _col(x, names, "IRM1_p15") / 10.0
    ir3_warm = _col(x, names, "IRM3_p12") / 10.0
    ir3_ring = _col(x, names, "IRM3_p15") / 10.0
    ir1_p60 = _col(x, names, "IRM1_p11")
    ir3_p60 = _col(x, names, "IRM3_p11")
    pw_dry_up = _col(x, names, "PW19_h+000")

    pot = vmpi - v0
    d6 = v0 - v6
    d12 = v0 - v12
    extra = np.column_stack([
        pot,
        np.clip(pot, 0, None) / np.maximum(vmpi, 1.0),
        d6,
        d12,
        np.where(np.isnan(d12), d6 * 2.0, d12),
        shdc * pot,
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        rhmd - rhlo,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        ir_sd,
        ir_cold,
        pw,
        np.log1p(np.clip(land, 0, None)),
        (v0 >= 35) & (v0 <= 110),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.abs(lat),
        ir3_sd,
        ir3_cold,
        np.log1p(np.clip(shgc, 0, None)),
        shdc * (rhmd - rhlo),
        # Recent convective trend (1.5 h vs 3 h image): cooling and expanding cold cloud
        # near the core often precede rapid intensification.
        ir1_core - ir3_core,
        ir1_mean - ir3_mean,
        ir1_p50 - ir3_p50,
        ir1_core,
        d200,
        epos,
        np.clip(pot, 0, None) * ir1_p50 / 100.0,
        np.clip(pot, 0, None) / (1.0 + np.clip(shdc, 0, None)),
        # Eye signature: a warm centre inside a cold ring marks an organised inner core,
        # and a strengthening contrast between images marks one that is forming.
        ir1_warm - ir1_ring,
        ir1_eye - ir1_core,
        (ir1_warm - ir1_ring) - (ir3_warm - ir3_ring),
        ir1_p60 - ir3_p60,
        pw_dry_up,
    ]).astype(np.float64)
    return np.hstack([x, extra])


def _make_gbm(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=350,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _core(x, feature_names):
    """Compact SHIPS-RII-style predictor set for the additive logistic model.

    The full ~175-column logistic fit is dominated by noisy, collinear columns; the
    operational RII scheme gets most of its skill from these few predictors.
    """
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    d6 = v0 - _col(x, names, "intensity_6h_before_kt")
    d12 = v0 - _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    ir1_warm = _col(x, names, "IRM1_p12") / 10.0
    ir1_ring = _col(x, names, "IRM1_p15") / 10.0
    return np.column_stack([
        np.where(np.isnan(d12), d6 * 2.0, d12),
        v0,
        vmpi - v0,
        _col(x, names, "SHDC_h+000") / 10.0,
        _col(x, names, "D200_h+000") / 10.0,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "IRM1_p03") / 10.0,
        _col(x, names, "IRM1_p08"),
        np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)),
        _col(x, names, "PW19_h+000"),
        _col(x, names, "EPOS_h+000") / 10.0,
        ir1_warm - ir1_ring,
        _col(x, names, "init_lat"),
    ])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=3000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stacker(z, c, y):
    """Fit a logistic stacker on out-of-fold logits of the GBM and the logistic model.

    This both weights the two models and recalibrates the combined probability, which
    matters for the Brier score when the base rate is low.
    """
    if y.sum() < 20 or (len(y) - y.sum()) < 20:
        return None
    oof_g = np.zeros(len(y))
    oof_l = np.zeros(len(y))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(folds.split(z, y)):
        oof_g[te] = _make_gbm(k).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        oof_l[te] = _make_lr().fit(c[tr], y[tr]).predict_proba(c[te])[:, 1]
    s = np.column_stack([_logit(oof_g), _logit(oof_l)])
    return LogisticRegression(C=1.0, max_iter=1000).fit(s, y)


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    c = _core(fit_x, feature_names)
    stack = _stacker(z, c, y)
    gbms = [_make_gbm(seed).fit(z, y) for seed in range(5)]
    lr = _make_lr().fit(c, y)
    return {"gbms": gbms, "lr": lr, "stack": stack}


def predict(model, x, feature_names):
    z = _features(x, feature_names)
    p_gbm = np.mean([g.predict_proba(z)[:, 1] for g in model["gbms"]], axis=0)
    p_lr = model["lr"].predict_proba(_core(x, feature_names))[:, 1]
    stack = model["stack"]
    p_blend = 0.6 * p_gbm + 0.4 * p_lr
    if stack is None:
        return np.clip(p_blend, 0.0, 1.0)
    p_stack = stack.predict_proba(np.column_stack([_logit(p_gbm), _logit(p_lr)]))[:, 1]
    # Half stacker, half fixed blend, to hedge against noise in the stacker fit.
    p = 0.5 * p_stack + 0.5 * p_blend
    return np.clip(p, 0.0, 1.0)
