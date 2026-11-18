"""Rapid-intensification probability: blend of a cross-validated additive (spline)
logistic model on SHIPS-RII-style physical predictors and a shallow gradient-boosted tree model on all
columns plus the same engineered predictors, including the convective trend between
the two GOES images and a SHIPS-RII-style favourable-threshold count. The boosted
model also receives the GAM's out-of-fold logit as a stacked input. The 50/50 blend is
then recalibrated with a Platt slope and intercept fitted on out-of-fold blend predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineered(x, feature_names):
    """Physically motivated predictors, converted to natural units."""
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_sd = np.where(np.isnan(ir_sd), _col(x, names, "IRM3_p03") / 10.0, ir_sd)
    ir_p30 = _col(x, names, "IRM1_p08")
    ir_p30 = np.where(np.isnan(ir_p30), _col(x, names, "IRM3_p08"), ir_p30)
    ir_mean = _col(x, names, "IRM1_p16") / 10.0
    ir_mean = np.where(np.isnan(ir_mean), _col(x, names, "IRM3_p16") / 10.0, ir_mean)
    d200 = _col(x, names, "D200_h+000") / 10.0
    z850 = _col(x, names, "Z850_h+000") / 10.0
    eneg = _col(x, names, "ENEG_h+000") / 10.0
    lat = np.abs(_col(x, names, "init_lat"))
    land = _col(x, names, "distance_to_land_km")
    land_c = np.clip(land, -100.0, 500.0)
    basin = _col(x, names, "basin_is_al")
    pw = _col(x, names, "PW21_h+000") / 10.0
    tgrd = _col(x, names, "TGRD_h+000")
    # Convective trend between the two GOES images (IRM3 ~3 h, IRM1 ~1.5 h before t=0):
    # cooling cloud tops and a growing cold-cloud area precede rapid intensification.
    d_mean = (_col(x, names, "IRM1_p16") - _col(x, names, "IRM3_p16")) / 10.0
    d_min = (_col(x, names, "IRM1_p15") - _col(x, names, "IRM3_p15")) / 10.0
    d_p50 = _col(x, names, "IRM1_p10") - _col(x, names, "IRM3_p10")
    d_core = (_col(x, names, "IRM1_p13") - _col(x, names, "IRM3_p13")) / 10.0
    accel = dv6 - (v6 - v12)
    # SHIPS-RII-style count of favourable thresholds (NaN comparisons count as unfavourable).
    with np.errstate(invalid="ignore"):
        ri_count = (
            (dv12 >= 10).astype(float) + (shdc <= 10).astype(float)
            + (pot >= 50).astype(float) + (rhlo >= 70).astype(float)
            + (ohc >= 60).astype(float) + (ir_sd <= 12).astype(float)
            + (d200 >= 3).astype(float) + (ir_p30 >= 60).astype(float)
        )
    return np.column_stack([
        v0, v0 ** 2 / 100.0, dv12, np.clip(dv12, 0, None), dv6, pot, np.clip(pot, 0, None),
        shdc, shrd, np.log1p(np.clip(shdc, 0, None)), rhlo, rhmd, ohc, sst,
        ir_sd, ir_p30, ir_mean, d200, z850, eneg, lat, land_c, basin, pw, tgrd,
        pot * np.clip(shdc, 0, None) / 100.0,
        d_mean, d_min, d_p50, d_core, accel, ri_count,
    ])


def _lr_features(x, feature_names):
    e = _engineered(x, feature_names)
    return np.where(np.isfinite(e), e, np.nan)


def _make_gam(n):
    # Additive (GAM-style) logistic model: each predictor enters through a cubic
    # B-spline on its quantile scale, so non-monotone responses such as the
    # mid-intensity peak in RI frequency are captured; the ridge strength is
    # chosen by cross-validated log loss.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileTransformer(n_quantiles=min(200, n), output_distribution="uniform"),
        SplineTransformer(n_knots=5, degree=3, knots="uniform"),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_log_loss", max_iter=3000,
            l1_ratios=(0.0,), use_legacy_attributes=False,
        ),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _oof_gam_logit(eng, y):
    """Out-of-fold GAM logit, so the boosted model sees an honest stacked input.

    Also returns the fold models, whose averaged logit is used as the stacked input at
    prediction time so it has the same spread as the out-of-fold logit the trees saw.
    """
    out = np.zeros(len(y))
    models = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in folds.split(eng, y):
        m = _make_gam(len(tr)).fit(eng[tr], y[tr])
        out[te] = _logit(m.predict_proba(eng[te])[:, 1])
        models.append(m)
    return out, models


def _full(x, eng, gam_logit):
    full = np.column_stack([x, eng, gam_logit])
    return np.where(np.isfinite(full), full, np.nan)


def _fit_stack(fit_x, y, feature_names, seeds):
    eng = _lr_features(fit_x, feature_names)

    lr = _make_gam(len(y)).fit(eng, y)
    fold_gams = []
    if y.min() != y.max() and min(np.bincount(y)) >= 25:
        gam_logit, fold_gams = _oof_gam_logit(eng, y)
    else:
        gam_logit = _logit(lr.predict_proba(eng)[:, 1])

    # The boosted trees get the GAM logit as an extra input, so their splits model
    # interactions and corrections on top of the additive fit rather than relearning it.
    full = _full(fit_x, eng, gam_logit)
    gbs = []
    for seed in seeds:
        gb = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=300,
            max_leaf_nodes=8,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=False,
            random_state=seed,
        )
        gbs.append(gb.fit(full, y))
    return {"lr": lr, "fold_gams": fold_gams, "gbs": gbs}


def _predict_stack(model, x, feature_names):
    eng = _lr_features(x, feature_names)
    p_lr = model["lr"].predict_proba(eng)[:, 1]
    fold_gams = model.get("fold_gams") or []
    if fold_gams:
        stacked = np.mean([_logit(m.predict_proba(eng)[:, 1]) for m in fold_gams], axis=0)
    else:
        stacked = _logit(p_lr)
    full = _full(x, eng, stacked)
    p_gb = np.mean([g.predict_proba(full)[:, 1] for g in model["gbs"]], axis=0)
    return 0.5 * p_lr + 0.5 * p_gb


def _recalibration(fit_x, y, feature_names):
    """Platt-style (slope, intercept) on the logit of the out-of-fold blended probability.

    Averaging two probabilities pulls the blend towards the base rate, so the stacked
    blend is typically under-confident; a refit slope above one corrects that.
    """
    if y.min() == y.max() or min(np.bincount(y)) < 100:
        return 1.0, 0.0
    oof = np.zeros(len(y))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    for tr, te in folds.split(fit_x, y):
        m = _fit_stack(fit_x[tr], y[tr], feature_names, seeds=(0, 1))
        oof[te] = _predict_stack(m, fit_x[te], feature_names)
    z = _logit(np.nan_to_num(oof, nan=float(y.mean())))
    cal = LogisticRegression(C=100.0, max_iter=1000).fit(z[:, None], y)
    slope, intercept = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    # Guard against a degenerate fit: keep the map monotone and near the identity.
    if not (np.isfinite(slope) and np.isfinite(intercept)) or not 0.5 <= slope <= 2.0:
        return 1.0, 0.0
    return slope, intercept


def fit(fit_x, fit_y, feature_names):
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    model = _fit_stack(fit_x, y, feature_names, seeds=(0, 1, 2, 3, 4))
    model["cal"] = _recalibration(fit_x, y, feature_names)
    model["names"] = list(feature_names)
    return model


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    p = _predict_stack(model, x, feature_names)
    slope, intercept = model.get("cal", (1.0, 0.0))
    z = slope * _logit(np.nan_to_num(p, nan=0.05)) + intercept
    p = 1.0 / (1.0 + np.exp(-z))
    return np.clip(np.nan_to_num(p, nan=0.05), 0.0, 1.0)
