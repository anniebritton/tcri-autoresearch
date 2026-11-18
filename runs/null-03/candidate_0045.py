"""Rapid-intensification probability: blend of a cross-validated additive (spline)
logistic model on SHIPS-RII-style physical predictors and a shallow gradient-boosted tree model on all
columns plus the same engineered predictors, including the convective trend between
the two GOES images and a SHIPS-RII-style favourable-threshold count. The boosted
model also receives the GAM's out-of-fold logit as a stacked input. The number of
boosting iterations and the GAM/boosting blend weight are chosen by out-of-fold Brier.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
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


def _make_gb(seed, max_iter=300):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=max_iter,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _tune_blend(full, y, gam_logit, max_iter=700):
    """Choose the boosting length and the GAM/boosting blend weight by out-of-fold Brier.

    The trees are fitted on four folds and scored on the fifth at every boosting stage;
    the GAM side uses its own out-of-fold probabilities, so both blend inputs are honest.
    Ties fall back towards the previously used 300 iterations and 50/50 weight.
    """
    stages = np.arange(50, max_iter + 1, 25)
    oof = np.zeros((len(stages), len(y)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    for k, (tr, te) in enumerate(folds.split(full, y)):
        gb = _make_gb(k, max_iter).fit(full[tr], y[tr])
        for i, p in enumerate(gb.staged_predict_proba(full[te]), start=1):
            if i in stages:
                oof[np.searchsorted(stages, i), te] = p[:, 1]
    p_lr = 1.0 / (1.0 + np.exp(-gam_logit))
    weights = np.linspace(0.0, 1.0, 11)
    best = (np.inf, 300, 0.5)
    for j, n in enumerate(stages):
        for w in weights:
            b = np.mean((w * p_lr + (1.0 - w) * oof[j] - y) ** 2)
            # Small penalty for moving away from the old defaults guards against noise.
            b += 1e-6 * (abs(n - 300) / 100.0 + abs(w - 0.5) * 10.0)
            if b < best[0]:
                best = (b, int(n), float(w))
    return best[1], best[2]


def fit(fit_x, fit_y, feature_names):
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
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
    n_iter, w_lr = 300, 0.5
    if fold_gams:
        n_iter, w_lr = _tune_blend(full, y, gam_logit)
    gbs = [_make_gb(seed, n_iter).fit(full, y) for seed in (0, 1, 2, 3, 4)]
    return {
        "lr": lr, "fold_gams": fold_gams, "gbs": gbs, "w_lr": w_lr,
        "names": list(feature_names),
    }


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    eng = _lr_features(x, feature_names)
    p_lr = model["lr"].predict_proba(eng)[:, 1]
    fold_gams = model.get("fold_gams") or []
    if fold_gams:
        stacked = np.mean([_logit(m.predict_proba(eng)[:, 1]) for m in fold_gams], axis=0)
    else:
        stacked = _logit(p_lr)
    full = _full(x, eng, stacked)
    p_gb = np.mean([g.predict_proba(full)[:, 1] for g in model["gbs"]], axis=0)
    w = model.get("w_lr", 0.5)
    p = w * p_lr + (1.0 - w) * p_gb
    return np.clip(np.nan_to_num(p, nan=0.05), 0.0, 1.0)
