"""Rapid-intensification probability: LightGBM + logistic regression blend.

Physically motivated features in the spirit of SHIPS-RII (intensity trend, potential
intensity gap, shear, moisture, ocean heat, inner-core IR) are added to the raw
predictors. Three monotone-constrained gradient-boosted ensembles (deep, shallow and
extremely-randomised-split) whose tree counts are chosen by
cross-validation are averaged and blended with an L2 logistic regression on a compact
predictor set whose regularisation strength is chosen by cross-validated Brier score.
Short-term IR trends (1.5 h vs 3 h images) and intensity acceleration add convective-burst signal.
Generalised (all-level) shear, a SHIPS-RII predictor, is constrained and used in the logistic model.
The tree/logistic blend weight is chosen by out-of-fold Brier score, shrunk toward 0.7.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(x.shape[0], np.nan)


def _engineer(x, feature_names):
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    d200 = _col(x, names, "D200_h+000")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p08")
    ir_cold3 = _col(x, names, "IRM3_p08")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    pw19 = _col(x, names, "PW19_h+000")
    ir_eye = (_col(x, names, "IRM1_p12") - _col(x, names, "IRM1_p15")) / 10.0
    ir_vcold_tr = _col(x, names, "IRM1_p10") - _col(x, names, "IRM3_p10")
    ir_sd_tr = (_col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03")) / 10.0
    ir_core_tr = (_col(x, names, "IRM1_p16") - _col(x, names, "IRM3_p16")) / 10.0

    dv12 = v0 - v12
    dv6 = v0 - v6
    pot = vmpi - v0
    extra = np.column_stack([
        dv12,
        dv6,
        pot,
        np.clip(pot, 0, None) / np.maximum(vmpi, 1.0),
        shdc * np.clip(pot, 0, None),
        np.clip(pot, 0, None) * np.clip(rhmd, 0, 100) / 100.0,
        np.log1p(np.clip(ohc, 0, None)),
        ir_cold - ir_cold3,
        ir_mean - ir_mean3,
        shdc / np.maximum(v0, 10.0),
        np.log1p(np.clip(land, 0, None)),
        np.abs(lat),
        sst,
        shrd,
        rhlo,
        d200,
        ir_sd,
        pw19,
        ir_eye,
        np.clip(dv12, 0, None) * np.clip(pot, 0, None) / 100.0,
        dv6 - (v6 - v12),
        ir_vcold_tr,
        ir_sd_tr,
        ir_core_tr,
    ])
    return np.hstack([x.astype(np.float64), extra])


# Physically expected sign of each engineered column's effect on RI probability
# (0 = unconstrained), in the order they are stacked in _engineer.
_EXTRA_MONO = [1, 1, 1, 1, 0, 1, 1, 0, 0, -1, 1, 0, 0, -1, 1, 0, 0, -1, 0, 1, 0, 0, 0, 0]
# Raw columns with a well-established one-signed effect.
_RAW_MONO = {"SHDC_h+000": -1, "SHRD_h+000": -1, "RHMD_h+000": 1, "RHLO_h+000": 1,
             "NOHC_h+000": 1, "distance_to_land_km": 1, "SHRG_h+000": -1, "SHGC_h+000": -1}


def _monotone(feature_names):
    names = list(feature_names)
    return [_RAW_MONO.get(n, 0) for n in names] + list(_EXTRA_MONO)


_LR_NAMES = [
    "init_intensity_kt", "VMPI_h+000", "SHDC_h+000", "SHRD_h+000", "RHLO_h+000",
    "RHMD_h+000", "NOHC_h+000", "D200_h+000", "IRM1_p03", "IRM1_p08", "IRM1_p02",
    "PW01_h+000", "TWXC_h+000", "Z850_h+000", "U200_h+000", "EPOS_h+000",
    "distance_to_land_km", "basin_is_al", "SHRG_h+000", "SHGC_h+000", "NSST_h+000",
]


def _lr_matrix(x, feature_names):
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    cols = [_col(x, names, n) for n in _LR_NAMES]
    dv12 = v0 - _col(x, names, "intensity_12h_before_kt")
    pot = _col(x, names, "VMPI_h+000") - v0
    ir_eye = (_col(x, names, "IRM1_p12") - _col(x, names, "IRM1_p15")) / 10.0
    cols += [dv12, ir_eye, _col(x, names, "PW19_h+000"), pot, np.clip(pot, 0, None) ** 0.5, v0 ** 2 / 100.0,
             np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
             v0 - _col(x, names, "intensity_6h_before_kt"),
             np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)),
             np.clip(pot, 0, None) * np.clip(_col(x, names, "RHMD_h+000"), 0, 100) / 100.0,
             np.clip(dv12, 0, None) * np.clip(pot, 0, None) / 100.0,
             _col(x, names, "IRM1_p10") - _col(x, names, "IRM3_p10")]
    m = np.column_stack(cols)
    m[~np.isfinite(m)] = np.nan
    return m


_LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=15,
    max_depth=5,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=5.0,
    min_split_gain=0.0,
    verbose=-1,
    n_jobs=4,
    monotone_constraints_method="advanced",
)

# A shallower, more heavily regularised configuration whose near-additive trees
# complement the deeper one; both are averaged to reduce variance.
_LGB_PARAMS_SHALLOW = dict(
    _LGB_PARAMS,
    num_leaves=4,
    max_depth=2,
    min_child_samples=80,
    colsample_bytree=0.4,
    reg_lambda=10.0,
)

# Extremely randomised trees (random split thresholds) at moderate depth: a further
# low-variance, differently-biased member averaged with the two ensembles above.
_LGB_PARAMS_EXTRA = dict(
    _LGB_PARAMS,
    extra_trees=True,
    num_leaves=8,
    max_depth=3,
    min_child_samples=60,
    colsample_bytree=0.5,
    reg_lambda=10.0,
)


def _cv_rounds(xe, y, params):
    """Choose the number of boosting rounds by stratified CV with early stopping.

    Also returns out-of-fold probabilities at the chosen round count (NaN if no CV ran)."""
    best_iters = []
    fold_models = []
    oof = np.full(len(y), np.nan)
    n_pos = int(y.sum())
    n_splits = 5 if n_pos >= 10 else 2
    if n_pos >= 2 and n_pos < len(y) - 1:
        skf = StratifiedKFold(n_splits=min(n_splits, n_pos), shuffle=True, random_state=0)
        for tr, va in skf.split(xe, y):
            m = lgb.LGBMClassifier(n_estimators=3000, random_state=0, **params)
            m.fit(xe[tr], y[tr], eval_set=[(xe[va], y[va])], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            best_iters.append(max(int(m.best_iteration_ or 50), 50))
            fold_models.append((m, va))
    n_est = int(np.median(best_iters) * 1.1) if best_iters else 200
    for m, va in fold_models:
        oof[va] = m.predict_proba(xe[va], num_iteration=n_est)[:, 1]
    return n_est, oof


def _blend_weight(y, oof_gbm, oof_lr, prior=0.7):
    """Pick the tree-ensemble blend weight by out-of-fold Brier, shrunk halfway to the prior."""
    ok = np.isfinite(oof_gbm) & np.isfinite(oof_lr)
    if ok.sum() < 100 or y[ok].sum() < 10:
        return prior
    grid = np.linspace(0.2, 1.0, 17)
    scores = [np.mean((w * oof_gbm[ok] + (1 - w) * oof_lr[ok] - y[ok]) ** 2) for w in grid]
    return 0.5 * prior + 0.5 * float(grid[int(np.argmin(scores))])


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).reshape(-1)
    xe = _engineer(np.asarray(fit_x, dtype=np.float64), feature_names)
    xe[~np.isfinite(xe)] = np.nan
    mono = _monotone(feature_names)
    n_pos = int(y.sum())

    gbms = []
    oofs = []
    for base_params in (_LGB_PARAMS, _LGB_PARAMS_SHALLOW, _LGB_PARAMS_EXTRA):
        params = dict(base_params, monotone_constraints=mono)
        n_est, oof = _cv_rounds(xe, y, params)
        oofs.append(oof)
        group = []
        for seed in range(5):
            m = lgb.LGBMClassifier(n_estimators=n_est, random_state=seed, **params)
            m.fit(xe, y)
            group.append(m)
        gbms.append(group)

    lr = None
    if 0 < n_pos < len(y):
        n_folds = min(5, n_pos, len(y) - n_pos)
        if n_folds >= 2:
            clf = LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=StratifiedKFold(
                n_folds, shuffle=True, random_state=0), scoring="neg_brier_score", max_iter=2000)
        else:
            clf = LogisticRegression(C=0.1, max_iter=2000)
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
        xl = _lr_matrix(np.asarray(fit_x, dtype=np.float64), feature_names)
        lr.fit(xl, y)

    w_gbm = 0.7
    n_splits = 5 if n_pos >= 10 else 2
    if lr is not None and n_pos >= 10 and n_pos < len(y) - 1:
        # Out-of-fold logistic predictions on the same folds as the boosters' CV, at the
        # regularisation strength chosen on the full data.
        c = float(np.ravel(lr[-1].C_)[0]) if hasattr(lr[-1], "C_") else 0.1
        oof_lr = np.full(len(y), np.nan)
        skf = StratifiedKFold(n_splits=min(n_splits, n_pos), shuffle=True, random_state=0)
        for tr, va in skf.split(xl, y):
            p = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=c, max_iter=2000))
            p.fit(xl[tr], y[tr])
            oof_lr[va] = p.predict_proba(xl[va])[:, 1]
        w_gbm = _blend_weight(y, np.mean(oofs, axis=0), oof_lr)

    return {"gbms": gbms, "lr": lr, "base": float(np.mean(y)), "w_gbm": w_gbm}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    xe = _engineer(x, feature_names)
    xe[~np.isfinite(xe)] = np.nan
    p_gbm = np.mean([np.mean([m.predict_proba(xe)[:, 1] for m in group], axis=0)
                     for group in model["gbms"]], axis=0)
    if model["lr"] is not None:
        p_lr = model["lr"].predict_proba(_lr_matrix(x, feature_names))[:, 1]
        p = model["w_gbm"] * p_gbm + (1.0 - model["w_gbm"]) * p_lr
    else:
        p = p_gbm
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
