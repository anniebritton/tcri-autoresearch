"""Rapid-intensification probability: LightGBM boosted from a logistic baseline.

Physically motivated features in the spirit of SHIPS-RII (intensity trend, potential
intensity gap, shear, moisture, ocean heat, inner-core IR) are added to the raw
predictors. A regularised gradient-boosted model whose tree count is chosen by
cross-validation is boosted on top of the log-odds of an L2 logistic regression on a
compact predictor set.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
    ])
    return np.hstack([x.astype(np.float64), extra])


# Physically expected sign of each engineered column's effect on RI probability
# (0 = unconstrained), in the order they are stacked in _engineer.
_EXTRA_MONO = [1, 1, 1, 1, 0, 1, 1, 0, 0, -1, 1, 0, 0, -1, 1, 0, 0]
# Raw columns with a well-established one-signed effect.
_RAW_MONO = {"SHDC_h+000": -1, "SHRD_h+000": -1, "RHMD_h+000": 1, "RHLO_h+000": 1,
             "NOHC_h+000": 1, "distance_to_land_km": 1}


def _monotone(feature_names):
    names = list(feature_names)
    return [_RAW_MONO.get(n, 0) for n in names] + list(_EXTRA_MONO)


_LR_NAMES = [
    "init_intensity_kt", "VMPI_h+000", "SHDC_h+000", "SHRD_h+000", "RHLO_h+000",
    "RHMD_h+000", "NOHC_h+000", "D200_h+000", "IRM1_p03", "IRM1_p08", "IRM1_p02",
    "PW01_h+000", "TWXC_h+000", "Z850_h+000", "U200_h+000", "EPOS_h+000",
    "distance_to_land_km", "basin_is_al",
]


def _lr_matrix(x, feature_names):
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    cols = [_col(x, names, n) for n in _LR_NAMES]
    dv12 = v0 - _col(x, names, "intensity_12h_before_kt")
    pot = _col(x, names, "VMPI_h+000") - v0
    # SHIPS-RII-style count of predictors on the favourable side of their RI threshold.
    favourable = np.column_stack([
        dv12 >= 10, _col(x, names, "SHDC_h+000") <= 100, _col(x, names, "RHLO_h+000") >= 70,
        pot >= 50, _col(x, names, "NOHC_h+000") >= 50, _col(x, names, "IRM1_p03") <= 120,
        _col(x, names, "D200_h+000") >= 0,
    ]).astype(np.float64)
    cols += [dv12, pot, np.clip(pot, 0, None) ** 0.5, v0 ** 2 / 100.0,
             np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
             favourable.sum(axis=1)]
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


def _make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(fit_x, fit_y, feature_names):
    """Boost LightGBM from a logistic-regression baseline: the trees learn only the
    nonlinear residual on top of the linear log-odds (out-of-fold during training)."""
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int).reshape(-1)
    xe = _engineer(x, feature_names)
    xe[~np.isfinite(xe)] = np.nan
    xl = _lr_matrix(x, feature_names)
    params = dict(_LGB_PARAMS, monotone_constraints=_monotone(feature_names))
    n_pos = int(y.sum())
    base = float(np.clip(np.mean(y), 1e-4, 1 - 1e-4))

    lr = None
    offset = np.full(len(y), _logit(base))
    if n_pos >= 2 and n_pos < len(y) - 1:
        lr = _make_lr().fit(xl, y)
        skf = StratifiedKFold(n_splits=min(5, n_pos), shuffle=True, random_state=1)
        for tr, va in skf.split(xl, y):
            offset[va] = _make_lr().fit(xl[tr], y[tr]).decision_function(xl[va])
    elif 0 < n_pos < len(y):
        lr = _make_lr().fit(xl, y)

    # Choose the number of boosting rounds by stratified CV with early stopping.
    best_iters = []
    n_splits = 5 if n_pos >= 10 else 2
    if n_pos >= 2 and n_pos < len(y) - 1:
        skf = StratifiedKFold(n_splits=min(n_splits, n_pos), shuffle=True, random_state=0)
        for tr, va in skf.split(xe, y):
            m = lgb.LGBMClassifier(n_estimators=2000, random_state=0, **params)
            m.fit(xe[tr], y[tr], init_score=offset[tr], eval_set=[(xe[va], y[va])],
                  eval_init_score=[offset[va]], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            best_iters.append(max(int(m.best_iteration_ or 20), 20))
    n_est = int(np.median(best_iters) * 1.1) if best_iters else 100

    gbms = []
    for seed in range(5):
        m = lgb.LGBMClassifier(n_estimators=n_est, random_state=seed, **params)
        m.fit(xe, y, init_score=offset)
        gbms.append(m)

    return {"gbms": gbms, "lr": lr, "base": base}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    xe = _engineer(x, feature_names)
    xe[~np.isfinite(xe)] = np.nan
    if model["lr"] is not None:
        z = model["lr"].decision_function(_lr_matrix(x, feature_names))
    else:
        z = np.full(x.shape[0], _logit(model["base"]))
    z = z + np.mean([m.predict(xe, raw_score=True) for m in model["gbms"]], axis=0)
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
