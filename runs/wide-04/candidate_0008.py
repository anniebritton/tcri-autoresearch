"""Rapid-intensification probability: blend of gradient boosting and a SHIPS-RII-style logistic model.

Both models see physically motivated derived predictors (intensity trend, potential
intensity deficit, shear components, IR convective trends, seasonal and shear-heading
harmonics, and a SHIPS-RII-style favourable-threshold count) alongside the raw columns. The boosted model uses
all columns with native NaN handling; the logistic model uses a compact, imputed and
standardized predictor set that is known to carry most of the RI signal. The boosted
component is a bag of five seeds (different early-stopping splits and feature subsamples)
to reduce variance. The two components are combined by a logistic stacker fit on
five-fold out-of-fold logits, which learns the blend weights and recalibrates jointly.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LINEAR_COLS = [
    "init_intensity_kt", "dv12", "dv6", "pot", "pot_sq", "SHDC_h+000", "SHRD_h+000",
    "SHRS_h+000", "RHLO_h+000", "RHMD_h+000", "NOHC_h+000", "DSST_h+000", "VMPI_h+000",
    "D200_h+000", "Z850_h+000", "IRM1_p03", "IRM1_p09", "IRM1_p11", "IRM1_p02",
    "IRM1_p16", "EPOS_h+000", "TWXC_h+000", "PW01_h+000", "PW19_h+000", "G200_h+000",
    "init_lat", "basin_is_al", "land_log", "vmax_sq",
    "ir_cold_trend", "ir_core_trend", "dv12_x_pot", "doy_cos", "doy_sin",
    "shear_cos", "shear_sin", "ohc_log", "ri_count",
]


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    u = _col(x, names, "U20C_h+000")
    v = _col(x, names, "V20C_h+000")
    land = _col(x, names, "distance_to_land_km")
    ir_mean = _col(x, names, "IRM1_p02")
    ir_mean3 = _col(x, names, "IRM3_p02")
    shdc = _col(x, names, "SHDC_h+000")
    sddc = _col(x, names, "SDDC_h+000")
    doy = _col(x, names, "day_of_year")
    ohc = _col(x, names, "NOHC_h+000")
    # SHIPS-RII-style count of favourable thresholds (NaN comparisons count as unfavourable).
    with np.errstate(invalid="ignore"):
        ri_count = (
            ((v0 - v12) >= 10).astype(float)
            + (shdc < 100).astype(float)
            + ((vmpi - v0) > 60).astype(float)
            + (_col(x, names, "RHLO_h+000") > 70).astype(float)
            + (ohc > 50).astype(float)
            + (_col(x, names, "IRM1_p09") > 50).astype(float)
            + (_col(x, names, "IRM1_p03") < 150).astype(float)
        )
    extra = {
        "dv12": v0 - v12,
        "dv6": v0 - v6,
        "pot": vmpi - v0,
        "pot_sq": (vmpi - v0) ** 2 / 100.0,
        "vmax_sq": v0 ** 2 / 100.0,
        "land_log": np.log1p(np.clip(land, 0, None)),
        "shear_uv": np.hypot(u, v),
        "ir_trend": ir_mean - ir_mean3,
        "shear_x_pot": shdc * (vmpi - v0) / 1000.0,
        "ir_cold_trend": _col(x, names, "IRM1_p09") - _col(x, names, "IRM3_p09"),
        "ir_core_trend": _col(x, names, "IRM1_p16") - _col(x, names, "IRM3_p16"),
        "dv12_x_pot": (v0 - v12) * (vmpi - v0) / 100.0,
        "doy_cos": np.cos(2 * np.pi * (doy - 250.0) / 365.25),
        "doy_sin": np.sin(2 * np.pi * (doy - 250.0) / 365.25),
        "shear_cos": np.cos(np.deg2rad(sddc)) * shdc / 10.0,
        "shear_sin": np.sin(np.deg2rad(sddc)) * shdc / 10.0,
        "ohc_log": np.log1p(np.clip(ohc, 0, None)),
        "ri_count": ri_count,
    }
    full_names = names + list(extra)
    full = np.column_stack([x] + [extra[k] for k in extra])
    return full, full_names


class Model:
    def __init__(self, gbm, lin, lin_idx, base, stack=None):
        self.gbm = gbm
        self.lin = lin
        self.lin_idx = lin_idx
        self.base = base
        self.stack = stack


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _make_gbm(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=600,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        scoring="neg_brier_score",
        random_state=seed,
    )


def _make_lin():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def _fit_stack(full, y, lin_idx):
    """Out-of-fold logits of both components, then a lightly regularized logistic stacker."""
    if int(y.sum()) < 10 or int(len(y) - y.sum()) < 10:
        return None
    oof = np.zeros((len(y), 2))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(folds.split(full, y)):
        ps = [_make_gbm(100 + 10 * k + s).fit(full[tr], y[tr]).predict_proba(full[te])[:, 1]
              for s in range(2)]
        oof[te, 0] = _logit(np.mean(ps, axis=0))
        oof[te, 1] = _logit(_make_lin().fit(full[tr][:, lin_idx], y[tr])
                            .predict_proba(full[te][:, lin_idx])[:, 1])
    stack = LogisticRegression(C=1.0, max_iter=1000)
    stack.fit(oof, y)
    w = stack.coef_.ravel()
    if not np.all(np.isfinite(w)) or w.min() < -0.2 or w.sum() < 0.3:
        return None
    return stack


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
    full, full_names = _features(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2:
        return Model(None, None, [], base)

    gbm = []
    for seed in range(5):
        member = _make_gbm(seed)
        member.fit(full, y)
        gbm.append(member)

    lin_idx = [full_names.index(c) for c in LINEAR_COLS if c in full_names]
    lin = None
    if lin_idx:
        xl = full[:, lin_idx]
        keep = [i for i, j in enumerate(lin_idx) if np.isfinite(xl[:, i]).any()]
        lin_idx = [lin_idx[i] for i in keep]
        if lin_idx:
            lin = _make_lin()
            lin.fit(full[:, lin_idx], y)
    stack = None
    if lin is not None:
        try:
            stack = _fit_stack(full, y, lin_idx)
        except ValueError:
            stack = None
    return Model(gbm, lin, lin_idx, base, stack)


def predict(model, x, feature_names):
    full, _ = _features(x, feature_names)
    n = len(full)
    if model.gbm is None:
        return np.full(n, model.base)
    p = np.mean([m.predict_proba(full)[:, 1] for m in model.gbm], axis=0)
    if model.lin is not None:
        p_lin = model.lin.predict_proba(full[:, model.lin_idx])[:, 1]
        stack = model.stack
        if stack is not None:
            z = np.column_stack([_logit(p), _logit(p_lin)])
            p = stack.predict_proba(z)[:, 1]
        else:
            p = 0.6 * p + 0.4 * p_lin
    p = np.where(np.isfinite(p), p, model.base)
    return np.clip(p, 0.001, 0.999)
