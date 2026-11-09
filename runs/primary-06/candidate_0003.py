"""Rapid-intensification probability: logistic regression on SHIPS-RII-style predictors
blended with a seed-bagged, regularised gradient-boosted tree model and a random forest
on all columns plus derived ones; the three are combined by a logistic stacker fit on contiguous-block
out-of-fold logits.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Curated predictors in the spirit of the operational SHIPS rapid-intensification index.
LINEAR_RAW = [
    "SHDC_h+000", "SHRD_h+000", "SHRG_h+000", "RHLO_h+000", "RHMD_h+000",
    "D200_h+000", "Z850_h+000", "NOHC_h+000", "COHC_h+000", "NSST_h+000",
    "DSST_h+000", "VMPI_h+000", "EPOS_h+000", "ENEG_h+000", "TWXC_h+000",
    "IRM1_p03", "IRM1_p08", "IRM1_p09", "IRM1_p10", "IRM1_p13", "IRM1_p16",
    "PW01_h+000", "PW14_h+000", "PW19_h+000", "VMFX_h+000", "O500_h+000",
    "TGRD_h+000", "U200_h+000", "init_intensity_kt", "init_lat",
    "basin_is_al", "distance_to_land_km", "T200_h+000",
]


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _derived(x, names):
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = _col(x, names, "VMPI_h+000") - v0
    ir_change = _col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02")
    land = _col(x, names, "distance_to_land_km")
    return np.column_stack([
        dv12,
        dv6,
        pot,
        v0 ** 2 / 100.0,
        ir_change,
        np.log1p(np.clip(land, 0, None)),
        _col(x, names, "SHDC_h+000") * _col(x, names, "RHMD_h+000") / 100.0,
        np.cos(2.0 * np.pi * _col(x, names, "day_of_year") / 365.25),
        np.sin(2.0 * np.pi * _col(x, names, "day_of_year") / 365.25),
        _col(x, names, "IRM1_p09") - _col(x, names, "IRM3_p09"),
        _col(x, names, "IRM1_p16") - _col(x, names, "IRM3_p16"),
    ])


def _linear_features(x, names):
    raw = np.column_stack([_col(x, names, n) for n in LINEAR_RAW])
    return np.column_stack([raw, _derived(x, names)])


def _tree_features(x, names):
    return np.column_stack([x, _derived(x, names)])


GBM_SEEDS = (0, 1, 2, 3, 4)


def _fit_lin(xl, y):
    lin = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=5000),
    )
    return lin.fit(xl, y)


def _fit_gbm(xt, y, seeds=GBM_SEEDS):
    models = []
    for seed in seeds:
        gbm = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=False,
            random_state=seed,
        )
        models.append(gbm.fit(xt, y))
    return models


def _gbm_proba(models, xt):
    return np.mean([m.predict_proba(xt)[:, 1] for m in models], axis=0)


def _fit_rf(xt, y, n_estimators=400):
    rf = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=10,
            max_features=0.2,
            n_jobs=-1,
            random_state=0,
        ),
    )
    return rf.fit(xt, y)


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _stack_inputs(p_lin, p_gbm, p_rf):
    return np.column_stack([_logit(p_lin), _logit(p_gbm), _logit(p_rf)])


def _fit_stacker(xl, xt, y):
    """Fit a logistic stacker on out-of-fold logits of both models, which both weights
    the components and recalibrates the blend; returns None if folds are degenerate."""
    p_lin = np.full(len(y), np.nan)
    p_gbm = np.full(len(y), np.nan)
    p_rf = np.full(len(y), np.nan)
    # Unshuffled folds keep neighbouring (same-storm) rows together, limiting optimism.
    for tr, te in KFold(n_splits=5, shuffle=False).split(xl):
        if y[tr].min() == y[tr].max():
            return None
        p_lin[te] = _fit_lin(xl[tr], y[tr]).predict_proba(xl[te])[:, 1]
        p_gbm[te] = _gbm_proba(_fit_gbm(xt[tr], y[tr], seeds=(0, 1)), xt[te])
        p_rf[te] = _fit_rf(xt[tr], y[tr], n_estimators=200).predict_proba(xt[te])[:, 1]
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    z = _stack_inputs(p_lin, p_gbm, p_rf)
    stacker.fit(z, y)
    p_stack = stacker.predict_proba(z)[:, 1]
    p_avg = (p_lin + p_gbm + p_rf) / 3.0
    # Fall back to a plain average if stacking does not help out of fold.
    if np.mean((p_stack - y) ** 2) > np.mean((p_avg - y) ** 2):
        return None
    return stacker


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=int)
    if y.min() == y.max():
        return {"const": float(y.mean())}

    xl = _linear_features(fit_x, names)
    keep = ~np.all(np.isnan(xl), axis=0)
    xl = xl[:, keep]
    xt = _tree_features(fit_x, names)

    stacker = _fit_stacker(xl, xt, y)
    lin = _fit_lin(xl, y)
    gbm = _fit_gbm(xt, y)
    rf = _fit_rf(xt, y)
    return {"names": names, "keep": keep, "lin": lin, "gbm": gbm, "rf": rf,
            "stacker": stacker}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    names = list(feature_names)
    p_lin = model["lin"].predict_proba(_linear_features(x, names)[:, model["keep"]])[:, 1]
    xt = _tree_features(x, names)
    p_gbm = _gbm_proba(model["gbm"], xt)
    p_rf = model["rf"].predict_proba(xt)[:, 1]
    if model["stacker"] is None:
        p = (p_lin + p_gbm + p_rf) / 3.0
    else:
        p = model["stacker"].predict_proba(_stack_inputs(p_lin, p_gbm, p_rf))[:, 1]
    return np.clip(p, 0.0, 1.0)
