"""Rapid-intensification probability: logistic regression on SHIPS-RII-style predictors
(with spline terms for key non-monotonic ones) blended with a seed-bagged, regularised gradient-boosted tree model on all columns plus
derived ones; the logistic penalty and boosting length are chosen by contiguous-block
out-of-fold Brier score, and the two are combined by a logistic stacker fit on those
out-of-fold logits.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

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
        v0 / np.clip(_col(x, names, "VMPI_h+000"), 20.0, None),
        _col(x, names, "NSST_h+000") - _col(x, names, "XNST_h+000"),
        _col(x, names, "NOHC_h+000") - _col(x, names, "XOHC_h+000"),
        # Mid-level shear and dry air on the upshear side tilt and ventilate the vortex.
        _col(x, names, "SHRS_h+000"),
        _col(x, names, "PW20_h+000") * _col(x, names, "SHDC_h+000") / 100.0,
        _col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03"),
    ])


def _linear_features(x, names):
    raw = np.column_stack([_col(x, names, n) for n in LINEAR_RAW])
    return np.column_stack([raw, _derived(x, names)])


# Predictors whose RI response is known to be non-monotonic or saturating (intensity,
# potential, shear, mid-level moisture, IR organisation, recent trend); the linear model
# also gets a smooth spline basis for each, making it a regularised additive model.
SPLINE_RAW = ["init_intensity_kt", "SHDC_h+000", "RHMD_h+000", "IRM1_p03", "NOHC_h+000"]
SPLINE_DERIVED = [0, 2]  # dv12, potential intensity minus current intensity


def _spline_columns(keep):
    idx = [LINEAR_RAW.index(n) for n in SPLINE_RAW] + [len(LINEAR_RAW) + i for i in SPLINE_DERIVED]
    # Map original column positions to positions after dropping all-NaN columns.
    pos = np.cumsum(keep) - 1
    return [int(pos[i]) for i in idx if keep[i]]


def _tree_features(x, names):
    return np.column_stack([x, _derived(x, names)])


GBM_SEEDS = (0, 1, 2, 3, 4)


def _fit_lin(xl, y, spline_cols, c=0.1):
    expand = ColumnTransformer(
        [
            ("all", StandardScaler(), list(range(xl.shape[1]))),
            ("spl", make_pipeline(
                SplineTransformer(n_knots=4, degree=3, knots="quantile",
                                  extrapolation="constant"),
                StandardScaler(),
            ), spline_cols),
        ]
    )
    lin = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        expand,
        LogisticRegression(C=c, max_iter=5000),
    )
    return lin.fit(xl, y)


def _fit_gbm(xt, y, seeds=GBM_SEEDS, max_iter=300):
    models = []
    for seed in seeds:
        gbm = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=max_iter,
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


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _stack_inputs(p_lin, p_gbm):
    return np.column_stack([_logit(p_lin), _logit(p_gbm)])


LIN_C_GRID = (0.03, 0.1, 0.3)
GBM_MAX_ITER = 600
GBM_MIN_ITER = 100


def _fit_stacker(xl, xt, y, spline_cols):
    """Use contiguous-block out-of-fold predictions to choose the logistic penalty and the
    number of boosting iterations by Brier score, then fit a logistic stacker on the
    chosen out-of-fold logits, which weights the components and recalibrates the blend.
    Returns (stacker or None, C, n_iter); None if folds are degenerate or stacking does
    not beat a plain average."""
    p_lin = np.full((len(LIN_C_GRID), len(y)), np.nan)
    p_gbm = np.full((GBM_MAX_ITER, len(y)), np.nan)
    # Unshuffled folds keep neighbouring (same-storm) rows together, limiting optimism.
    for tr, te in KFold(n_splits=5, shuffle=False).split(xl):
        if y[tr].min() == y[tr].max():
            return None, 0.1, 300
        for k, c in enumerate(LIN_C_GRID):
            p_lin[k, te] = _fit_lin(xl[tr], y[tr], spline_cols, c).predict_proba(xl[te])[:, 1]
        models = _fit_gbm(xt[tr], y[tr], seeds=(0, 1), max_iter=GBM_MAX_ITER)
        staged = [np.array([p[:, 1] for p in m.staged_predict_proba(xt[te])]) for m in models]
        p_gbm[:, te] = np.mean(staged, axis=0)
    best_c = int(np.argmin(np.mean((p_lin - y) ** 2, axis=1)))
    gbm_brier = np.mean((p_gbm - y) ** 2, axis=1)
    # Smooth the Brier curve over iterations so the choice is not driven by noise.
    smooth = np.convolve(gbm_brier, np.ones(25) / 25.0, mode="same")
    smooth[:12] = gbm_brier[:12]
    smooth[-12:] = gbm_brier[-12:]
    n_iter = int(np.clip(np.argmin(smooth[GBM_MIN_ITER - 1:]) + GBM_MIN_ITER, GBM_MIN_ITER, GBM_MAX_ITER))
    pl, pg = p_lin[best_c], p_gbm[n_iter - 1]
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(_stack_inputs(pl, pg), y)
    p_stack = stacker.predict_proba(_stack_inputs(pl, pg))[:, 1]
    p_avg = 0.5 * pl + 0.5 * pg
    # Fall back to a plain average if stacking does not help out of fold.
    if np.mean((p_stack - y) ** 2) > np.mean((p_avg - y) ** 2):
        stacker = None
    return stacker, LIN_C_GRID[best_c], n_iter


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=int)
    if y.min() == y.max():
        return {"const": float(y.mean())}

    xl = _linear_features(fit_x, names)
    keep = ~np.all(np.isnan(xl), axis=0)
    xl = xl[:, keep]
    xt = _tree_features(fit_x, names)

    spline_cols = _spline_columns(keep)
    stacker, c, n_iter = _fit_stacker(xl, xt, y, spline_cols)
    lin = _fit_lin(xl, y, spline_cols, c)
    gbm = _fit_gbm(xt, y, max_iter=n_iter)
    return {"names": names, "keep": keep, "lin": lin, "gbm": gbm, "stacker": stacker}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    names = list(feature_names)
    p_lin = model["lin"].predict_proba(_linear_features(x, names)[:, model["keep"]])[:, 1]
    p_gbm = _gbm_proba(model["gbm"], _tree_features(x, names))
    if model["stacker"] is None:
        p = 0.5 * p_lin + 0.5 * p_gbm
    else:
        p = model["stacker"].predict_proba(_stack_inputs(p_lin, p_gbm))[:, 1]
    return np.clip(p, 0.0, 1.0)
