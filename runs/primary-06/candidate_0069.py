"""Rapid-intensification probability: logistic regression on SHIPS-RII-style predictors
(with spline terms for key non-monotonic ones) blended with a seed-bagged, regularised gradient-boosted tree model (round count chosen
out of fold) on all columns plus
derived ones; the two are combined by a logistic stacker fit on contiguous-block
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
        # Inner-core convective trend: cooling cloud tops near the centre and growing
        # cold-cloud coverage both precede rapid intensification.
        _col(x, names, "IRM1_p13") - _col(x, names, "IRM3_p13"),
        _col(x, names, "IRM1_p10") - _col(x, names, "IRM3_p10"),
        # Remaining potential only matters if the mid-troposphere is moist enough to use it.
        pot * _col(x, names, "RHMD_h+000") / 100.0,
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
GBM_MAX_ITER = 600
GBM_MIN_ITER = 100
GBM_DEFAULT_ITER = 300


def _fit_lin(xl, y, spline_cols):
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
        LogisticRegression(C=0.1, max_iter=5000),
    )
    return lin.fit(xl, y)


def _fit_gbm(xt, y, seeds=GBM_SEEDS, n_iter=GBM_DEFAULT_ITER):
    models = []
    for seed in seeds:
        gbm = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=n_iter,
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


def _gbm_staged_proba(models, xt):
    """Seed-averaged probabilities after each boosting round, shape (n_rounds, n_rows)."""
    return np.mean(
        [np.array([p[:, 1] for p in m.staged_predict_proba(xt)]) for m in models], axis=0
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _stack_inputs(p_lin, p_gbm):
    return np.column_stack([_logit(p_lin), _logit(p_gbm)])


def _fit_stacker(xl, xt, y, spline_cols):
    """Fit a logistic stacker on out-of-fold logits of both models, which both weights
    the components and recalibrates the blend. The same folds pick the number of
    boosting rounds by out-of-fold Brier score. Returns (stacker or None, n_iter)."""
    folds = list(KFold(n_splits=5, shuffle=False).split(xl))
    if any(y[tr].min() == y[tr].max() for tr, _ in folds):
        return None, GBM_DEFAULT_ITER
    p_lin = np.full(len(y), np.nan)
    staged = np.full((GBM_MAX_ITER, len(y)), np.nan)
    # Unshuffled folds keep neighbouring (same-storm) rows together, limiting optimism.
    for tr, te in folds:
        p_lin[te] = _fit_lin(xl[tr], y[tr], spline_cols).predict_proba(xl[te])[:, 1]
        # Same seed ensemble as the final model, so the stacker is calibrated on the
        # (smoother) averaged probabilities it will actually be applied to.
        staged[:, te] = _gbm_staged_proba(_fit_gbm(xt[tr], y[tr], n_iter=GBM_MAX_ITER), xt[te])
    brier = np.mean((staged - y[None, :]) ** 2, axis=1)
    # Smallest round count within a whisker of the best, clamped to a sane range.
    tol = 1e-5
    n_iter = int(np.argmax(brier <= brier.min() + tol)) + 1
    n_iter = int(np.clip(n_iter, GBM_MIN_ITER, GBM_MAX_ITER))
    p_gbm = staged[n_iter - 1]
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(_stack_inputs(p_lin, p_gbm), y)
    p_stack = stacker.predict_proba(_stack_inputs(p_lin, p_gbm))[:, 1]
    p_avg = 0.5 * p_lin + 0.5 * p_gbm
    # Fall back to a plain average if stacking does not help out of fold.
    if np.mean((p_stack - y) ** 2) > np.mean((p_avg - y) ** 2):
        return None, n_iter
    return stacker, n_iter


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
    stacker, n_iter = _fit_stacker(xl, xt, y, spline_cols)
    lin = _fit_lin(xl, y, spline_cols)
    # Full data is 25% larger than each training fold, so allow proportionally more rounds.
    gbm = _fit_gbm(xt, y, n_iter=int(round(n_iter * 1.25)))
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
