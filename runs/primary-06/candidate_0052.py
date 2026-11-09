"""Rapid-intensification probability: logistic regression on SHIPS-RII-style predictors
(with spline terms for key non-monotonic ones) blended with a seed-bagged, regularised gradient-boosted tree model and an
extremely-randomised-trees forest on all columns plus derived ones; the three are combined by a logistic stacker fit on contiguous-block
out-of-fold logits.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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
    xt = np.column_stack([x, _derived(x, names)])
    # The forest's imputer rejects infinities, so treat them as missing.
    return np.where(np.isfinite(xt), xt, np.nan)


GBM_SEEDS = (0, 1, 2, 3, 4)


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


def _fit_et(xt, y):
    """Heavily averaged extremely-randomised trees: a smoother, lower-variance tree view
    whose errors differ from the boosted model's, giving the stacker a third opinion."""
    et = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )
    return et.fit(xt, y)


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _stack_inputs(p_lin, p_gbm, p_et):
    return np.column_stack([_logit(p_lin), _logit(p_gbm), _logit(p_et)])


def _fit_stacker(xl, xt, y, spline_cols):
    """Fit a logistic stacker on out-of-fold logits of the base models, which both weights
    the components and recalibrates the blend; returns None if folds are degenerate."""
    p_lin = np.full(len(y), np.nan)
    p_gbm = np.full(len(y), np.nan)
    p_et = np.full(len(y), np.nan)
    # Unshuffled folds keep neighbouring (same-storm) rows together, limiting optimism.
    for tr, te in KFold(n_splits=5, shuffle=False).split(xl):
        if y[tr].min() == y[tr].max():
            return None
        p_lin[te] = _fit_lin(xl[tr], y[tr], spline_cols).predict_proba(xl[te])[:, 1]
        # Same seed ensemble as the final model, so the stacker is calibrated on the
        # (smoother) averaged probabilities it will actually be applied to.
        p_gbm[te] = _gbm_proba(_fit_gbm(xt[tr], y[tr]), xt[te])
        p_et[te] = _fit_et(xt[tr], y[tr]).predict_proba(xt[te])[:, 1]
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(_stack_inputs(p_lin, p_gbm, p_et), y)
    p_stack = stacker.predict_proba(_stack_inputs(p_lin, p_gbm, p_et))[:, 1]
    p_avg = 0.5 * p_lin + 0.5 * p_gbm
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

    spline_cols = _spline_columns(keep)
    stacker = _fit_stacker(xl, xt, y, spline_cols)
    lin = _fit_lin(xl, y, spline_cols)
    gbm = _fit_gbm(xt, y)
    et = _fit_et(xt, y) if stacker is not None else None
    return {"names": names, "keep": keep, "lin": lin, "gbm": gbm, "et": et,
            "stacker": stacker}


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
        p_et = model["et"].predict_proba(_tree_features(x, names))[:, 1]
        p = model["stacker"].predict_proba(_stack_inputs(p_lin, p_gbm, p_et))[:, 1]
    return np.clip(p, 0.0, 1.0)
