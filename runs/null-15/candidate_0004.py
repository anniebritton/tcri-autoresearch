"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, potential-intensity
gap, shear and inner-core IR structure) are added to the raw SHIPS-style columns.
A histogram gradient-boosting model (native NaN handling) is averaged with an
additive (GAM-style) logistic regression: cubic splines on the key RI predictors plus
linear terms on all inputs, with the L2 strength chosen by cross-validated Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler

# Predictors given smooth nonlinear (spline) effects in the logistic model.
_SPLINE_RAW = ["init_intensity_kt", "SHDC_h+000", "RHMD_h+000", "NOHC_h+000",
               "D200_h+000", "init_lat", "distance_to_land_km"]
# Derived columns (offsets into the extra block of _features) also given splines:
# 6/12 h intensity change, MPI headroom, inner-core IR spread and cold-cloud fraction.
_SPLINE_EXTRA = [0, 1, 2, 9, 10]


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
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v6,
        v0 - v12,
        pot,
        pot / np.maximum(vmpi, 1.0),
        v0 * v0 / 100.0,
        shdc * shrd / 10.0,
        rhlo + rhmd,
        np.log1p(np.clip(ohc, 0, None)),
        sst - 26.0,
        ir_sd,
        ir_cold,
        ir_mean - ir_mean3,
        pot * (rhmd / 100.0) / np.maximum(shdc, 2.0),
    ])
    return np.column_stack([x, extra])


def _make_gam(feature_names, y):
    names = list(feature_names)
    n_raw = len(names)
    spline_cols = [names.index(n) for n in _SPLINE_RAW if n in names]
    spline_cols += [n_raw + k for k in _SPLINE_EXTRA]
    splines = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        # Rank-transform first so uniform knots are robust to outliers and tied values.
        QuantileTransformer(n_quantiles=200, subsample=None),
        SplineTransformer(n_knots=5, degree=3, knots="uniform", extrapolation="constant"),
        StandardScaler(),
    )
    linear = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
    )
    n_splits = int(min(5, max(2, np.bincount(y).min())))
    return make_pipeline(
        ColumnTransformer([("spline", splines, spline_cols), ("linear", linear, slice(0, None))]),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 10),
            cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0),
            scoring="neg_brier_score",
            l1_ratios=(0.0,),
            use_legacy_attributes=False,
            max_iter=3000,
        ),
    )


class Model:
    def __init__(self, gbm, lr, prior, weight):
        self.gbm = gbm
        self.lr = lr
        self.prior = prior
        self.weight = weight


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=int).reshape(-1)
    prior = float(np.mean(y)) if len(y) else 0.0
    if len(np.unique(y)) < 2:
        return Model(None, None, prior, 0.5)
    z = _features(fit_x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)

    gbm = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        random_state=0,
    )
    gbm.fit(z, y)

    lr = _make_gam(feature_names, y).fit(z, y)
    return Model(gbm, lr, prior, 0.6)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    z = _features(x, feature_names)
    z = np.where(np.isfinite(z), z, np.nan)
    p_gbm = model.gbm.predict_proba(z)[:, 1]
    p_lr = model.lr.predict_proba(z)[:, 1]
    p = model.weight * p_gbm + (1.0 - model.weight) * p_lr
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
