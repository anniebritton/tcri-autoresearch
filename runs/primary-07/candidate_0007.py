"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style engineered predictors and a shallow gradient-boosted tree model.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, shear, humidity, upper divergence, IR convective
structure, ocean heat content. Both members handle missing values (imputation
for the linear model, native NaN routing for the trees) and are averaged.
The logistic member also gets cubic-spline expansions of the key RII
predictors, so threshold-like and peaked responses (e.g. RI likelihood
peaking at moderate intensity) are captured; the blend weight is chosen on
5-fold out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

# Engineered columns (indices into `extra`) that get spline expansions:
# 12 h change, potential gap, deep shear, low/mid RH, IR structure, OHC, intensity.
_SPLINE_EXTRA = (0, 2, 5, 7, 8, 10, 11, 13, 18)


def _col(x, names, key):
    if key in names:
        return x[:, names.index(key)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineer(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    pot = vmpi - v0
    extra = [
        v0 - v12,
        v0 - v6,
        pot,
        pot / np.maximum(vmpi, 1.0),
        np.log1p(np.clip(pot, 0, None)),
        _col(x, names, "SHDC_h+000") / 10.0,
        _col(x, names, "SHRD_h+000") / 10.0,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        _col(x, names, "D200_h+000"),
        _col(x, names, "IRM1_p05") / 10.0,
        _col(x, names, "IRM1_p08"),
        _col(x, names, "IRM1_p03") / 10.0,
        _col(x, names, "NOHC_h+000"),
        _col(x, names, "PW14_h+000") / 10.0,
        _col(x, names, "EPOS_h+000") / 10.0,
        _col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02"),
        _col(x, names, "IRM1_p08") - _col(x, names, "IRM3_p08"),
        v0 * (v0 < 120),
    ]
    return np.column_stack([x] + extra), np.column_stack(extra)


class RIModel:
    def __init__(self, linear, trees, w_linear):
        self.linear = linear
        self.trees = trees
        self.w_linear = w_linear


def _linear_input(full, extra, keep):
    return np.column_stack([full[:, keep], extra[:, list(_SPLINE_EXTRA)]])


def _linear_model(n_lin):
    n_all = n_lin + len(_SPLINE_EXTRA)
    prep = ColumnTransformer([
        ("lin", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         list(range(n_lin))),
        ("spl", make_pipeline(SimpleImputer(strategy="median"),
                              SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                                extrapolation="constant"),
                              StandardScaler()),
         list(range(n_lin, n_all))),
    ])
    return make_pipeline(
        prep,
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_brier_score",
                             max_iter=3000),
    )


def _tree_model():
    return HistGradientBoostingClassifier(
        learning_rate=0.04, max_iter=600, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=40, scoring="neg_brier_score",
        random_state=0,
    )


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, extra = _engineer(fit_x, feature_names)
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    lin_x = _linear_input(full, extra, keep)
    n_lin = int(keep.sum())

    linear = _linear_model(n_lin).fit(lin_x, y)
    trees = _tree_model().fit(full, y)
    model = RIModel((linear, keep, n_lin), trees, 0.5)

    # Choose blend weight from 5-fold out-of-fold predictions.
    if min(np.bincount(y, minlength=2)) >= 10:
        pl = np.zeros(len(y))
        pt = np.zeros(len(y))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(full, y):
            pl[te] = _linear_model(n_lin).fit(lin_x[tr], y[tr]).predict_proba(lin_x[te])[:, 1]
            pt[te] = _tree_model().fit(full[tr], y[tr]).predict_proba(full[te])[:, 1]
        ws = np.linspace(0.1, 0.9, 9)
        scores = [np.mean((w * pl + (1 - w) * pt - y) ** 2) for w in ws]
        model.w_linear = float(ws[int(np.argmin(scores))])
    return model


def predict(model, x, feature_names):
    full, extra = _engineer(x, feature_names)
    linear, keep, _ = model.linear
    pl = linear.predict_proba(_linear_input(full, extra, keep))[:, 1]
    pt = model.trees.predict_proba(full)[:, 1]
    p = model.w_linear * pl + (1 - model.w_linear) * pt
    return np.clip(p, 0.0, 1.0)
