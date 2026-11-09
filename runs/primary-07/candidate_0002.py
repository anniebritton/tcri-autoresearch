"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style engineered predictors and a shallow gradient-boosted tree model.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, shear, humidity, upper divergence, IR convective
structure, ocean heat content, land proximity, season, SST. Both members handle
missing values (imputation for the linear model, native NaN routing for the
trees) and are combined by a logistic stacker fit on out-of-fold logits.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
        np.clip(_col(x, names, "distance_to_land_km"), -100, 500),
        np.sin(2 * np.pi * _col(x, names, "day_of_year") / 365.25),
        np.cos(2 * np.pi * _col(x, names, "day_of_year") / 365.25),
        _col(x, names, "NSST_h+000") / 10.0 - 26.0,
        pot / np.maximum(_col(x, names, "SHDC_h+000") / 10.0, 2.0),
        (pot > 0) * (_col(x, names, "SHDC_h+000") < 150) * _col(x, names, "RHMD_h+000"),
        _col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03"),
        _col(x, names, "IRM1_p11") - _col(x, names, "IRM3_p11"),
    ]
    return np.column_stack([x] + extra), np.column_stack(extra)


class RIModel:
    def __init__(self, linear, trees, stacker):
        self.linear = linear
        self.trees = trees
        self.stacker = stacker


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_features(pl, pt):
    return np.column_stack([_logit(pl), _logit(pt)])


def _linear_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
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
    full_lin = full[:, keep]

    linear = _linear_model().fit(full_lin, y)
    trees = _tree_model().fit(full, y)
    model = RIModel((linear, keep), trees, None)

    # Stack the two members with a logistic model on out-of-fold logits, which
    # learns the blend weights and recalibrates the combined probability.
    if min(np.bincount(y, minlength=2)) >= 10:
        pl = np.zeros(len(y))
        pt = np.zeros(len(y))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(full, y):
            pl[te] = _linear_model().fit(full_lin[tr], y[tr]).predict_proba(full_lin[te])[:, 1]
            pt[te] = _tree_model().fit(full[tr], y[tr]).predict_proba(full[te])[:, 1]
        model.stacker = LogisticRegression(C=1.0, max_iter=1000).fit(_stack_features(pl, pt), y)
    return model


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    linear, keep = model.linear
    pl = linear.predict_proba(full[:, keep])[:, 1]
    pt = model.trees.predict_proba(full)[:, 1]
    if model.stacker is None:
        p = 0.5 * pl + 0.5 * pt
    else:
        p = model.stacker.predict_proba(_stack_features(pl, pt))[:, 1]
    return np.clip(p, 0.0, 1.0)
