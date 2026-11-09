"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style engineered predictors and a shallow gradient-boosted tree model.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, shear, humidity, upper divergence, IR convective
structure, ocean heat content. Three members are blended with simplex weights
chosen on 5-fold out-of-fold predictions: a logistic model on all predictors, a
compact RII-style logistic model with spline terms on the key physical
predictors, and gradient-boosted trees with physically signed monotonic
constraints that curb overfitting to noisy interactions.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler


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


# Physically expected sign of each predictor's effect on RI probability.
_SIGNS = {
    "init_intensity_kt": 0, "VMPI_h+000": 1, "SHDC_h+000": -1, "SHRD_h+000": -1,
    "RHMD_h+000": 1, "RHLO_h+000": 1, "D200_h+000": 1, "NOHC_h+000": 1,
    "IRM1_p08": 1, "IRM1_p11": 1,
}
# Signs for the first entries of the engineered block, in order.
_EXTRA_SIGNS = [1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 0, 1, 0, 1]

_COMPACT = [0, 2, 5, 8, 9, 10, 11, 13, 15]
_COMPACT_RAW = ["init_intensity_kt", "basin_is_al", "init_lat"]


class RIModel:
    def __init__(self, members, weights):
        self.members = members
        self.weights = weights


def _linear_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_brier_score",
                             max_iter=3000),
    )


def _compact_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, extrapolation="linear"),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_brier_score",
                             max_iter=3000),
    )


def _tree_model(cst):
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=350, max_leaf_nodes=8, min_samples_leaf=60,
        l2_regularization=3.0, max_features=0.5, early_stopping=False,
        monotonic_cst=cst, random_state=0,
    )


def _inputs(x, feature_names):
    names = list(feature_names)
    full, extra = _engineer(x, feature_names)
    raw = np.column_stack([_col(np.asarray(x, dtype=np.float64), names, k)
                           for k in _COMPACT_RAW])
    compact = np.column_stack([extra[:, _COMPACT], raw])
    return full, compact


def _constraints(feature_names, n_full):
    cst = np.zeros(n_full, dtype=int)
    names = list(feature_names)
    for i, name in enumerate(names):
        cst[i] = _SIGNS.get(name, 0)
    cst[len(names):len(names) + len(_EXTRA_SIGNS)] = _EXTRA_SIGNS
    return cst


def _fit_members(full, compact, y, keep, cst):
    return [
        _linear_model().fit(full[:, keep], y),
        _compact_model().fit(compact, y),
        _tree_model(cst).fit(full, y),
    ]


def _member_probs(members, full, compact, keep):
    return np.column_stack([
        members[0].predict_proba(full[:, keep])[:, 1],
        members[1].predict_proba(compact)[:, 1],
        members[2].predict_proba(full)[:, 1],
    ])


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, compact = _inputs(fit_x, feature_names)
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    cst = _constraints(feature_names, full.shape[1])

    members = _fit_members(full, compact, y, keep, cst)
    weights = np.array([0.35, 0.25, 0.4])

    # Choose simplex blend weights from 5-fold out-of-fold predictions.
    if min(np.bincount(y, minlength=2)) >= 10:
        oof = np.zeros((len(y), 3))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(full, y):
            fold_members = _fit_members(full[tr], compact[tr], y[tr], keep, cst)
            oof[te] = _member_probs(fold_members, full[te], compact[te], keep)
        best = None
        grid = np.linspace(0.0, 1.0, 21)
        for a in grid:
            for b in grid[grid <= 1.0 - a + 1e-9]:
                w = np.array([a, b, max(0.0, 1.0 - a - b)])
                score = np.mean((oof @ w - y) ** 2)
                if best is None or score < best[0]:
                    best = (score, w)
        weights = best[1]
    return RIModel((members, keep), weights)


def predict(model, x, feature_names):
    full, compact = _inputs(x, feature_names)
    members, keep = model.members
    p = _member_probs(members, full, compact, keep) @ model.weights
    return np.clip(p, 0.0, 1.0)
