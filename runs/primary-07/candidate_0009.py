"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style engineered predictors and a shallow gradient-boosted tree model.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, shear, humidity, upper divergence, IR convective
structure, ocean heat content. Three members are blended: the logistic model,
a seed-bagged boosted-tree model, and a heavily regularized extremely
randomized forest. Blend weights are chosen on 5-fold out-of-fold Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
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
    ]
    return np.column_stack([x] + extra), np.column_stack(extra)


class RIModel:
    def __init__(self, keep, members, weights):
        self.keep = keep
        self.members = members
        self.weights = weights


_SEEDS = (0, 1, 2, 3, 4)


def _linear_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_brier_score",
                             max_iter=3000),
    )


def _tree_model(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.04, max_iter=600, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=40, scoring="neg_brier_score",
        random_state=seed,
    )


def _forest_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(n_estimators=400, min_samples_leaf=15, max_features=0.3,
                             n_jobs=-1, random_state=0),
    )


def _fit_members(full, lin, y):
    return (
        _linear_model().fit(lin, y),
        [_tree_model(s).fit(full, y) for s in _SEEDS],
        _forest_model().fit(full, y),
    )


def _member_probs(members, full, lin):
    linear, trees, forest = members
    return np.column_stack([
        linear.predict_proba(lin)[:, 1],
        np.mean([m.predict_proba(full)[:, 1] for m in trees], axis=0),
        forest.predict_proba(full)[:, 1],
    ])


def _weight_grid(step=0.05):
    ws = []
    n = int(round(1 / step))
    for i in range(n + 1):
        for j in range(n + 1 - i):
            ws.append((i * step, j * step, (n - i - j) * step))
    return np.array(ws)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, _ = _engineer(fit_x, feature_names)
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    lin = full[:, keep]

    weights = np.array([0.4, 0.4, 0.2])
    if min(np.bincount(y, minlength=2)) >= 10:
        oof = np.zeros((len(y), 3))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(full, y):
            members = _fit_members(full[tr], lin[tr], y[tr])
            oof[te] = _member_probs(members, full[te], lin[te])
        grid = _weight_grid()
        scores = np.mean((oof @ grid.T - y[:, None]) ** 2, axis=0)
        weights = grid[int(np.argmin(scores))]

    members = _fit_members(full, lin, y)
    return RIModel(keep, members, weights)


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    probs = _member_probs(model.members, full, full[:, model.keep])
    return np.clip(probs @ model.weights, 0.0, 1.0)
