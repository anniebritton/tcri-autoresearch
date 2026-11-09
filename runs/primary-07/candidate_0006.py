"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style engineered predictors and a shallow gradient-boosted tree model.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, shear, humidity, upper divergence, IR convective
structure, ocean heat content. Both members handle missing values (imputation
for the linear model, native NaN routing for the trees). The tree iteration
count and a logistic stacker on the members' logits are chosen from
out-of-fold predictions on folds grouped by pseudo-storm (basin and 4-day
window), so 6-hourly cases from one storm do not leak across folds.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GroupKFold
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
    def __init__(self, linear, keep, trees, stacker):
        self.linear = linear
        self.keep = keep
        self.trees = trees
        self.stacker = stacker


def _linear_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_brier_score",
                             max_iter=3000),
    )


_SEEDS = (0, 1, 2)
_MAX_ITER = 700


def _tree_model(seed, n_iter):
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=n_iter, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=False,
        random_state=seed,
    )


def _groups(x, feature_names):
    """Pseudo-storm ids: basin crossed with a 4-day window of the year."""
    names = list(feature_names)
    day = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return (basin * 1000 + np.floor(day / 4.0)).astype(int)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_inputs(pl, pt):
    return np.column_stack([_logit(pl), _logit(pt)])


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, _ = _engineer(fit_x, feature_names)
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    full_lin = full[:, keep]

    n_iter = 300
    stacker = None
    groups = _groups(fit_x, feature_names)
    if min(np.bincount(y, minlength=2)) >= 20 and len(np.unique(groups)) >= 5:
        oof_l = np.zeros(len(y))
        oof_t = np.zeros((_MAX_ITER, len(y)))
        for tr, te in GroupKFold(n_splits=5).split(full, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            oof_l[te] = _linear_model().fit(full_lin[tr], y[tr]).predict_proba(full_lin[te])[:, 1]
            for s in _SEEDS:
                m = _tree_model(s, _MAX_ITER).fit(full[tr], y[tr])
                for k, p in enumerate(m.staged_predict_proba(full[te])):
                    oof_t[k, te] += p[:, 1] / len(_SEEDS)
        brier = np.mean((oof_t - y) ** 2, axis=1)
        n_iter = int(np.argmin(brier)) + 1
        n_iter = max(n_iter, 50)
        stacker = LogisticRegression(C=1.0, max_iter=1000).fit(
            _stack_inputs(oof_l, oof_t[n_iter - 1]), y)

    linear = _linear_model().fit(full_lin, y)
    trees = [_tree_model(s, n_iter).fit(full, y) for s in _SEEDS]
    return RIModel(linear, keep, trees, stacker)


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    pl = model.linear.predict_proba(full[:, model.keep])[:, 1]
    pt = np.mean([m.predict_proba(full)[:, 1] for m in model.trees], axis=0)
    if model.stacker is None:
        p = 0.5 * pl + 0.5 * pt
    else:
        p = model.stacker.predict_proba(_stack_inputs(pl, pt))[:, 1]
    return np.clip(p, 0.0, 1.0)
