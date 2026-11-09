"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style engineered predictors and a shallow gradient-boosted tree model.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, shear, humidity, upper divergence, IR convective
structure, ocean heat content, plus land proximity, SST excess, dry-air
weighted shear, intensity-change acceleration and inner-core IR trends. Both members handle missing values (imputation
for the linear model, native NaN routing for the trees) and are averaged.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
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
        # Additional RII-style physics: land proximity, SST excess over the
        # 26 C threshold, dry-air-weighted shear, inner-core cold-cloud trends.
        np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
        _col(x, names, "NSST_h+000") / 10.0 - 26.0,
        (_col(x, names, "SHDC_h+000") / 10.0) * (100.0 - _col(x, names, "RHMD_h+000")) / 100.0,
        (v0 - v6) - (v6 - v12),
        _col(x, names, "IRM1_p10") - _col(x, names, "IRM3_p10"),
        _col(x, names, "IRM1_p15") / 10.0,
        (_col(x, names, "IRM1_p15") - _col(x, names, "IRM3_p15")) / 10.0,
        v0 / np.maximum(vmpi, 1.0),
    ]
    return np.column_stack([x] + extra), np.column_stack(extra)


class RIModel:
    def __init__(self, linear, trees, w_linear):
        self.linear = linear
        self.trees = trees
        self.w_linear = w_linear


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
    model = RIModel((linear, keep), trees, 0.5)

    # Choose blend weight with a quick held-out split.
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    cut = int(0.75 * len(y))
    tr, te = idx[:cut], idx[cut:]
    if len(np.unique(y[tr])) == 2 and len(te) > 50:
        l2 = _linear_model().fit(full_lin[tr], y[tr])
        t2 = _tree_model().fit(full[tr], y[tr])
        pl = l2.predict_proba(full_lin[te])[:, 1]
        pt = t2.predict_proba(full[te])[:, 1]
        ws = np.linspace(0.2, 0.8, 7)
        scores = [np.mean((w * pl + (1 - w) * pt - y[te]) ** 2) for w in ws]
        model.w_linear = float(ws[int(np.argmin(scores))])
    return model


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    linear, keep = model.linear
    pl = linear.predict_proba(full[:, keep])[:, 1]
    pt = model.trees.predict_proba(full)[:, 1]
    p = model.w_linear * pl + (1 - model.w_linear) * pt
    return np.clip(p, 0.0, 1.0)
