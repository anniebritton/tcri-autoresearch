"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style engineered predictors and a shallow gradient-boosted tree model.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, shear, humidity, upper divergence, IR convective
structure, ocean heat content. Both members handle missing values (imputation
for the linear model, native NaN routing for the trees) and are averaged.
The tree member carries physically motivated monotonic constraints (RI more
likely with recent intensification, larger potential-intensity gap, moister
mid levels, more ocean heat, more inner-core cold cloud; less likely with
stronger shear), which regularizes it against storm-specific noise.
The logistic member gets cubic-spline bases on initial intensity, 12-h
intensity change, potential-intensity gap and shear (RI odds are strongly
nonlinear in these) plus missing-value indicators.
Consecutive 6-hourly cases of one storm are nearly duplicates, so every
model-selection step (logistic penalty, boosting iteration count, blend
weight) uses folds grouped by basin and week of year, which keeps a storm's
cases on one side of each split instead of leaking them across random folds.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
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


# Sign of the expected effect on RI probability, for raw columns by name and
# for engineered columns by index into `extra`.
_RAW_SIGNS = {
    "SHDC_h+000": -1, "SHRD_h+000": -1, "SHRG_h+000": -1, "SHGC_h+000": -1,
    "RHLO_h+000": 1, "RHMD_h+000": 1, "NOHC_h+000": 1, "IRM1_p08": 1,
    "IRM1_p09": 1, "IRM1_p10": 1, "D200_h+000": 1,
}
_EXTRA_SIGNS = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: -1, 6: -1, 7: 1, 8: 1, 9: 1,
                11: 1, 13: 1}


def _monotonic(feature_names, n_extra):
    names = list(feature_names)
    cst = [_RAW_SIGNS.get(n, 0) for n in names]
    cst += [_EXTRA_SIGNS.get(i, 0) for i in range(n_extra)]
    return np.array(cst, dtype=int)


class RIModel:
    def __init__(self, linear, trees, w_linear):
        self.linear = linear
        self.trees = trees
        self.w_linear = w_linear


def _spline_columns(feature_names, keep):
    """Positions, among the linear member's kept columns, of the core RII
    predictors that get a spline basis: initial intensity, 12-h intensity
    change, potential-intensity gap and deep-layer shear."""
    names = list(feature_names)
    n_raw = len(names)
    wanted = [n_raw + 0, n_raw + 2, n_raw + 5]
    if "init_intensity_kt" in names:
        wanted.append(names.index("init_intensity_kt"))
    pos = np.cumsum(keep) - 1
    return sorted(int(pos[i]) for i in wanted if i < len(keep) and keep[i])


def _linear_model(spline_cols=(), cv=5):
    spline_cols = list(spline_cols)
    if spline_cols:
        basis = ColumnTransformer(
            [("spline", SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                          extrapolation="linear"), spline_cols)],
            remainder="passthrough",
        )
    else:
        basis = "passthrough"
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        basis,
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=cv, scoring="neg_brier_score",
                             max_iter=3000),
    )


def _tree_model(cst, n_iter=600):
    return HistGradientBoostingClassifier(
        monotonic_cst=cst,
        learning_rate=0.04, max_iter=n_iter, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=False,
        random_state=0,
    )


def _storm_groups(x, feature_names):
    """Pseudo-storm groups: basin by 7-day block of the year. Cases of one
    storm share basin and fall in at most a few adjacent blocks."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=2.0)
    return (basin * 100 + np.floor(doy / 7.0)).astype(int)


def _group_splits(y, groups, n_splits=5):
    n = min(n_splits, len(np.unique(groups)))
    if n < 2:
        return None
    splits = list(GroupKFold(n_splits=n).split(y, y, groups))
    if any(len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2 for tr, te in splits):
        return None
    return splits


def _fit_trees(cst, x, y, groups):
    """Boosting with the iteration count chosen on held-out storm groups."""
    splits = _group_splits(y, groups, n_splits=5)
    n_iter = 200
    if splits is not None:
        curves = []
        for tr, te in splits:
            m = _tree_model(cst, 600).fit(x[tr], y[tr])
            curves.append([brier_score_loss(y[te], p[:, 1])
                           for p in m.staged_predict_proba(x[te])])
        length = min(len(c) for c in curves)
        mean_curve = np.mean([c[:length] for c in curves], axis=0)
        n_iter = int(np.argmin(mean_curve)) + 1
    return _tree_model(cst, max(n_iter, 10)).fit(x, y), max(n_iter, 10)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, extra = _engineer(fit_x, feature_names)
    cst = _monotonic(feature_names, extra.shape[1])
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    full_lin = full[:, keep]
    spl = _spline_columns(feature_names, keep)
    groups = _storm_groups(np.asarray(fit_x, dtype=np.float64), feature_names)
    splits = _group_splits(y, groups)

    linear = _linear_model(spl, splits or 5).fit(full_lin, y)
    trees, n_iter = _fit_trees(cst, full, y, groups)
    model = RIModel((linear, keep), trees, 0.5)

    # Choose blend weight from storm-grouped out-of-fold predictions.
    if splits is not None and min(np.bincount(y, minlength=2)) >= 10:
        pl = np.zeros(len(y))
        pt = np.zeros(len(y))
        for tr, te in splits:
            inner = _group_splits(y[tr], groups[tr]) or 5
            pl[te] = _linear_model(spl, inner).fit(full_lin[tr], y[tr]).predict_proba(full_lin[te])[:, 1]
            pt[te] = _tree_model(cst, n_iter).fit(full[tr], y[tr]).predict_proba(full[te])[:, 1]
        ws = np.linspace(0.0, 1.0, 11)
        scores = [np.mean((w * pl + (1 - w) * pt - y) ** 2) for w in ws]
        model.w_linear = float(ws[int(np.argmin(scores))])
    return model


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    linear, keep = model.linear
    pl = linear.predict_proba(full[:, keep])[:, 1]
    pt = model.trees.predict_proba(full)[:, 1]
    p = model.w_linear * pl + (1 - model.w_linear) * pt
    return np.clip(p, 0.0, 1.0)
