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

Consecutive 6-hourly rows of one storm are nearly duplicates, so all internal
validation (logistic C, tree iteration count, blend weight) uses folds grouped
by basin and day-of-year block, which keeps a storm's rows together. The tree
iteration count is chosen from these grouped out-of-fold predictions and the
final trees are refit on all rows, rather than early-stopping on a random
row-level holdout that leaks the same storm and wastes data.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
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


def _groups(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    doy = _col(x, names, "day_of_year")
    basin = _col(x, names, "basin_is_al")
    block = np.where(np.isfinite(doy), np.floor(doy / 6.0), -1.0)
    basin = np.where(np.isfinite(basin), np.round(basin), -1.0)
    return (basin + 2.0) * 1000.0 + block


def _splits(y, groups, n_splits=5, seed=0):
    """Storm-grouped stratified folds; plain stratified folds if grouping is too coarse."""
    pos_groups = np.unique(groups[y == 1])
    if len(np.unique(groups)) >= 4 * n_splits and len(pos_groups) >= n_splits:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(cv.split(np.zeros(len(y)), y, groups))
        if all(0 < y[te].sum() < len(te) and 0 < y[tr].sum() < len(tr) for tr, te in folds):
            return folds
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def _linear_model(cv):
    return make_pipeline(
        SimpleImputer(strategy="median"),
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


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, extra = _engineer(fit_x, feature_names)
    cst = _monotonic(feature_names, extra.shape[1])
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    full_lin = full[:, keep]
    groups = _groups(fit_x, feature_names)

    if min(np.bincount(y, minlength=2)) < 10:
        linear = _linear_model(3).fit(full_lin, y)
        trees = _tree_model(cst, 150).fit(full, y)
        return RIModel((linear, keep), trees, 0.5)

    # Grouped out-of-fold predictions choose the tree size and blend weight.
    folds = _splits(y, groups)
    max_iter = 600
    pl = np.zeros(len(y))
    pt = np.zeros((max_iter, len(y)))
    for tr, te in folds:
        inner = _splits(y[tr], groups[tr], seed=1)
        pl[te] = _linear_model(inner).fit(full_lin[tr], y[tr]).predict_proba(full_lin[te])[:, 1]
        t = _tree_model(cst, max_iter).fit(full[tr], y[tr])
        for k, p in enumerate(t.staged_predict_proba(full[te])):
            pt[k, te] = p[:, 1]
    curve = np.mean((pt - y) ** 2, axis=1)
    curve[:20] = np.inf
    best = int(np.argmin(curve))
    # Slightly more rounds when refitting on all folds' data.
    n_iter = int(min(max_iter, round((best + 1) * 1.1)))
    ptb = pt[best]
    ws = np.linspace(0.0, 1.0, 11)
    scores = [np.mean((w * pl + (1 - w) * ptb - y) ** 2) for w in ws]
    w_linear = float(ws[int(np.argmin(scores))])

    linear = _linear_model(folds).fit(full_lin, y)
    trees = _tree_model(cst, n_iter).fit(full, y)
    return RIModel((linear, keep), trees, w_linear)


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    linear, keep = model.linear
    pl = linear.predict_proba(full[:, keep])[:, 1]
    pt = model.trees.predict_proba(full)[:, 1]
    p = model.w_linear * pl + (1 - model.w_linear) * pt
    return np.clip(p, 0.0, 1.0)
