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
All tuning (logistic regularization, boosting rounds, blend weight) uses
folds blocked by basin and season window rather than random rows, because
consecutive 6-hourly cases of one storm are near duplicates.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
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


_MAX_ITER = 800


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


def _groups(x, feature_names):
    """Approximate storm blocks: basin by 8-day window of the season. Cases
    6 h apart from one storm are near duplicates, so random folds leak and
    make cross-validation pick too little regularization; blocking keeps a
    storm's cases (and its neighbours in time) on one side of each split."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=-8.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=-1.0)
    return np.round(basin).astype(int) * 1000 + np.floor(doy / 8.0).astype(int)


def _folds(y, groups, n_splits=5):
    y = np.asarray(y).astype(int)
    if min(np.bincount(y, minlength=2)) < n_splits:
        return None
    if len(np.unique(groups)) >= 4 * n_splits:
        folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        splits = list(folds.split(np.zeros(len(y)), y, groups))
        if all(len(np.unique(y[tr])) == 2 for tr, _ in splits):
            return splits
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    return list(folds.split(np.zeros(len(y)), y))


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


def _fit_linear(spl, x, y, groups):
    cv = _folds(y, groups)
    model = _linear_model(spl, cv if cv is not None else 3).fit(x, y)
    model[-1].cv = 5  # drop stored fold indices from the pickle
    return model


def _tree_model(cst, n_iter=_MAX_ITER):
    return HistGradientBoostingClassifier(
        monotonic_cst=cst,
        learning_rate=0.04, max_iter=int(n_iter), max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=False,
        random_state=0,
    )


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, extra = _engineer(fit_x, feature_names)
    groups = _groups(np.asarray(fit_x, dtype=np.float64), feature_names)
    cst = _monotonic(feature_names, extra.shape[1])
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    full_lin = full[:, keep]
    spl = _spline_columns(feature_names, keep)

    # Storm-blocked out-of-fold predictions choose the number of boosting
    # rounds and the blend weight.
    w_linear, n_iter = 0.5, 200
    splits = _folds(y, groups)
    if splits is not None:
        pl = np.zeros(len(y))
        staged = np.zeros((_MAX_ITER, len(y)))
        for tr, te in splits:
            pl[te] = _fit_linear(spl, full_lin[tr], y[tr], groups[tr]).predict_proba(full_lin[te])[:, 1]
            trees = _tree_model(cst).fit(full[tr], y[tr])
            for i, p in enumerate(trees.staged_predict_proba(full[te])):
                staged[i, te] = p[:, 1]
        brier = np.mean((staged - y) ** 2, axis=1)
        best = int(np.argmin(brier))
        n_iter = best + 1
        pt = staged[best]
        ws = np.linspace(0.2, 0.8, 7)
        scores = [np.mean((w * pl + (1 - w) * pt - y) ** 2) for w in ws]
        w_linear = float(ws[int(np.argmin(scores))])

    linear = _fit_linear(spl, full_lin, y, groups)
    trees = _tree_model(cst, max(n_iter, 10)).fit(full, y)
    return RIModel((linear, keep), trees, w_linear)


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    linear, keep = model.linear
    pl = linear.predict_proba(full[:, keep])[:, 1]
    pt = model.trees.predict_proba(full)[:, 1]
    p = model.w_linear * pl + (1 - model.w_linear) * pt
    return np.clip(p, 0.0, 1.0)
