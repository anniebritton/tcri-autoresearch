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
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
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


def _pseudo_storms(x, feature_names):
    """Group labels that keep a storm's consecutive 6-h cases together: cases
    from one storm share a basin and lie within days of each other, so blocks
    of basin by 10-day window of the year hold whole storms almost always.
    Cross-validating on these groups avoids the leakage of near-duplicate
    neighbouring cases between folds, which favours overfit settings."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=2.0)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=-10.0)
    return (basin * 1000 + np.floor(doy / 10.0)).astype(int)


def _group_splits(y, groups, n_splits=5):
    n = min(n_splits, len(np.unique(groups)))
    if n < 2:
        return None
    return list(GroupKFold(n_splits=n).split(np.zeros(len(y)), y, groups))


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


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, extra = _engineer(fit_x, feature_names)
    cst = _monotonic(feature_names, extra.shape[1])
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    full_lin = full[:, keep]
    spl = _spline_columns(feature_names, keep)

    splits = None
    if min(np.bincount(y, minlength=2)) >= 10:
        splits = _group_splits(y, _pseudo_storms(fit_x, feature_names))
    if splits is None:
        linear = _linear_model(spl).fit(full_lin, y)
        trees = _tree_model(cst, 200).fit(full, y)
        return RIModel((linear, keep), trees, 0.5)

    # Storm-grouped out-of-fold predictions choose the tree iteration count
    # and the blend weight.
    pl = np.zeros(len(y))
    staged = []
    for tr, te in splits:
        inner = _group_splits(y[tr], _pseudo_storms(fit_x[tr], feature_names))
        lin = _linear_model(spl, inner if inner is not None else 5)
        pl[te] = lin.fit(full_lin[tr], y[tr]).predict_proba(full_lin[te])[:, 1]
        t = _tree_model(cst).fit(full[tr], y[tr])
        staged.append((te, np.array([p[:, 1] for p in t.staged_predict_proba(full[te])])))
    n_stage = min(len(s) for _, s in staged)
    err = np.zeros(n_stage)
    for te, s in staged:
        err += np.sum((s[:n_stage] - y[te]) ** 2, axis=1)
    best = int(np.argmin(err))
    pt = np.zeros(len(y))
    for te, s in staged:
        pt[te] = s[best]
    ws = np.linspace(0.0, 1.0, 11)
    scores = [np.mean((w * pl + (1 - w) * pt - y) ** 2) for w in ws]

    linear = _linear_model(spl, splits).fit(full_lin, y)
    linear[-1].cv = 5
    trees = _tree_model(cst, best + 1).fit(full, y)
    return RIModel((linear, keep), trees, float(ws[int(np.argmin(scores))]))


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    linear, keep = model.linear
    pl = linear.predict_proba(full[:, keep])[:, 1]
    pt = model.trees.predict_proba(full)[:, 1]
    p = model.w_linear * pl + (1 - model.w_linear) * pt
    return np.clip(p, 0.0, 1.0)
