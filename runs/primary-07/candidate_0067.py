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
The members are combined by a logistic stacker on their out-of-fold logits
(recalibrating the blend) when that beats a fixed-weight average in CV.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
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
        self.stacker = None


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


def _linear_model(spline_cols=()):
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
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_brier_score",
                             max_iter=3000),
    )


def _tree_model(cst):
    return HistGradientBoostingClassifier(
        monotonic_cst=cst,
        learning_rate=0.04, max_iter=600, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=40, scoring="neg_brier_score",
        random_state=0,
    )


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full, extra = _engineer(fit_x, feature_names)
    cst = _monotonic(feature_names, extra.shape[1])
    keep = np.mean(np.isnan(full), axis=0) < 0.5
    full_lin = full[:, keep]
    spl = _spline_columns(feature_names, keep)

    linear = _linear_model(spl).fit(full_lin, y)
    trees = _tree_model(cst).fit(full, y)
    model = RIModel((linear, keep), trees, 0.5)

    # Choose blend weight from 5-fold out-of-fold predictions.
    if min(np.bincount(y, minlength=2)) >= 10:
        pl = np.zeros(len(y))
        pt = np.zeros(len(y))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(full, y):
            pl[te] = _linear_model(spl).fit(full_lin[tr], y[tr]).predict_proba(full_lin[te])[:, 1]
            pt[te] = _tree_model(cst).fit(full[tr], y[tr]).predict_proba(full[te])[:, 1]
        ws = np.linspace(0.2, 0.8, 7)
        scores = [np.mean((w * pl + (1 - w) * pt - y) ** 2) for w in ws]
        model.w_linear = float(ws[int(np.argmin(scores))])

        # Logistic stacker on the members' out-of-fold logits: it can sharpen
        # the under-confident probability average and fix its calibration.
        # Keep it only if its own cross-validated Brier beats the best weight.
        z = _stack_inputs(pl, pt)
        ps = np.zeros(len(y))
        pw = np.zeros(len(y))
        for tr, te in folds.split(z, y):
            ps[te] = _stacker().fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
            sc = [np.mean((w * pl[tr] + (1 - w) * pt[tr] - y[tr]) ** 2) for w in ws]
            w = ws[int(np.argmin(sc))]
            pw[te] = w * pl[te] + (1 - w) * pt[te]
        if np.mean((ps - y) ** 2) < np.mean((pw - y) ** 2):
            model.stacker = _stacker().fit(z, y)
    return model


def _stack_inputs(pl, pt):
    eps = 1e-4
    pl = np.clip(pl, eps, 1 - eps)
    pt = np.clip(pt, eps, 1 - eps)
    return np.column_stack([np.log(pl / (1 - pl)), np.log(pt / (1 - pt))])


def _stacker():
    return LogisticRegression(C=1.0, max_iter=1000)


def predict(model, x, feature_names):
    full, _ = _engineer(x, feature_names)
    linear, keep = model.linear
    pl = linear.predict_proba(full[:, keep])[:, 1]
    pt = model.trees.predict_proba(full)[:, 1]
    if model.stacker is not None:
        p = model.stacker.predict_proba(_stack_inputs(pl, pt))[:, 1]
    else:
        p = model.w_linear * pl + (1 - model.w_linear) * pt
    return np.clip(p, 0.0, 1.0)
