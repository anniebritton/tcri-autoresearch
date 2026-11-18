"""Rapid-intensification probability: blend of a regularised logistic regression on
SHIPS-RII-style engineered predictors and a gradient-boosted tree model on all columns.

The linear side is either a plain or an additive-spline logistic regression, picked by
out-of-fold Brier score; the blend weight is chosen by minimising out-of-fold Brier score on the fitting data.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineered(x, feature_names):
    names = list(feature_names)

    def c(n):
        return _col(x, names, n)

    vmax = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    dv12 = vmax - v12
    dv6 = vmax - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    vmpi = c("VMPI_h+000")
    pot = vmpi - vmax
    shdc = c("SHDC_h+000") / 10.0
    shrd = c("SHRD_h+000") / 10.0
    shear = np.where(np.isnan(shdc), shrd, shdc)
    feats = [
        vmax,
        vmax ** 2 / 100.0,
        dv12,
        dv6,
        pot,
        vmpi,
        shear,
        np.log1p(np.clip(shear, 0, None)),
        c("SHRS_h+000") / 10.0,
        c("SHGC_h+000") / 10.0,
        c("RHLO_h+000"),
        c("RHMD_h+000"),
        c("RHHI_h+000"),
        c("D200_h+000"),
        c("Z850_h+000"),
        c("TWAC_h+000") / 10.0,
        c("TWXC_h+000") / 10.0,
        c("NOHC_h+000"),
        c("COHC_h+000"),
        c("NSST_h+000") / 10.0,
        c("DSST_h+000") / 10.0,
        c("EPOS_h+000") / 10.0,
        c("ENEG_h+000") / 10.0,
        c("T200_h+000") / 10.0,
        c("U200_h+000") / 10.0,
        c("VVAV_h+000") / 100.0,
        c("PW01_h+000") / 10.0,
        c("PW08_h+000") / 10.0,
        c("PW19_h+000"),
        c("IRM1_p03") / 10.0,
        c("IRM1_p04") / 10.0,
        c("IRM1_p02") / 10.0,
        c("IRM1_p09"),
        c("IRM1_p11"),
        c("IRM1_p13") / 10.0,
        c("IRM1_p15") / 10.0,
        c("IRM1_p16") / 10.0,
        c("IRM1_p13") / 10.0 - c("IRM1_p16") / 10.0,
        c("IRM1_p02") / 10.0 - c("IRM3_p02") / 10.0,
        c("IRM1_p09") - c("IRM3_p09"),
        c("init_lat"),
        np.abs(c("init_lat")),
        c("basin_is_al"),
        np.log1p(np.clip(c("distance_to_land_km"), 0, None)),
        np.cos(2 * np.pi * (c("day_of_year") - 250.0) / 365.25),
        pot * (vmax < 60),
        shear * c("basin_is_al"),
    ]
    out = np.column_stack(feats)
    out[~np.isfinite(out)] = np.nan
    return out


def _tree_input(x, feature_names):
    e = _engineered(x, feature_names)
    raw = np.asarray(x, dtype=np.float64).copy()
    raw[~np.isfinite(raw)] = np.nan
    return np.hstack([raw, e])


def _make_lr(kind=("linear", 0.05)):
    shape, c = kind
    if shape == "linear":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=c, max_iter=5000),
        )
    # additive spline logistic model: lets each predictor act nonlinearly
    # (e.g. RI likelihood peaking at moderate intensity, threshold-like shear)
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=5000),
    )


_LR_KINDS = [("linear", 0.05), ("spline", 0.005), ("spline", 0.02)]


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
    )


class Model:
    def __init__(self, lr, gbs, w, names):
        self.lr = lr
        self.gbs = gbs
        self.w = w
        self.names = list(names)

    def predict(self, x):
        p_lr = self.lr.predict_proba(_engineered(x, self.names))[:, 1]
        t = _tree_input(x, self.names)
        p_gb = np.mean([g.predict_proba(t)[:, 1] for g in self.gbs], axis=0)
        return self.w * p_lr + (1.0 - self.w) * p_gb


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    xe = _engineered(fit_x, names)
    xt = _tree_input(fit_x, names)

    w = 0.5
    kind = _LR_KINDS[0]
    if y.sum() >= 20 and (len(y) - y.sum()) >= 20:
        oof_lrs = np.zeros((len(_LR_KINDS), len(y)))
        oof_gb = np.zeros(len(y))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in skf.split(xe, y):
            for i, k in enumerate(_LR_KINDS):
                m = _make_lr(k).fit(xe[tr], y[tr])
                oof_lrs[i, te] = m.predict_proba(xe[te])[:, 1]
            oof_gb[te] = _make_gb().fit(xt[tr], y[tr]).predict_proba(xt[te])[:, 1]
        # pick the linear-side model by out-of-fold Brier
        best = int(np.argmin(np.mean((oof_lrs - y[None, :]) ** 2, axis=1)))
        kind = _LR_KINDS[best]
        oof_lr = oof_lrs[best]
        grid = np.linspace(0.0, 1.0, 21)
        scores = [np.mean((g * oof_lr + (1 - g) * oof_gb - y) ** 2) for g in grid]
        w = float(grid[int(np.argmin(scores))])
        # shrink toward an even blend for robustness
        w = 0.5 * w + 0.25

    lr = _make_lr(kind).fit(xe, y)
    gbs = [_make_gb(seed).fit(xt, y) for seed in range(5)]
    return Model(lr, gbs, w, names)


def predict(model, x, feature_names):
    p = model.predict(np.asarray(x, dtype=np.float64))
    return np.clip(p, 0.001, 0.999)
