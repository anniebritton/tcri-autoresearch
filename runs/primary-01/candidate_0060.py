"""Rapid-intensification probability: stacked logistic regression, seed-bagged
gradient boosting, and a random forest on SHIPS predictors plus engineered
RI-relevant features, plus a spline (GAM-style) logistic model on key RI predictors
with Atlantic / eastern-Pacific interactions.

Out-of-fold predictions of the four base models are combined by a logistic stacker on
their logits (which also recalibrates them), then base models are refit on all rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

_GB_SEEDS = (0, 1, 2, 3, 4)


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    c = lambda n: _col(x, names, n)
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12_fill = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    shdc = c("SHDC_h+000") / 10.0
    rhmd = c("RHMD_h+000")
    ohc = np.where(np.isnan(c("NOHC_h+000")), c("COHC_h+000"), c("NOHC_h+000"))
    doy = c("day_of_year")
    ang = 2.0 * np.pi * doy / 365.25
    ir_trend = [c("IRM1_p%02d" % k) - c("IRM3_p%02d" % k) for k in (2, 3, 8, 10, 16)]
    with np.errstate(divide="ignore", invalid="ignore"):
        pot_frac = pot / np.where(vmpi > 0, vmpi, np.nan)
    extra = np.column_stack([
        dv6,
        dv12_fill,
        pot,
        np.log1p(np.clip(pot, 0, None)),
        pot_frac,
        v0 ** 2 / 100.0,
        np.isnan(v12).astype(float),
        np.isnan(c("IRM1_p02")).astype(float),
        np.log1p(np.clip(shdc, 0, None)),
        np.clip(pot, 0, None) / (1.0 + shdc),
        rhmd / (1.0 + shdc),
        np.log1p(np.clip(ohc, 0, None)),
        np.log1p(np.clip(c("distance_to_land_km"), 0, None)),
        np.sin(ang),
        np.cos(ang),
        dv12_fill * np.clip(pot, 0, None) / 100.0,
    ] + ir_trend)
    return np.hstack([x, extra])


def _gam_features(x, feature_names):
    """Key RI predictors, duplicated with an Atlantic-basin interaction copy."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    c = lambda n: _col(x, names, n)
    v0 = c("init_intensity_kt")
    dv6 = v0 - c("intensity_6h_before_kt")
    dv12 = v0 - c("intensity_12h_before_kt")
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    ohc = np.where(np.isnan(c("NOHC_h+000")), c("COHC_h+000"), c("NOHC_h+000"))
    core = np.column_stack([
        v0,
        dv12,
        c("VMPI_h+000") - v0,
        c("SHDC_h+000") / 10.0,
        c("SHRG_h+000") / 10.0,
        c("D200_h+000"),
        c("RHLO_h+000"),
        c("RHMD_h+000"),
        np.log1p(np.clip(ohc, 0, None)),
        c("IRM1_p02") / 10.0,
        c("PW01_h+000") / 10.0,
        c("EPOS_h+000") / 10.0,
        c("TWAC_h+000") / 10.0,
        np.abs(c("init_lat")),
    ])
    al = np.nan_to_num(c("basin_is_al"))[:, None]
    return core, al


class _Gam:
    """Additive spline logistic model whose spline terms also interact with basin."""

    def fit(self, core, al, y):
        self.imp = SimpleImputer(strategy="median").fit(core)
        self.spl = SplineTransformer(
            n_knots=5, degree=3, knots="quantile", extrapolation="linear"
        ).fit(self.imp.transform(core))
        B = self._design(core, al, scale=False)
        self.sc = StandardScaler().fit(B)
        self.lr = LogisticRegression(C=0.05, max_iter=5000).fit(self.sc.transform(B), y)
        return self

    def _design(self, core, al, scale=True):
        S = self.spl.transform(self.imp.transform(core))
        B = np.hstack([S, S * al, al])
        return self.sc.transform(B) if scale else B

    def predict_proba(self, core, al):
        return self.lr.predict_proba(self._design(core, al))


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=3000),
    )


def _make_gb(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_rf():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


def _fit_gb(X, y):
    return [_make_gb(s).fit(X, y) for s in _GB_SEEDS]


def _pred_gb(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(al, *ps):
    L = np.column_stack([_logit(p) for p in ps])
    return np.hstack([L, L * al, al])


def fit(fit_x, fit_y, feature_names):
    X = _features(fit_x, feature_names)
    G, al = _gam_features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    stacker = None
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits >= 2:
        oof_lr = np.zeros(len(y))
        oof_gb = np.zeros(len(y))
        oof_rf = np.zeros(len(y))
        oof_gam = np.zeros(len(y))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, te in skf.split(X, y):
            oof_lr[te] = _make_lr().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            oof_gb[te] = _pred_gb(_fit_gb(X[tr], y[tr]), X[te])
            oof_rf[te] = _make_rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            oof_gam[te] = _Gam().fit(G[tr], al[tr], y[tr]).predict_proba(G[te], al[te])[:, 1]
        S = _stack_x(al, oof_lr, oof_gb, oof_rf, oof_gam)
        stacker = LogisticRegression(C=0.3, max_iter=1000).fit(S, y)
        # Fall back to a simple average if stacking doesn't beat it out of fold.
        avg = 0.5 * (oof_lr + oof_gb)
        if np.mean((stacker.predict_proba(S)[:, 1] - y) ** 2) > np.mean((avg - y) ** 2):
            stacker = None

    lr = _make_lr().fit(X, y)
    gb = _fit_gb(X, y)
    rf = _make_rf().fit(X, y)
    gam = _Gam().fit(G, al, y)
    return {"const": None, "lr": lr, "gb": gb, "rf": rf, "gam": gam, "stacker": stacker}


def predict(model, x, feature_names):
    if model["const"] is not None:
        return np.full(len(x), model["const"])
    X = _features(x, feature_names)
    p_lr = model["lr"].predict_proba(X)[:, 1]
    p_gb = _pred_gb(model["gb"], X)
    p_rf = model["rf"].predict_proba(X)[:, 1]
    G, al = _gam_features(x, feature_names)
    p_gam = model["gam"].predict_proba(G, al)[:, 1]
    if model["stacker"] is not None:
        S = _stack_x(al, p_lr, p_gb, p_rf, p_gam)
        p = model["stacker"].predict_proba(S)[:, 1]
    else:
        p = 0.5 * (p_lr + p_gb)
    return np.clip(p, 0.0, 1.0)
