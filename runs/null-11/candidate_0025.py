"""Rapid-intensification probability: blend of a regularised logistic regression on
physically motivated SHIPS-RII-style predictors (additive splines when they help out of
fold) and a shallow gradient-boosted tree model on all columns plus the engineered
predictors, the latter averaged over seeds.
The blend weight and a Platt recalibration of the blend are learned out of fold.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineered(x, feature_names):
    names = list(feature_names)
    c = lambda n: _col(x, names, n)  # noqa: E731
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    pot = vmpi - v0
    dv12 = v0 - v12
    dv6 = v0 - v6
    shear = c("SHDC_h+000") / 10.0
    shrd = c("SHRD_h+000") / 10.0
    rhlo = c("RHLO_h+000")
    rhmd = c("RHMD_h+000")
    ohc = c("NOHC_h+000")
    sst = c("NSST_h+000") / 10.0
    d200 = c("D200_h+000")
    z850 = c("Z850_h+000")
    irsd = c("IRM1_p05") / 10.0
    pct30 = c("IRM1_p08")
    pct50 = c("IRM1_p10")
    tb_core = c("IRM1_p13") / 10.0
    tb_core3 = c("IRM3_p13") / 10.0
    pw_up = c("PW20_h+000") / 10.0
    epos = c("EPOS_h+000") / 10.0
    land = c("distance_to_land_km")
    feats = [
        v0,
        v0 ** 2 / 100.0,
        pot,
        np.clip(pot, 0, None) ** 2 / 100.0,
        dv12,
        dv6,
        shear,
        shrd,
        shear * np.sqrt(np.clip(v0, 0, None)),
        rhlo,
        rhmd,
        ohc,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        d200,
        z850,
        irsd,
        pct30,
        pct50,
        tb_core,
        tb_core - tb_core3,
        pw_up,
        epos,
        np.log1p(np.clip(land, 0, None)),
        c("basin_is_al"),
        c("TWXC_h+000") / 10.0,
        c("init_lat"),
        # Inner-core convective organisation and moisture used by the SHIPS-RII: brightness
        # temperature mean and spread within 200 km, deep cold-cloud coverage, inner TPW and
        # dry upshear air, plus vortex-removed generalised shear and a seasonal cycle.
        c("IRM1_p02") / 10.0,
        c("IRM1_p03") / 10.0,
        c("IRM1_p09"),
        c("PW21_h+000") / 10.0,
        c("PW19_h+000"),
        c("SHGC_h+000") / 10.0,
        np.cos(2.0 * np.pi * (c("day_of_year") - 250.0) / 365.25),
    ]
    return np.column_stack(feats)


def _clean(a):
    a = np.asarray(a, dtype=np.float64).copy()
    a[~np.isfinite(a)] = np.nan
    return a


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


class Model:
    def __init__(self, lr, gb, w_lr, base, calib=None):
        self.lr = lr
        self.gb = gb
        self.w_lr = w_lr
        self.base = base
        self.calib = calib

    def predict(self, x, feature_names):
        x = _clean(x)
        eng = _clean(_engineered(x, feature_names))
        p_lr = self.lr.predict_proba(eng)[:, 1]
        xa = np.hstack([x, eng])
        p_gb = np.mean([m.predict_proba(xa)[:, 1] for m in self.gb], axis=0)
        p = self.w_lr * p_lr + (1.0 - self.w_lr) * p_gb
        if self.calib is not None:
            a, b = self.calib
            p = 1.0 / (1.0 + np.exp(-(a + b * _logit(p))))
        p = np.where(np.isfinite(p), p, self.base)
        return np.clip(p, 0.001, 0.999)


def _fit_lr(eng, y, spline=False):
    # Columns that are entirely missing break the imputer's output width; keep_empty_features handles it.
    # The spline variant is an additive logistic model: a smooth, penalised curve per predictor,
    # which can bend where RI odds do (a mid-intensity peak, shear and humidity thresholds).
    steps = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if spline:
        steps += [SplineTransformer(n_knots=5, degree=3, knots="quantile"), StandardScaler()]
        steps.append(LogisticRegression(C=0.01, max_iter=5000))
    else:
        steps.append(LogisticRegression(C=0.1, max_iter=2000))
    return make_pipeline(*steps).fit(eng, y)


def _fit_gb(xa, y, seeds):
    # Average boosted models over seeds: each draws a different early-stopping holdout and
    # feature subsample, so the bag uses every row and smooths the single-split noise.
    gb = []
    for seed in seeds:
        m = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=300,
            max_leaf_nodes=8,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=seed,
        )
        gb.append(m.fit(xa, y))
    return gb


def _stack(xa, eng, y):
    """Out-of-fold member predictions, then the blend weight and Platt recalibration that
    minimise out-of-fold Brier. Folds are contiguous blocks so that consecutive fixes of
    one storm (if rows are ordered) mostly stay together, limiting optimistic tree scores."""
    oof_lin = np.full(len(y), np.nan)
    oof_spl = np.full(len(y), np.nan)
    oof_gb = np.full(len(y), np.nan)
    for tr, te in KFold(n_splits=5, shuffle=False).split(xa):
        if len(np.unique(y[tr])) < 2:
            return 0.5, None, False
        oof_lin[te] = _fit_lr(eng[tr], y[tr]).predict_proba(eng[te])[:, 1]
        oof_spl[te] = _fit_lr(eng[tr], y[tr], spline=True).predict_proba(eng[te])[:, 1]
        gb = _fit_gb(xa[tr], y[tr], range(3))
        oof_gb[te] = np.mean([m.predict_proba(xa[te])[:, 1] for m in gb], axis=0)
    # Keep the additive spline member only if it beats the linear one out of fold.
    spline = _brier(oof_spl, y) < _brier(oof_lin, y)
    oof_lr = oof_spl if spline else oof_lin
    grid = np.linspace(0.0, 1.0, 21)
    scores = [_brier(w * oof_lr + (1 - w) * oof_gb, y) for w in grid]
    # Shrink the chosen weight halfway towards the even blend to damp fold noise.
    w = 0.5 * float(grid[int(np.argmin(scores))]) + 0.25
    p = w * oof_lr + (1 - w) * oof_gb
    z = _logit(p).reshape(-1, 1)
    platt = LogisticRegression(C=1.0, max_iter=1000).fit(z, y)
    a, b = float(platt.intercept_[0]), float(platt.coef_[0, 0])
    q = 1.0 / (1.0 + np.exp(-(a + b * z[:, 0])))
    calib = (a, b) if _brier(q, y) < _brier(p, y) and 0.5 < b < 2.0 else None
    return w, calib, spline


def fit(fit_x, fit_y, feature_names):
    x = _clean(fit_x)
    y = np.asarray(fit_y, dtype=np.float64).round().astype(int)
    base = float(np.mean(y))
    eng = _clean(_engineered(x, feature_names))
    xa = np.hstack([x, eng])
    try:
        w_lr, calib, spline = _stack(xa, eng, y)
    except ValueError:
        w_lr, calib, spline = 0.5, None, False
    lr = _fit_lr(eng, y, spline=spline)
    gb = _fit_gb(xa, y, range(7))
    return Model(lr, gb, w_lr, base, calib)


def predict(model, x, feature_names):
    return model.predict(x, feature_names)
