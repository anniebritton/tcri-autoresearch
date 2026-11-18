"""Rapid-intensification probability: blend of a regularised logistic regression on
physically motivated SHIPS-RII-style predictors and a shallow gradient-boosted tree
model on all columns plus the engineered predictors, the latter averaged over seeds.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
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
    ]
    return np.column_stack(feats)


def _clean(a):
    a = np.asarray(a, dtype=np.float64).copy()
    a[~np.isfinite(a)] = np.nan
    return a


class _Additive:
    """Median-impute, clip each engineered predictor to its 1-99 % fit range, expand the
    continuous ones in cubic B-splines, and fit a ridge-penalised logistic regression:
    a GAM-like model that can bend with intensity, shear and potential."""

    def fit(self, eng, y):
        med = np.array([np.nanmedian(col) if np.any(np.isfinite(col)) else 0.0 for col in eng.T])
        self.med = med
        filled = self._fill(eng)
        self.lo = np.percentile(filled, 1, axis=0)
        self.hi = np.percentile(filled, 99, axis=0)
        z = np.clip(filled, self.lo, self.hi)
        nuniq = np.array([len(np.unique(col)) for col in z.T])
        smooth = [i for i in range(z.shape[1]) if self.hi[i] > self.lo[i] and nuniq[i] >= 10]
        rest = [i for i in range(z.shape[1]) if i not in smooth]
        parts = [("spl", SplineTransformer(n_knots=5, degree=3, knots="uniform"), smooth)]
        if rest:
            parts.append(("lin", "passthrough", rest))
        self.pipe = make_pipeline(
            ColumnTransformer(parts),
            StandardScaler(),
            LogisticRegression(C=0.01, max_iter=5000),
        )
        self.pipe.fit(z, y)
        return self

    def _fill(self, eng):
        return np.where(np.isnan(eng), self.med, eng)

    def predict_proba(self, eng):
        z = np.clip(self._fill(eng), self.lo, self.hi)
        return self.pipe.predict_proba(z)


class Model:
    def __init__(self, lr, gb, w_lr, base):
        self.lr = lr
        self.gb = gb
        self.w_lr = w_lr
        self.base = base

    def predict(self, x, feature_names):
        x = _clean(x)
        eng = _clean(_engineered(x, feature_names))
        p_lr = self.lr.predict_proba(eng)[:, 1]
        xa = np.hstack([x, eng])
        p_gb = np.mean([m.predict_proba(xa)[:, 1] for m in self.gb], axis=0)
        p = self.w_lr * p_lr + (1.0 - self.w_lr) * p_gb
        p = np.where(np.isfinite(p), p, self.base)
        return np.clip(p, 0.001, 0.999)


def fit(fit_x, fit_y, feature_names):
    x = _clean(fit_x)
    y = np.asarray(fit_y, dtype=np.float64).round().astype(int)
    base = float(np.mean(y))
    eng = _clean(_engineered(x, feature_names))
    # Spline-additive logistic member; fall back to the plain linear one if it cannot be fitted.
    try:
        lr = _Additive().fit(eng, y)
    except ValueError:
        # Columns that are entirely missing break the imputer's output width; keep_empty_features handles it.
        lr = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000),
        )
        lr.fit(eng, y)
    # Average boosted models over seeds: each draws a different early-stopping holdout and
    # feature subsample, so the bag uses every row and smooths the single-split noise.
    xa = np.hstack([x, eng])
    gb = []
    for seed in range(7):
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
    return Model(lr, gb, 0.5, base)


def predict(model, x, feature_names):
    return model.predict(x, feature_names)
