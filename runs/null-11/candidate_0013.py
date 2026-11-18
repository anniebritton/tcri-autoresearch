"""Rapid-intensification probability: blend of a regularised logistic regression on
physically motivated SHIPS-RII-style predictors and a shallow gradient-boosted tree
model on all columns plus the engineered predictors, the latter averaged over seeds.
The blend weight is chosen by out-of-fold Brier score rather than fixed at one half.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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


def _make_lr():
    # Columns that are entirely missing break the imputer's output width; keep_empty_features handles it.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def _fit_gb_bag(xa, y, seeds):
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


def _choose_weight(x, eng, y):
    """Pick the logistic share of the blend by out-of-fold Brier score."""
    xa = np.hstack([x, eng])
    oof_lr = np.full(len(y), np.nan)
    oof_gb = np.full(len(y), np.nan)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in cv.split(xa, y):
        if len(np.unique(y[tr])) < 2:
            return 0.5
        oof_lr[te] = _make_lr().fit(eng[tr], y[tr]).predict_proba(eng[te])[:, 1]
        bag = _fit_gb_bag(xa[tr], y[tr], range(3))
        oof_gb[te] = np.mean([m.predict_proba(xa[te])[:, 1] for m in bag], axis=0)
    grid = np.linspace(0.0, 1.0, 21)
    scores = [np.mean((w * oof_lr + (1.0 - w) * oof_gb - y) ** 2) for w in grid]
    # Shrink toward an even blend so a noisy optimum cannot swing the weight to an extreme.
    return float(np.clip(0.5 * grid[int(np.argmin(scores))] + 0.25, 0.2, 0.8))


def fit(fit_x, fit_y, feature_names):
    x = _clean(fit_x)
    y = np.asarray(fit_y, dtype=np.float64).round().astype(int)
    base = float(np.mean(y))
    eng = _clean(_engineered(x, feature_names))
    w_lr = _choose_weight(x, eng, y)
    lr = _make_lr().fit(eng, y)
    gb = _fit_gb_bag(np.hstack([x, eng]), y, range(7))
    return Model(lr, gb, w_lr, base)


def predict(model, x, feature_names):
    return model.predict(x, feature_names)
