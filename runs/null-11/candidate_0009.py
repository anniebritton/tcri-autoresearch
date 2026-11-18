"""Rapid-intensification probability: blend of a regularised logistic regression on
physically motivated SHIPS-RII-style predictors and a shallow gradient-boosted tree
model on all columns plus the engineered predictors. The boosting length, the
logistic penalty and the blend weight are chosen by stratified cross-validation on
the Brier score, and the final models are refitted on every row instead of holding
out an early-stopping split.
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
        p_gb = self.gb.predict_proba(np.hstack([x, eng]))[:, 1]
        p = self.w_lr * p_lr + (1.0 - self.w_lr) * p_gb
        p = np.where(np.isfinite(p), p, self.base)
        return np.clip(p, 0.001, 0.999)


_C_GRID = (0.02, 0.05, 0.1, 0.3, 1.0)
_MAX_ITER = 600


def _make_lr(c):
    # Columns that are entirely missing break the imputer's output width; keep_empty_features handles it.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def _make_gb(n_iter):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
    )


def fit(fit_x, fit_y, feature_names):
    x = _clean(fit_x)
    y = np.asarray(fit_y, dtype=np.float64).round().astype(int)
    base = float(np.mean(y))
    eng = _clean(_engineered(x, feature_names))
    xa = np.hstack([x, eng])

    c_best, n_best, w_best = 0.1, 150, 0.5
    n_pos = int(y.sum())
    if n_pos >= 25 and len(y) - n_pos >= 25:
        # Out-of-fold predictions for every penalty and every boosting stage, so all
        # three choices are made on rows the models did not see.
        oof_lr = np.zeros((len(_C_GRID), len(y)))
        oof_gb = np.zeros((_MAX_ITER, len(y)))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(xa, y):
            for k, c in enumerate(_C_GRID):
                oof_lr[k, te] = _make_lr(c).fit(eng[tr], y[tr]).predict_proba(eng[te])[:, 1]
            gb = _make_gb(_MAX_ITER).fit(xa[tr], y[tr])
            for s, q in enumerate(gb.staged_predict_proba(xa[te])):
                oof_gb[s, te] = q[:, 1]
        c_best = _C_GRID[int(np.argmin(np.mean((oof_lr - y) ** 2, axis=1)))]
        p_lr = oof_lr[_C_GRID.index(c_best)]
        brier_gb = np.mean((oof_gb - y) ** 2, axis=1)
        n_best = int(np.argmin(brier_gb)) + 1
        p_gb = oof_gb[n_best - 1]
        weights = np.linspace(0.0, 1.0, 21)
        scores = [np.mean((w * p_lr + (1 - w) * p_gb - y) ** 2) for w in weights]
        # Shrink the chosen weight toward an even blend to limit selection noise.
        w_best = 0.5 * float(weights[int(np.argmin(scores))]) + 0.25
        # The full-data model sees 25% more rows than each fold, so it can run a little longer.
        n_best = max(20, int(round(n_best * 1.1)))

    lr = _make_lr(c_best).fit(eng, y)
    gb = _make_gb(n_best).fit(xa, y)
    return Model(lr, gb, w_best, base)


def predict(model, x, feature_names):
    return model.predict(x, feature_names)
