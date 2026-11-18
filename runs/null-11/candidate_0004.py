"""Rapid-intensification probability: blend of a regularised logistic regression on
physically motivated SHIPS-RII-style predictors and a gradient-boosted tree model on
all columns plus the engineered predictors. The tree shape, number of boosting rounds,
logistic penalty and blend weight are all chosen from 5-fold out-of-fold Brier scores.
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
        c("IRM1_p03") / 10.0,
        c("IRM1_p09"),
        v0 / np.where(vmpi > 0, vmpi, np.nan),
        np.clip(pot, 0, None) * rhmd / 100.0,
        np.clip(pot, 0, None) / (1.0 + shear / 10.0),
        np.isnan(v12).astype(np.float64),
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
        p_gb = np.mean([gb.predict_proba(xa)[:, 1] for gb in self.gb], axis=0)
        p = self.w_lr * p_lr + (1.0 - self.w_lr) * p_gb
        p = np.where(np.isfinite(p), p, self.base)
        return np.clip(p, 0.001, 0.999)


# Candidate tree shapes: (max_leaf_nodes, min_samples_leaf, l2_regularization).
_GB_SHAPES = [(4, 40, 1.0), (8, 40, 1.0), (8, 100, 3.0), (16, 80, 3.0)]
_GB_MAX_ITER = 500
_LR_CS = [0.01, 0.03, 0.1, 0.3, 1.0]


def _make_lr(c):
    # Columns that are entirely missing break the imputer's output width; keep_empty_features handles it.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_gb(shape, n_iter, seed):
    leaves, min_leaf, l2 = shape
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf,
        l2_regularization=l2,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def fit(fit_x, fit_y, feature_names):
    x = _clean(fit_x)
    y = np.asarray(fit_y, dtype=np.float64).round().astype(int)
    base = float(np.mean(y))
    eng = _clean(_engineered(x, feature_names))
    xa = np.hstack([x, eng])

    shape, n_iter, c_lr, w_lr = _GB_SHAPES[1], 200, 0.1, 0.5
    if y.sum() >= 25 and (len(y) - y.sum()) >= 25:
        n = len(y)
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(xa, y))
        # Out-of-fold probabilities after every boosting round, for every tree shape.
        oof_gb = np.zeros((len(_GB_SHAPES), _GB_MAX_ITER, n), dtype=np.float32)
        for tr, te in folds:
            for k, sh in enumerate(_GB_SHAPES):
                gb = _make_gb(sh, _GB_MAX_ITER, 0).fit(xa[tr], y[tr])
                for i, pr in enumerate(gb.staged_predict_proba(xa[te])):
                    oof_gb[k, i, te] = pr[:, 1]
        sse = np.mean((oof_gb - y[None, None, :]) ** 2, axis=2)
        # Skip the first rounds so a degenerate near-constant model is never chosen.
        sse[:, :20] = np.inf
        k, i = np.unravel_index(int(np.argmin(sse)), sse.shape)
        shape, n_iter = _GB_SHAPES[k], int(i) + 1
        best_gb = oof_gb[k, i].astype(np.float64)

        oof_lr = np.zeros((len(_LR_CS), n))
        for tr, te in folds:
            for j, c in enumerate(_LR_CS):
                oof_lr[j, te] = _make_lr(c).fit(eng[tr], y[tr]).predict_proba(eng[te])[:, 1]
        j = int(np.argmin(np.mean((oof_lr - y[None, :]) ** 2, axis=1)))
        c_lr = _LR_CS[j]

        grid = np.linspace(0.0, 1.0, 21)
        scores = [np.mean((w * oof_lr[j] + (1 - w) * best_gb - y) ** 2) for w in grid]
        # Shrink toward an equal blend to limit overfitting of the weight.
        w_lr = 0.5 * float(grid[int(np.argmin(scores))]) + 0.25
        # The final models see 25% more data than each fold model, so allow a few more rounds.
        n_iter = int(round(n_iter * 1.1))

    lr = _make_lr(c_lr).fit(eng, y)
    gbs = [_make_gb(shape, n_iter, seed).fit(xa, y) for seed in range(3)]
    return Model(lr, gbs, w_lr, base)


def predict(model, x, feature_names):
    return model.predict(x, feature_names)
