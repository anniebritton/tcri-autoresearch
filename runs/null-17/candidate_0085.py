"""Rapid-intensification probability: blend of a SHIPS-RII-style logistic model and
gradient-boosted trees on all predictors plus physically motivated derived features.

Each row's prediction depends only on that row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _col(x, names, key):
    if key in names:
        return x[:, names.index(key)].astype(np.float64)
    return np.full(len(x), np.nan)


def _derived(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    d200 = _col(x, names, "D200_h+000")
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    ir_cold3 = _col(x, names, "IRM3_p09")
    epos = _col(x, names, "EPOS_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")

    pot = vmpi - v0
    feats = [
        v0,
        v0 - v12,
        v0 - v6,
        pot,
        pot / np.maximum(vmpi, 1.0),
        shdc,
        shrd,
        shdc * np.sin(np.clip(lat, -90, 90) * np.pi / 180.0),
        rhlo,
        rhmd,
        ohc,
        sst,
        d200,
        ir_sd,
        ir_cold,
        ir_mean,
        ir_mean - ir_mean3,
        ir_cold - ir_cold3,
        epos,
        np.log1p(np.clip(land, 0, None)),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        v0 * v0 / 100.0,
    ]
    return np.column_stack(feats)


class Model:
    def __init__(self, lr, gbs, w_lr, stack=None, lr_aug=None):
        self.lr = lr
        self.lr_aug = lr_aug
        self.gbs = gbs
        self.w_lr = w_lr
        self.stack = stack


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(p_lr, p_gb):
    return np.column_stack([_logit(p_lr), _logit(p_gb)])


_TREES = ((15, 40), (7, 80), (31, 20))


def _gb(seed, n_iter, early, tree=_TREES[0]):
    return HistGradientBoostingClassifier(
        learning_rate=0.015,
        max_iter=n_iter,
        max_leaf_nodes=tree[0],
        min_samples_leaf=tree[1],
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=early,
        validation_fraction=0.15 if early else None,
        n_iter_no_change=40,
        scoring="neg_brier_score",
        random_state=seed,
    )


def _lr(c):
    """Logistic arm; c is (C, spline). With spline, each predictor enters through a
    cubic B-spline basis, an additive model that can learn the saturating, threshold-
    like responses the operational RII encodes by hand."""
    c, spline = c
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if spline:
        steps.append(SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"))
    steps += [StandardScaler(), LogisticRegression(C=c, max_iter=3000)]
    return make_pipeline(*steps)


# Fixed spline-logistic arm whose logit is offered to the trees as an extra column.
_AUG_C = (0.01, True)


def _oof_logit(d, y, c=_AUG_C):
    """Out-of-fold logistic logits on contiguous blocks, so the trees never see a
    logit fitted on their own row (or its storm)."""
    z = np.zeros(len(y))
    for tr, te in KFold(n_splits=5, shuffle=False).split(d):
        if y[tr].min() == y[tr].max():
            z[te] = _logit(np.full(len(te), y.mean()))
        else:
            z[te] = _logit(_lr(c).fit(d[tr], y[tr]).predict_proba(d[te])[:, 1])
    return z


_CS = tuple((c, False) for c in (0.03, 0.1, 0.3, 1.0)) + tuple(
    (c, True) for c in (0.003, 0.01, 0.03, 0.1)
)


def _choose(full, d, y, max_iter=1200):
    """Pick tree size, boosting length, logistic C and blend weight on contiguous blocks.

    Cases from one storm are adjacent and strongly correlated, so a random
    early-stopping split leaks and lets the trees run too long. Returns None if
    CV is unusable.
    """
    if len(y) < 500:
        return None
    n = len(y)
    # Each tree shape is tried on the raw columns and again with the out-of-fold
    # spline-logistic logit appended, letting the trees boost on top of the smooth
    # additive model instead of relearning its monotone responses split by split.
    configs = [(tree, aug) for aug in (False, True) for tree in _TREES]
    staged = np.zeros((len(configs), n, max_iter), dtype=np.float32)
    p_lr = np.zeros((n, len(_CS)))
    for tr, te in KFold(n_splits=5, shuffle=False).split(full):
        if y[tr].min() == y[tr].max():
            return None
        z_tr = _oof_logit(d[tr], y[tr])
        z_te = _logit(_lr(_AUG_C).fit(d[tr], y[tr]).predict_proba(d[te])[:, 1])
        for t, (tree, aug) in enumerate(configs):
            x_tr, x_te = full[tr], full[te]
            if aug:
                x_tr = np.column_stack([x_tr, z_tr])
                x_te = np.column_stack([x_te, z_te])
            gb = _gb(0, max_iter, False, tree).fit(x_tr, y[tr])
            k = -1
            for k, p in enumerate(gb.staged_predict_proba(x_te)):
                staged[t, te, k] = p[:, 1]
            staged[t, te, k + 1:] = staged[t, te, k:k + 1]
        for j, c in enumerate(_CS):
            p_lr[te, j] = _lr(c).fit(d[tr], y[tr]).predict_proba(d[te])[:, 1]
    curve = np.mean((staged - y[None, :, None]) ** 2, axis=1)
    curve[:, :99] = np.inf
    t, k = np.unravel_index(np.argmin(curve), curve.shape)
    # The final trees see all the data, not 4/5 of it, so boost a little longer.
    n_iter = int(round((k + 1) * 1.15))
    p_gb = staged[t, :, k].astype(np.float64)
    best = (np.inf, _CS[2], 0.4)
    for j, c in enumerate(_CS):
        for w in np.linspace(0.0, 0.8, 17):
            b = np.mean((w * p_lr[:, j] + (1 - w) * p_gb - y) ** 2)
            if b < best[0]:
                best = (b, c, float(w))
    # Logistic stacking on out-of-fold logits recalibrates the blend; keep it only
    # if it beats the best linear blend on the same out-of-fold predictions.
    stack = None
    for j, c in enumerate(_CS):
        z = _stack_x(p_lr[:, j], p_gb)
        s = LogisticRegression(C=100.0, max_iter=2000).fit(z, y)
        b = np.mean((s.predict_proba(z)[:, 1] - y) ** 2)
        if b < best[0]:
            best = (b, c, best[2])
            stack = s
    return n_iter, configs[t], best[1], best[2], stack


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    d = _derived(fit_x, names)
    d = np.where(np.isfinite(d), d, np.nan)

    full = np.column_stack([fit_x, d])
    chosen = _choose(full, d, y)
    if chosen is None:
        n_iter, (tree, aug), c, w_lr, stack = None, (_TREES[0], False), (0.3, False), 0.4, None
    else:
        n_iter, (tree, aug), c, w_lr, stack = chosen

    lr = _lr(c).fit(d, y)
    lr_aug = None
    if aug:
        lr_aug = _lr(_AUG_C).fit(d, y)
        full = np.column_stack([full, _oof_logit(d, y)])
    gbs = []
    for seed in range(10):
        gb = _gb(seed, 800, True) if n_iter is None else _gb(seed, n_iter, False, tree)
        gb.fit(full, y)
        gbs.append(gb)
    return Model(lr, gbs, w_lr, stack, lr_aug)


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    d = _derived(x, names)
    d = np.where(np.isfinite(d), d, np.nan)
    p_lr = model.lr.predict_proba(d)[:, 1]
    full = np.column_stack([x, d])
    if model.lr_aug is not None:
        full = np.column_stack([full, _logit(model.lr_aug.predict_proba(d)[:, 1])])
    p_gb = np.mean([gb.predict_proba(full)[:, 1] for gb in model.gbs], axis=0)
    if model.stack is not None:
        p = model.stack.predict_proba(_stack_x(p_lr, p_gb))[:, 1]
    else:
        p = model.w_lr * p_lr + (1.0 - model.w_lr) * p_gb
    return np.clip(p, 0.0, 1.0)
