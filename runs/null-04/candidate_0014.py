"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity trend, potential intensity
headroom, shear and ocean summaries) are added to the raw columns. A regularised
histogram gradient-boosting classifier and an L2 logistic regression on standardised,
clipped, median-imputed inputs are fitted separately; a random forest on the
median-imputed inputs adds a third, more diverse member, extremely randomised trees
add a fourth, smoother member, and a small weight-decayed neural network on the
linear model's inputs adds a fifth. The members are combined by a logistic stacker on
their logits (non-negative weights plus intercept) fitted by minimising the Brier
score of out-of-fold predictions from contiguous, unshuffled folds, so that the blend
weights and the overall calibration are learnt rather than fixed. The number of
boosting iterations is likewise chosen by the out-of-fold Brier score of the staged
boosting predictions from the same folds.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhmd = _col(x, names, "RHMD_h+000")
    rhlo = _col(x, names, "RHLO_h+000")
    nohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    pw = _col(x, names, "PW01_h+000") / 10.0
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = vmpi - v0
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            pot,
            pot / np.maximum(vmpi, 1.0),
            shdc * np.clip(pot, 0, None),
            np.log1p(np.clip(shdc, 0, None)),
            np.log1p(np.clip(shrd, 0, None)),
            np.log1p(np.clip(nohc, 0, None)),
            sst - 26.0,
            (rhmd + rhlo) / 2.0,
            ir_sd,
            ir_cold - ir_cold3,
            pw,
            (v0 >= 35) & (v0 <= 100),
        ]).astype(np.float64)
    return np.hstack([x, extra])


_MAX_GBM_ITER = 900
_MIN_GBM_ITER = 50

_DEFAULT_W = (0.35, 0.2, 0.15, 0.15, 0.15)


class _Model:
    def __init__(self, gbms, lr, rf, et, mlps, med, mu, sd, lo, hi, w):
        self.gbms = gbms
        self.mlps = mlps
        self.et = et
        self.rf = rf
        self.lr = lr
        self.med = med
        self.mu = mu
        self.sd = sd
        self.lo = lo
        self.hi = hi
        self.w = w
        self.stack = None

    def _linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        f = np.clip(f, self.lo, self.hi)
        return (f - self.mu) / self.sd

    def member_probs(self, f):
        f = np.where(np.isfinite(f), f, np.nan)
        p_gb = np.mean([g.predict_proba(f)[:, 1] for g in self.gbms], axis=0)
        z = self._linear_input(f)
        p_lr = self.lr.predict_proba(z)[:, 1]
        p_nn = np.mean([m.predict_proba(z)[:, 1] for m in self.mlps], axis=0)
        filled = np.where(np.isnan(f), self.med, f)
        p_rf = self.rf.predict_proba(filled)[:, 1]
        p_et = self.et.predict_proba(filled)[:, 1]
        return np.column_stack([p_gb, p_lr, p_rf, p_et, p_nn])

    def predict(self, f):
        p = self.member_probs(f)
        if self.stack is None:
            return p @ np.asarray(self.w)
        return expit(self.stack[0] + _stack_input(p) @ self.stack[1:])


def _fit_members(f, y, n_gbm=5, n_trees=500, n_mlp=5, gbm_iter=300):
    gbms = []
    for seed in range(n_gbm):
        g = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=gbm_iter,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=False,
            random_state=seed,
        )
        g.fit(f, y)
        gbms.append(g)

    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isnan(f), med, f)
    lo = np.percentile(filled, 1, axis=0)
    hi = np.percentile(filled, 99, axis=0)
    clipped = np.clip(filled, lo, hi)
    mu = clipped.mean(axis=0)
    sd = clipped.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    lr = LogisticRegression(C=0.05, max_iter=5000)
    z = (clipped - mu) / sd
    lr.fit(z, y)

    # A small, heavily weight-decayed network: a smooth non-linear member whose
    # errors differ from both the trees and the linear model.
    mlps = []
    for seed in range(n_mlp):
        m = MLPClassifier(
            hidden_layer_sizes=(32,),
            alpha=3.0,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=False,
            random_state=seed,
        )
        m.fit(z, y)
        mlps.append(m)

    rf = RandomForestClassifier(
        n_estimators=n_trees,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=0,
    )
    rf.fit(filled, y)
    rf.n_jobs = 1

    et = ExtraTreesClassifier(
        n_estimators=n_trees,
        min_samples_leaf=10,
        max_features=0.4,
        n_jobs=-1,
        random_state=0,
    )
    et.fit(filled, y)
    et.n_jobs = 1

    return _Model(gbms, lr, rf, et, mlps, med, mu, sd, lo, hi, _DEFAULT_W)


def _stack_input(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


def _fit_stacker(oof, y):
    z = _stack_input(oof)
    w0 = np.asarray(_DEFAULT_W)
    start = np.concatenate([[0.0], w0])

    def loss(theta):
        p = expit(theta[0] + z @ theta[1:])
        r = p - y
        # Brier score plus a light pull towards the fixed weights.
        pen = 1e-3 * np.sum((theta[1:] - w0) ** 2)
        grad_eta = 2.0 * r * p * (1 - p) / len(y)
        grad = np.concatenate([[grad_eta.sum()], z.T @ grad_eta])
        grad[1:] += 2e-3 * (theta[1:] - w0)
        return np.mean(r ** 2) + pen, grad

    bounds = [(None, None)] + [(0.0, None)] * z.shape[1]
    res = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=bounds)
    theta = res.x if res.success and np.all(np.isfinite(res.x)) else None
    if theta is None or np.sum(theta[1:]) <= 0:
        return None
    return theta


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    f = np.where(np.isfinite(f), f, np.nan)
    y = np.asarray(fit_y).astype(int)

    # Out-of-fold member predictions from contiguous folds, which keep most
    # consecutive fixes of one storm in the same fold if rows are time-ordered.
    n_folds = 5
    oof = np.zeros((len(y), len(_DEFAULT_W)))
    # Per-stage out-of-fold boosting probabilities, so the number of boosting
    # iterations is chosen by out-of-fold Brier score instead of being fixed.
    staged = np.zeros((_MAX_GBM_ITER, len(y)))
    ok = True
    for idx in np.array_split(np.arange(len(y)), n_folds):
        train = np.ones(len(y), dtype=bool)
        train[idx] = False
        if y[train].min() == y[train].max():
            ok = False
            break
        m = _fit_members(f[train], y[train], n_gbm=2, n_trees=300, n_mlp=2,
                         gbm_iter=_MAX_GBM_ITER)
        oof[idx] = m.member_probs(f[idx])
        for g in m.gbms:
            for k, p in enumerate(g.staged_predict_proba(f[idx])):
                staged[k, idx] += p[:, 1] / len(m.gbms)

    gbm_iter = 300
    if ok:
        brier = np.mean((staged - y) ** 2, axis=1)[_MIN_GBM_ITER - 1:]
        # Fewest iterations within a hair of the best, for stability.
        k = _MIN_GBM_ITER - 1 + int(np.argmax(brier <= brier.min() + 1e-5))
        gbm_iter = k + 1
        oof[:, 0] = staged[k]

    model = _fit_members(f, y, gbm_iter=gbm_iter)
    model.gbm_iter = gbm_iter
    if ok:
        model.stack = _fit_stacker(oof, y.astype(np.float64))
    return model


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p = model.predict(f)
    return np.clip(p, 0.0, 1.0)
