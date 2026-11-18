"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity trend, potential intensity
headroom, shear and ocean summaries) are added to the raw columns. A regularised
histogram gradient-boosting classifier and an L2 logistic regression on standardised,
clipped, median-imputed inputs are fitted separately; a random forest on the
median-imputed inputs adds a third, more diverse member. The three probabilities
are averaged with simplex weights chosen to minimise out-of-fold Brier score and
shrunk halfway towards fixed prior weights.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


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


class _Model:
    def __init__(self, gbms, lr, rf, med, mu, sd, lo, hi, w):
        self.gbms = gbms
        self.rf = rf
        self.lr = lr
        self.med = med
        self.mu = mu
        self.sd = sd
        self.lo = lo
        self.hi = hi
        self.w = w

    def _linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        f = np.clip(f, self.lo, self.hi)
        return (f - self.mu) / self.sd

    def predict(self, f):
        f = np.where(np.isfinite(f), f, np.nan)
        p_gb = np.mean([g.predict_proba(f)[:, 1] for g in self.gbms], axis=0)
        p_lr = self.lr.predict_proba(self._linear_input(f))[:, 1]
        p_rf = self.rf.predict_proba(np.where(np.isnan(f), self.med, f))[:, 1]
        w_gb, w_lr, w_rf = self.w
        return w_gb * p_gb + w_lr * p_lr + w_rf * p_rf


def _make_gbm(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_rf(n_trees, seed):
    return RandomForestClassifier(
        n_estimators=n_trees,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=seed,
    )


def _fit_linear(f, y):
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
    lr.fit((clipped - mu) / sd, y)
    return lr, med, mu, sd, lo, hi


def _blend_weights(oof, y, prior):
    """Simplex weights minimising out-of-fold Brier, shrunk halfway to the prior."""
    best, best_w = np.inf, np.asarray(prior)
    grid = np.arange(0.0, 1.0001, 0.05)
    for a in grid:
        for b in grid:
            if a + b > 1.0 + 1e-9:
                continue
            w = np.array([a, b, max(0.0, 1.0 - a - b)])
            score = np.mean((oof @ w - y) ** 2)
            if score < best:
                best, best_w = score, w
    w = 0.5 * best_w + 0.5 * np.asarray(prior)
    return tuple(w / w.sum())


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    f = np.where(np.isfinite(f), f, np.nan)
    y = np.asarray(fit_y).astype(int)
    prior = (0.45, 0.3, 0.25)

    # Out-of-fold probabilities from each member choose the blend weights.
    oof = np.zeros((len(y), 3))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(folds.split(f, y)):
        oof[te, 0] = _make_gbm(100 + k).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        lr, med, mu, sd, lo, hi = _fit_linear(f[tr], y[tr])
        z = np.clip(np.where(np.isnan(f[te]), med, f[te]), lo, hi)
        oof[te, 1] = lr.predict_proba((z - mu) / sd)[:, 1]
        rf = _make_rf(200, 100 + k).fit(np.where(np.isnan(f[tr]), med, f[tr]), y[tr])
        oof[te, 2] = rf.predict_proba(np.where(np.isnan(f[te]), med, f[te]))[:, 1]
    w = _blend_weights(oof, y, prior)

    gbms = [_make_gbm(seed).fit(f, y) for seed in range(5)]
    lr, med, mu, sd, lo, hi = _fit_linear(f, y)
    rf = _make_rf(500, 0)
    rf.fit(np.where(np.isnan(f), med, f), y)
    rf.n_jobs = 1

    return _Model(gbms, lr, rf, med, mu, sd, lo, hi, w)


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p = model.predict(f)
    return np.clip(p, 0.0, 1.0)
