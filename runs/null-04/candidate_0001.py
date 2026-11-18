"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity trend, potential intensity
headroom, shear and ocean summaries) are added to the raw columns. A regularised
histogram gradient-boosting classifier and an L2 logistic regression on standardised,
clipped, median-imputed inputs are fitted separately; their probabilities are combined
by a logistic stacker fitted on out-of-fold logits, which learns the blend weights and
recalibrates the result.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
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


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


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


class _Linear:
    def __init__(self, f, y):
        med = np.nanmedian(f, axis=0)
        self.med = np.where(np.isfinite(med), med, 0.0)
        filled = np.where(np.isnan(f), self.med, f)
        self.lo = np.percentile(filled, 1, axis=0)
        self.hi = np.percentile(filled, 99, axis=0)
        clipped = np.clip(filled, self.lo, self.hi)
        self.mu = clipped.mean(axis=0)
        sd = clipped.std(axis=0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        self.lr = LogisticRegression(C=0.05, max_iter=5000)
        self.lr.fit((clipped - self.mu) / self.sd, y)

    def predict(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        f = np.clip(f, self.lo, self.hi)
        return self.lr.predict_proba((f - self.mu) / self.sd)[:, 1]


class _Model:
    def __init__(self, gbms, linear, stacker):
        self.gbms = gbms
        self.linear = linear
        self.stacker = stacker

    def predict(self, f):
        f = np.where(np.isfinite(f), f, np.nan)
        p_gb = np.mean([g.predict_proba(f)[:, 1] for g in self.gbms], axis=0)
        p_lr = self.linear.predict(f)
        z = np.column_stack([_logit(p_gb), _logit(p_lr)])
        return self.stacker.predict_proba(z)[:, 1]


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    f = np.where(np.isfinite(f), f, np.nan)
    y = np.asarray(fit_y).astype(int)

    # Out-of-fold predictions from both base models train the stacker.
    oof = np.zeros((len(y), 2))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(folds.split(f, y)):
        g = _make_gbm(100 + k).fit(f[tr], y[tr])
        oof[te, 0] = g.predict_proba(f[te])[:, 1]
        oof[te, 1] = _Linear(f[tr], y[tr]).predict(f[te])
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(np.column_stack([_logit(oof[:, 0]), _logit(oof[:, 1])]), y)

    gbms = [_make_gbm(seed).fit(f, y) for seed in range(5)]
    return _Model(gbms, _Linear(f, y), stacker)


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p = model.predict(f)
    return np.clip(p, 0.0, 1.0)
