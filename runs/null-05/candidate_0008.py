"""Rapid-intensification probability: blend of bagged gradient boosting and logistic regression.

Physically motivated derived features (recent intensity trend, intensification
potential VMPI minus current intensity, ocean and shear terms) are appended to the
raw SHIPS-style columns. A histogram gradient-boosting classifier (native NaN
handling, early stopping on log-loss) is averaged with an L2 logistic regression
on median-imputed, standardized, clipped features; both are probabilistic models
trained on log-loss, so the blend stays reasonably calibrated for the Brier score.
An extra-trees forest on median-imputed features is blended in as a third,
decorrelated component to reduce the variance of the averaged probabilities,
and a bootstrapped random forest adds a fourth, differently randomized component.
The components are combined by a logistic stacker fit on out-of-fold component
logits, which learns the blend weights and recalibrates the averaged probabilities.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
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
    mpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    irsd = _col(x, names, "IRM1_p03") / 10.0
    ir40 = _col(x, names, "IRM1_p09")
    land = _col(x, names, "distance_to_land_km")
    d200 = _col(x, names, "D200_h+000")
    irmin = _col(x, names, "IRM1_p15") / 10.0
    irin = _col(x, names, "IRM1_p16") / 10.0
    doy = _col(x, names, "day_of_year")
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = mpi - v0
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            pot,
            pot / np.maximum(mpi, 1.0),
            shdc * 1.0,
            shrd * shdc,
            pot / (1.0 + shdc),
            0.5 * (rhlo + rhmd),
            np.log1p(np.clip(ohc, 0, None)),
            sst,
            irsd,
            ir40,
            np.log1p(np.clip(land, 0, None)),
            v0 * v0 / 100.0,
            d200,
            irin - irmin,
            pot * 0.5 * (rhlo + rhmd) / 100.0,
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(2.0 * np.pi * doy / 365.25),
        ])
    return np.column_stack([x, extra])


class Model:
    def __init__(self, gbm, lr, med, mu, sd, prior):
        self.gbm = gbm
        self.lr = lr
        self.med = med
        self.mu = mu
        self.sd = sd
        self.prior = prior
        self.et = None
        self.rf = None
        self.stack = None

    def linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        return np.clip((f - self.mu) / self.sd, -5.0, 5.0)


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _fit_components(f, y, n_seeds, n_trees, seed0):
    gbms = []
    for seed in range(n_seeds):
        gbm = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=600,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=40,
            scoring="loss",
            random_state=seed0 + seed,
        )
        gbm.fit(f, y)
        gbms.append(gbm)

    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(f), f, med)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    model = Model(gbms, None, med, mu, sd, float(np.mean(y)))
    lr = LogisticRegression(C=0.05, max_iter=2000)
    lr.fit(model.linear_input(f), y)
    model.lr = lr
    # Randomized trees on median-imputed features add a decorrelated, averaging
    # component whose leaf-frequency probabilities are smooth and well calibrated.
    et = ExtraTreesClassifier(
        n_estimators=n_trees,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=seed0,
    )
    et.fit(filled, y)
    model.et = et
    # Bootstrapped random forest with best-split trees: a further decorrelated
    # averaging component between the extra-trees forest and boosting.
    rf = RandomForestClassifier(
        n_estimators=n_trees,
        min_samples_leaf=10,
        max_features=0.3,
        max_samples=0.7,
        n_jobs=-1,
        random_state=seed0 + 1,
    )
    rf.fit(filled, y)
    model.rf = rf
    return model


def _component_probs(model, f):
    filled = np.where(np.isfinite(f), f, model.med)
    return np.column_stack([
        np.mean([g.predict_proba(f)[:, 1] for g in model.gbm], axis=0),
        model.lr.predict_proba(model.linear_input(f))[:, 1],
        model.et.predict_proba(filled)[:, 1],
        model.rf.predict_proba(filled)[:, 1],
    ])


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    f[~np.isfinite(f)] = np.nan
    prior = float(np.mean(y))
    if y.min() == y.max():
        return Model(None, None, None, None, None, prior)

    model = _fit_components(f, y, 5, 500, 0)
    model.prior = prior
    # Out-of-fold component predictions train a logistic stacker on their logits,
    # replacing hand-set blend weights with learned weights plus recalibration.
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits >= 2:
        oof = np.zeros((len(y), 4))
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for k, (tr, te) in enumerate(folds.split(f, y)):
            sub = _fit_components(f[tr], y[tr], 2, 200, 100 + 10 * k)
            oof[te] = _component_probs(sub, f[te])
        stack = LogisticRegression(C=1.0, max_iter=2000)
        stack.fit(_logit(oof), y)
        # Only trust the stacker when it weights every component non-negatively.
        if np.all(stack.coef_ >= 0.0) and np.all(np.isfinite(stack.coef_)):
            model.stack = stack
    return model


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    f = _features(x, feature_names)
    f[~np.isfinite(f)] = np.nan
    if model.stack is not None and model.et is not None and model.rf is not None:
        comp = _component_probs(model, f)
        p = model.stack.predict_proba(_logit(comp))[:, 1]
        p = np.where(np.isfinite(p), p, model.prior)
        return np.clip(p, 0.0, 1.0)
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbm], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    if model.et is not None:
        p_et = model.et.predict_proba(np.where(np.isfinite(f), f, model.med))[:, 1]
        if model.rf is not None:
            p_rf = model.rf.predict_proba(np.where(np.isfinite(f), f, model.med))[:, 1]
            p = 0.4 * p_gbm + 0.25 * p_lr + 0.2 * p_et + 0.15 * p_rf
        else:
            p = 0.45 * p_gbm + 0.3 * p_lr + 0.25 * p_et
    else:
        p = 0.6 * p_gbm + 0.4 * p_lr
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
