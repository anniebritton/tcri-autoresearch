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
A compact SHIPS-RII-style logistic regression on a few physically chosen
predictors (with curvature terms) adds a low-variance fifth component.
Blend weights and a logit slope/intercept recalibration are fitted on
out-of-fold component probabilities to minimize the Brier score, then shrunk
halfway toward the previous hand-set blend.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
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


# Columns of the derived block (appended after the raw columns) used by the
# compact RII-style model: trends, potential, shear, moisture, ocean, IR, land.
_RII_EXTRA = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


def _rii_input(f, n_raw):
    g = f[:, [n_raw + i for i in _RII_EXTRA]]
    # Intensity recovered from the derived v0 * v0 / 100 column.
    v0 = np.sqrt(np.clip(f[:, [n_raw + 13]], 0.0, None) * 100.0)
    pot = f[:, [n_raw + 2]]
    shdc = f[:, [n_raw + 4]]
    # Curvature: RI odds peak at moderate intensity and fall off at strong shear.
    return np.column_stack([g, v0, v0 * v0 * v0 / 1e4, pot * pot / 100.0, shdc * shdc])


_FIXED_W = np.array([0.38, 0.15, 0.15, 0.18, 0.14])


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
        self.rii = None
        self.n_raw = None
        self.w = _FIXED_W
        self.a = 0.0
        self.b = 1.0

    def rii_input(self, f):
        g = _rii_input(np.where(np.isfinite(f), f, self.med), self.n_raw)
        return np.clip((g - self.rii_mu) / self.rii_sd, -5.0, 5.0)

    def linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        return np.clip((f - self.mu) / self.sd, -5.0, 5.0)

    def components(self, f):
        filled = np.where(np.isfinite(f), f, self.med)
        return np.column_stack([
            np.mean([g.predict_proba(f)[:, 1] for g in self.gbm], axis=0),
            self.lr.predict_proba(self.linear_input(f))[:, 1],
            self.rii.predict_proba(self.rii_input(f))[:, 1],
            self.et.predict_proba(filled)[:, 1],
            self.rf.predict_proba(filled)[:, 1],
        ])


def _fit_components(f, y, n_raw, seeds):
    prior = float(np.mean(y))
    gbms = []
    for seed in seeds:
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
            random_state=seed,
        )
        gbm.fit(f, y)
        gbms.append(gbm)

    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(f), f, med)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    model = Model(gbms, None, med, mu, sd, prior)
    lr = LogisticRegression(C=0.05, max_iter=2000)
    lr.fit(model.linear_input(f), y)
    model.lr = lr
    # Randomized trees on median-imputed features add a decorrelated, averaging
    # component whose leaf-frequency probabilities are smooth and well calibrated.
    et = ExtraTreesClassifier(
        n_estimators=500,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=0,
    )
    et.fit(filled, y)
    model.et = et
    # Bootstrapped random forest with best-split trees: a further decorrelated
    # averaging component between the extra-trees forest and boosting.
    rf = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=10,
        max_features=0.3,
        max_samples=0.7,
        n_jobs=-1,
        random_state=1,
    )
    rf.fit(filled, y)
    model.rf = rf
    # Compact RII-style logistic model: few predictors, so low variance.
    model.n_raw = n_raw
    g = _rii_input(filled, n_raw)
    model.rii_mu = g.mean(axis=0)
    rii_sd = g.std(axis=0)
    model.rii_sd = np.where(rii_sd > 1e-12, rii_sd, 1.0)
    rii = LogisticRegression(C=0.5, max_iter=2000)
    rii.fit(model.rii_input(f), y)
    model.rii = rii
    return model


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _combine(comp, w, a, b):
    p = comp @ w
    return 1.0 / (1.0 + np.exp(-(a + b * _logit(p))))


def _fit_blend(comp, y):
    """Blend weights (softmax) and a logit recalibration fitted on out-of-fold Brier."""
    k = comp.shape[1]
    theta0 = np.concatenate([np.log(_FIXED_W), [0.0, 1.0]])

    def loss(theta):
        z = theta[:k] - theta[:k].max()
        w = np.exp(z) / np.exp(z).sum()
        p = _combine(comp, w, theta[k], theta[k + 1])
        # Mild ridge toward the hand-set weights and identity calibration.
        reg = 1e-4 * np.sum((theta - theta0) ** 2)
        return np.mean((p - y) ** 2) + reg

    res = minimize(loss, theta0, method="Nelder-Mead",
                   options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-9})
    theta = res.x if np.all(np.isfinite(res.x)) else theta0
    z = theta[:k] - theta[:k].max()
    w = np.exp(z) / np.exp(z).sum()
    a, b = float(theta[k]), float(theta[k + 1])
    base = np.mean((comp @ _FIXED_W - y) ** 2)
    if not (np.isfinite(a) and np.isfinite(b) and 0.5 <= b <= 2.0
            and np.mean((_combine(comp, w, a, b) - y) ** 2) <= base):
        return _FIXED_W, 0.0, 1.0
    # Shrink halfway toward the fixed blend to guard against out-of-fold noise.
    return 0.5 * w + 0.5 * _FIXED_W, 0.5 * a, 0.5 * b + 0.5


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    f[~np.isfinite(f)] = np.nan
    prior = float(np.mean(y))
    if y.min() == y.max():
        return Model(None, None, None, None, None, prior)
    n_raw = np.asarray(fit_x).shape[1]
    model = _fit_components(f, y, n_raw, range(5))

    # Out-of-fold component probabilities to learn blend weights and calibration.
    n_pos = int(y.sum())
    n_folds = min(5, n_pos, len(y) - n_pos)
    if n_folds >= 3 and n_pos >= 30:
        comp = np.full((len(y), 5), np.nan)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
        for k, (tr, te) in enumerate(skf.split(f, y)):
            sub = _fit_components(f[tr], y[tr], n_raw, [100 + k])
            comp[te] = sub.components(f[te])
        if np.all(np.isfinite(comp)):
            model.w, model.a, model.b = _fit_blend(comp, y.astype(float))
    return model


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    f = _features(x, feature_names)
    f[~np.isfinite(f)] = np.nan
    p = _combine(model.components(f), model.w, model.a, model.b)
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
