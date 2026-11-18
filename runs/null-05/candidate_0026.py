"""Rapid-intensification probability: blend of bagged gradient boosting and logistic regression.

The boosting component is bagged over ten seeds (each with its own early-stopping split).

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
A spline-additive logistic model (GAM-like) on the same compact predictors
learns smooth per-predictor threshold shapes, as SHIPS-RII does by hand.
The six components are combined by a non-negative logistic stacker on their
logits, fitted to out-of-fold predictions, instead of fixed probability weights.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer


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


# Hand-set blend weights (gbm, lr, rii, gam, et, rf), used as the prior for the
# learned stacker and as the fallback when it cannot be fitted.
_W0 = np.array([0.35, 0.12, 0.10, 0.12, 0.17, 0.14])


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
        self.gam = None
        self.spl = None
        self.stack = None

    def rii_input(self, f):
        g = _rii_input(np.where(np.isfinite(f), f, self.med), self.n_raw)
        return np.clip((g - self.rii_mu) / self.rii_sd, -5.0, 5.0)

    def linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        return np.clip((f - self.mu) / self.sd, -5.0, 5.0)


def _fit_parts(f, y, n_raw, seeds, n_trees):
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
        n_estimators=n_trees,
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
        n_estimators=n_trees,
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
    # Additive spline logistic model: smooth nonlinear shape per predictor,
    # strongly penalized so it stays a low-variance component.
    z = model.rii_input(f)[:, :g.shape[1] - 3]
    try:
        spl = SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                extrapolation="constant")
        gam = LogisticRegression(C=0.05, max_iter=3000)
        gam.fit(spl.fit_transform(z), y)
        model.spl = spl
        model.gam = gam
    except ValueError:
        model.gam = None
    return model


def _parts_proba(model, f):
    filled = np.where(np.isfinite(f), f, model.med)
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbm], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    p_rii = model.rii.predict_proba(model.rii_input(f))[:, 1]
    if model.gam is not None:
        z = model.rii_input(f)[:, :model.rii_mu.shape[0] - 3]
        p_gam = model.gam.predict_proba(model.spl.transform(z))[:, 1]
    else:
        p_gam = p_rii
    p_et = model.et.predict_proba(filled)[:, 1]
    p_rf = model.rf.predict_proba(filled)[:, 1]
    return np.column_stack([p_gbm, p_lr, p_rii, p_gam, p_et, p_rf])


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _fit_stack(parts, y):
    """Non-negative logistic stacker on component logits, shrunk toward _W0."""
    z = _logit(parts)
    lam = 0.02

    def obj(theta):
        b, w = theta[0], theta[1:]
        s = b + z @ w
        q = expit(s)
        loss = np.mean(np.logaddexp(0.0, s) - y * s)
        r = w - _W0
        grad_s = (q - y) / len(y)
        gw = z.T @ grad_s + 2.0 * lam * r
        return loss + lam * r @ r, np.concatenate([[grad_s.sum()], gw])

    theta0 = np.concatenate([[0.0], _W0])
    bounds = [(None, None)] + [(0.0, None)] * len(_W0)
    res = minimize(obj, theta0, jac=True, method="L-BFGS-B", bounds=bounds)
    if not np.all(np.isfinite(res.x)):
        return None
    return res.x


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    f[~np.isfinite(f)] = np.nan
    n_raw = np.asarray(fit_x).shape[1]
    prior = float(np.mean(y))
    if y.min() == y.max():
        return Model(None, None, None, None, None, prior)

    model = _fit_parts(f, y, n_raw, range(10), 500)
    # Out-of-fold component predictions (lighter bags) to learn the blend in
    # logit space, which also recalibrates the averaged probabilities.
    try:
        oof = np.zeros((len(y), len(_W0)))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
        for k, (tr, te) in enumerate(folds.split(f, y)):
            part = _fit_parts(f[tr], y[tr], n_raw, [100 + 3 * k, 101 + 3 * k, 102 + 3 * k], 200)
            oof[te] = _parts_proba(part, f[te])
        model.stack = _fit_stack(oof, y.astype(np.float64))
    except ValueError:
        model.stack = None
    return model


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    f = _features(x, feature_names)
    f[~np.isfinite(f)] = np.nan
    parts = _parts_proba(model, f)
    if model.stack is not None:
        p = expit(model.stack[0] + _logit(parts) @ model.stack[1:])
    else:
        p = parts @ _W0
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
