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
Blend weights are fitted to minimize 5-fold out-of-fold Brier score and
shrunk half-way toward the hand-set weights.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from scipy.optimize import minimize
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
        self.w = _BASE_W.copy()

    def rii_input(self, f):
        g = _rii_input(np.where(np.isfinite(f), f, self.med), self.n_raw)
        return np.clip((g - self.rii_mu) / self.rii_sd, -5.0, 5.0)

    def linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        return np.clip((f - self.mu) / self.sd, -5.0, 5.0)


def _fit_components(f, y, n_raw, n_seeds=10, n_trees=500):
    prior = float(np.mean(y))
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
    et.fit(np.where(np.isfinite(f), f, med), y)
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
    rf.fit(np.where(np.isfinite(f), f, med), y)
    model.rf = rf
    # Compact RII-style logistic model: few predictors, so low variance.
    model.n_raw = n_raw
    g = _rii_input(np.where(np.isfinite(f), f, med), model.n_raw)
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


# Hand-set blend weights: gbm, lr, rii, gam, et, rf.
_BASE_W = np.array([0.35, 0.12, 0.10, 0.12, 0.17, 0.14])


def _stack_weights(p, y):
    """Simplex blend weights minimizing out-of-fold Brier, shrunk to _BASE_W."""
    def loss(w):
        r = p @ w - y
        return float(np.mean(r * r))

    def grad(w):
        return 2.0 * p.T @ (p @ w - y) / len(y)

    res = minimize(
        loss, _BASE_W.copy(), jac=grad, method="SLSQP",
        bounds=[(0.0, 1.0)] * p.shape[1],
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        return _BASE_W.copy()
    w = np.clip(res.x, 0.0, None)
    w = 0.5 * w / w.sum() + 0.5 * _BASE_W
    return w / w.sum()


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    f[~np.isfinite(f)] = np.nan
    prior = float(np.mean(y))
    if y.min() == y.max():
        return Model(None, None, None, None, None, prior)
    n_raw = np.asarray(fit_x).shape[1]
    model = _fit_components(f, y, n_raw)
    model.w = _BASE_W.copy()
    if model.gam is None or np.sum(y) < 50:
        return model
    # Out-of-fold component probabilities from cheaper per-fold copies, used
    # only to learn how much each component should count in the blend.
    oof = np.zeros((len(y), len(_BASE_W)))
    try:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(f, y):
            sub = _fit_components(f[tr], y[tr], n_raw, n_seeds=3, n_trees=200)
            if sub.gam is None:
                return model
            oof[te] = _component_probs(sub, f[te])
        model.w = _stack_weights(oof, y.astype(np.float64))
    except ValueError:
        model.w = _BASE_W.copy()
    return model


def _component_probs(model, f):
    med_f = np.where(np.isfinite(f), f, model.med)
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbm], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    p_rii = model.rii.predict_proba(model.rii_input(f))[:, 1]
    z = model.rii_input(f)[:, :model.rii_mu.shape[0] - 3]
    p_gam = model.gam.predict_proba(model.spl.transform(z))[:, 1]
    p_et = model.et.predict_proba(med_f)[:, 1]
    p_rf = model.rf.predict_proba(med_f)[:, 1]
    return np.column_stack([p_gbm, p_lr, p_rii, p_gam, p_et, p_rf])


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    f = _features(x, feature_names)
    f[~np.isfinite(f)] = np.nan
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbm], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    if model.et is not None:
        p_et = model.et.predict_proba(np.where(np.isfinite(f), f, model.med))[:, 1]
        if model.rf is not None:
            p_rf = model.rf.predict_proba(np.where(np.isfinite(f), f, model.med))[:, 1]
            if model.rii is not None:
                p_rii = model.rii.predict_proba(model.rii_input(f))[:, 1]
                if model.gam is not None:
                    z = model.rii_input(f)[:, :model.rii_mu.shape[0] - 3]
                    p_gam = model.gam.predict_proba(model.spl.transform(z))[:, 1]
                    w = model.w
                    p = (w[0] * p_gbm + w[1] * p_lr + w[2] * p_rii
                         + w[3] * p_gam + w[4] * p_et + w[5] * p_rf)
                else:
                    p = (0.38 * p_gbm + 0.15 * p_lr + 0.15 * p_rii
                         + 0.18 * p_et + 0.14 * p_rf)
            else:
                p = 0.4 * p_gbm + 0.25 * p_lr + 0.2 * p_et + 0.15 * p_rf
        else:
            p = 0.45 * p_gbm + 0.3 * p_lr + 0.25 * p_et
    else:
        p = 0.6 * p_gbm + 0.4 * p_lr
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
