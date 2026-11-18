"""Rapid-intensification probability: blend of bagged gradient boosting and logistic regression.

The boosting component is bagged over ten seeds; each picks its iteration count on a
held-out set of whole pseudo-storms, then refits on all rows.

Physically motivated derived features (recent intensity trend, intensification
potential VMPI minus current intensity, ocean and shear terms) are appended to the
raw SHIPS-style columns. A histogram gradient-boosting classifier (native NaN
handling, early stopping on log-loss) is averaged with an L2 logistic regression
on median-imputed, standardized, clipped features; both are probabilistic models
trained on log-loss, so the blend stays reasonably calibrated for the Brier score.
The final blend is recalibrated by a shrunk two-parameter logistic map fitted to
out-of-fold predictions from folds that hold out whole pseudo-storms; the same
out-of-fold component predictions set the blend weights (shrunk toward hand weights).
An extra-trees forest on median-imputed features is blended in as a third,
decorrelated component to reduce the variance of the averaged probabilities,
and a bootstrapped random forest adds a fourth, differently randomized component.
A compact SHIPS-RII-style logistic regression on a few physically chosen
predictors (with curvature terms) adds a low-variance fifth component.
A spline-additive logistic model (GAM-like) on the same compact predictors
learns smooth per-predictor threshold shapes, as SHIPS-RII does by hand.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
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


def _storm_groups(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    keys = [
        _col(x, names, "basin_is_al"),
        np.floor(_col(x, names, "init_lon") / 10.0),
        np.floor(_col(x, names, "day_of_year") / 5.0),
    ]
    return np.column_stack([np.where(np.isfinite(k), k, -999.0) for k in keys])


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
        self.cal = None
        self.w = None

    def rii_input(self, f):
        g = _rii_input(np.where(np.isfinite(f), f, self.med), self.n_raw)
        return np.clip((g - self.rii_mu) / self.rii_sd, -5.0, 5.0)

    def linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        return np.clip((f - self.mu) / self.sd, -5.0, 5.0)


def _fit_core(fit_x, y, f, feature_names):
    prior = float(np.mean(y))
    if y.min() == y.max():
        return Model(None, None, None, None, None, prior)

    # Rows 6 h apart from the same storm are near-duplicates, so a random-row
    # early-stopping split leaks and overstates validation skill. Hold out whole
    # pseudo-storms (basin, 10-degree longitude band, 5-day window) instead, pick
    # the best iteration there, then refit on all rows with that iteration count.
    groups = _storm_groups(fit_x, feature_names)
    uniq, inv = np.unique(groups, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    gbms = []
    for seed in range(10):
        params = dict(
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            random_state=seed,
        )
        rng = np.random.default_rng(100 + seed)
        hold = (rng.random(len(uniq)) < 0.15)[inv]
        n_iter = None
        if 0 < y[hold].sum() < hold.sum() and 0 < y[~hold].sum() < (~hold).sum():
            probe = HistGradientBoostingClassifier(
                max_iter=600, early_stopping=True, n_iter_no_change=40,
                scoring="loss", **params,
            )
            probe.fit(f[~hold], y[~hold], X_val=f[hold], y_val=y[hold])
            best = int(np.argmax(probe.validation_score_))
            n_iter = max(20, int(round(best / 0.85)))
        if n_iter is None:
            gbm = HistGradientBoostingClassifier(
                max_iter=600, early_stopping=True, validation_fraction=0.15,
                n_iter_no_change=40, scoring="loss", **params,
            )
        else:
            gbm = HistGradientBoostingClassifier(
                max_iter=n_iter, early_stopping=False, **params,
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
    et.fit(np.where(np.isfinite(f), f, med), y)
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
    rf.fit(np.where(np.isfinite(f), f, med), y)
    model.rf = rf
    # Compact RII-style logistic model: few predictors, so low variance.
    model.n_raw = np.asarray(fit_x).shape[1]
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


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    f[~np.isfinite(f)] = np.nan
    model = _fit_core(fit_x, y, f, feature_names)
    if model.gbm is None:
        return model
    # Averaging six models pulls probabilities toward the middle. Recalibrate the
    # blend with a two-parameter logistic map on its logit, fitted to out-of-fold
    # predictions whose folds hold out whole pseudo-storms (random-row folds leak
    # near-duplicate rows and would make the blend look sharper than it is).
    groups = _storm_groups(fit_x, feature_names)
    _, inv = np.unique(groups, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    fold = np.random.default_rng(7).permutation(inv.max() + 1)[inv] % 4
    oof = np.full((len(y), len(_HAND_W)), np.nan)
    for k in range(4):
        tr = fold != k
        if y[tr].min() == y[tr].max() or not np.any(~tr):
            continue
        xt = np.asarray(fit_x)[tr]
        sub = _fit_core(xt, y[tr], f[tr], feature_names)
        if sub.gbm is not None:
            oof[~tr] = _components(sub, f[~tr])
    ok = np.all(np.isfinite(oof), axis=1)
    if ok.sum() > 200 and 0 < y[ok].sum() < ok.sum():
        # Stack the six components with weights chosen on the storm-held-out
        # predictions, shrunk halfway toward the hand-set weights.
        w = 0.5 * _stack_weights(oof[ok], y[ok]) + 0.5 * _HAND_W
        model.w = w / w.sum()
        blend = oof[ok] @ model.w
        cal = LogisticRegression(C=1.0, max_iter=1000)
        cal.fit(_logit(blend)[:, None], y[ok])
        a = float(cal.coef_[0, 0])
        b = float(cal.intercept_[0])
        if np.isfinite(a) and np.isfinite(b) and a > 0:
            # Shrink halfway toward the identity map to limit variance.
            model.cal = (0.5 * (a + 1.0), 0.5 * b)
    return model


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    f = _features(x, feature_names)
    f[~np.isfinite(f)] = np.nan
    p = _blend(model, f)
    cal = model.cal
    if cal is not None:
        p = expit(cal[0] * _logit(p) + cal[1])
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)


# Hand-set blend weights for gbm, lr, rii, gam, et, rf (the prior used before
# out-of-fold stacking and the target the stacked weights are shrunk toward).
_HAND_W = np.array([0.35, 0.12, 0.10, 0.12, 0.17, 0.14])


def _components(model, f):
    filled = np.where(np.isfinite(f), f, model.med)
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbm], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    p_et = model.et.predict_proba(filled)[:, 1]
    p_rf = model.rf.predict_proba(filled)[:, 1]
    p_rii = model.rii.predict_proba(model.rii_input(f))[:, 1]
    p_gam = p_rii
    if model.gam is not None:
        z = model.rii_input(f)[:, :model.rii_mu.shape[0] - 3]
        p_gam = model.gam.predict_proba(model.spl.transform(z))[:, 1]
    return np.column_stack([p_gbm, p_lr, p_rii, p_gam, p_et, p_rf])


def _blend(model, f, w=None):
    if w is None:
        w = model.w if model.w is not None else _HAND_W
    return _components(model, f) @ w


def _stack_weights(comp, y):
    """Non-negative blend weights summing to one that minimize out-of-fold Brier."""

    def loss(theta):
        w = softmax(theta)
        r = comp @ w - y
        return float(np.mean(r * r))

    res = minimize(loss, np.log(_HAND_W), method="Nelder-Mead",
                   options=dict(maxiter=4000, xatol=1e-5, fatol=1e-9))
    w = softmax(res.x)
    if not np.all(np.isfinite(w)) or loss(res.x) > loss(np.log(_HAND_W)):
        return _HAND_W.copy()
    return w
