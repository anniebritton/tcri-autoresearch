"""Rapid-intensification probability: blend of bagged gradient boosting and logistic regression.

The boosting component is bagged over ten seeds and hyperparameter settings; each picks its iteration count on a
held-out set of whole pseudo-storms, then refits on all rows.

Physically motivated derived features (recent intensity trend, intensification
potential VMPI minus current intensity, ocean and shear terms) are appended to the
raw SHIPS-style columns. A histogram gradient-boosting classifier (native NaN
handling, early stopping on log-loss) is averaged with an L2 logistic regression
on median-imputed, standardized, clipped features; both are probabilistic models
trained on log-loss, so the blend stays reasonably calibrated for the Brier score.
The final blend is recalibrated by a shrunk two-parameter logistic map fitted to
out-of-fold predictions from folds that hold out whole pseudo-storms.
An extra-trees forest on median-imputed features is blended in as a third,
decorrelated component to reduce the variance of the averaged probabilities,
and a bootstrapped random forest adds a fourth, differently randomized component.
A compact SHIPS-RII-style logistic regression on a few physically chosen
predictors (with curvature terms) adds a low-variance fifth component.
A spline-additive logistic model (GAM-like) on the same compact predictors
learns smooth per-predictor threshold shapes, as SHIPS-RII does by hand.
The boosting trees are monotonically constrained in the physically signed
predictors (potential, trends and moisture up; shear down).
At prediction time the full-data model is averaged with the storm-held-out fold
models fitted for calibration (cross-fit bagging), with the forests shared.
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
    # Cloud-top cooling between the 3 h and 1.5 h images: deepening inner-core
    # convection is a well-documented RI precursor that trees cannot form from
    # the two images separately without many splits.
    ir3in = _col(x, names, "IRM3_p16") / 10.0
    ir3sd = _col(x, names, "IRM3_p03") / 10.0
    ir3_40 = _col(x, names, "IRM3_p09")
    ohca = ohc - _col(x, names, "XOHC_h+000")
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
            irin - ir3in,
            irsd - ir3sd,
            ir40 - ir3_40,
            ohca,
        ])
    return np.column_stack([x, extra])


def _basin(x, feature_names):
    b = _col(np.asarray(x, dtype=np.float64), list(feature_names), "basin_is_al")
    return np.where(np.isfinite(b), np.clip(b, 0.0, 1.0), 0.5)


def _storm_groups(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    keys = [
        _col(x, names, "basin_is_al"),
        # Storms travel ~5 degrees and last several days, so 10-degree, 5-day
        # bins split many storms across groups and leak near-duplicate rows
        # between train and held-out sets; coarser bins keep storms together.
        np.floor(_col(x, names, "init_lon") / 20.0),
        np.floor(_col(x, names, "day_of_year") / 10.0),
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


# Physically signed effects for the boosting trees, as indices into the derived
# block: intensity trends, intensification potential and moisture can only raise
# RI odds; deep-layer shear can only lower them. Constraining these removes
# noisy non-monotone wiggles that small positive counts let leaves fit.
_MONO_EXTRA = {0: 1, 1: 1, 2: 1, 3: 1, 4: -1, 5: -1, 6: 1, 7: 1, 16: 1}
_MONO_RAW = {"SHDC_h+000": -1, "SHRD_h+000": -1}


def _monotonic(n_feat, n_raw, feature_names):
    cst = np.zeros(n_feat, dtype=int)
    names = list(feature_names)
    for name, sign in _MONO_RAW.items():
        if name in names:
            cst[names.index(name)] = sign
    for i, sign in _MONO_EXTRA.items():
        cst[n_raw + i] = sign
    return cst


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
        self.stack = None
        self.folds = []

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
    # pseudo-storms (basin, 20-degree longitude band, 10-day window) instead, pick
    # the best iteration there, then refit on all rows with that iteration count.
    groups = _storm_groups(fit_x, feature_names)
    uniq, inv = np.unique(groups, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    gbms = []
    mono = _monotonic(f.shape[1], np.asarray(fit_x).shape[1], feature_names)
    # Hyperparameter bagging: the bagged boosters also differ in tree size,
    # leaf size, penalty and column sampling (centred on the tuned setting), so
    # their average is less tied to any one setting and less correlated.
    leaves = [12, 8, 16, 12, 10, 14, 12, 8, 16, 12]
    min_leaf = [80, 60, 100, 120, 80, 60, 100, 80, 120, 80]
    l2 = [3.0, 2.0, 5.0, 3.0, 4.0, 2.0, 3.0, 5.0, 3.0, 4.0]
    max_feat = [0.5, 0.4, 0.6, 0.5, 0.4, 0.6, 0.5, 0.6, 0.4, 0.5]
    for seed in range(10):
        params = dict(
            monotonic_cst=mono,
            learning_rate=0.03,
            # With ~6% positives, 40-row leaves hold only two or three events,
            # so leaf probabilities are noisy; larger, more penalized leaves give
            # smoother, better-calibrated probabilities for the Brier score.
            max_leaf_nodes=leaves[seed],
            min_samples_leaf=min_leaf[seed],
            l2_regularization=l2[seed],
            max_features=max_feat[seed],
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
    oof = np.full(len(y), np.nan)
    comp = np.full((len(y), 6), np.nan)
    for k in range(4):
        tr = fold != k
        if y[tr].min() == y[tr].max() or not np.any(~tr):
            continue
        xt = np.asarray(fit_x)[tr]
        sub = _fit_core(xt, y[tr], f[tr], feature_names)
        oof[~tr] = _blend(sub, f[~tr])
        c = _components(sub, f[~tr])
        if c is not None:
            comp[~tr] = c
        if sub.gbm is not None and sub.gam is not None:
            # Forests already average 500 trees; share the full-data ones so
            # only boosting and the linear models are cross-fit bagged and the
            # pickle stays small.
            sub.et = model.et
            sub.rf = model.rf
            model.folds.append(sub)
    ok = np.isfinite(oof)
    basin = _basin(fit_x, feature_names)
    if ok.sum() > 200 and 0 < y[ok].sum() < ok.sum():
        # Atlantic and eastern-Pacific RI rates and blend sharpness differ, so
        # the recalibration gets a basin offset and basin slope change (lightly
        # penalized), falling back to zero when one basin is absent.
        zc = _logit(oof[ok])
        bc = basin[ok]
        cal = LogisticRegression(C=1.0, max_iter=1000)
        cal.fit(np.column_stack([zc, bc, zc * bc]), y[ok])
        a = float(cal.coef_[0, 0])
        b = float(cal.intercept_[0])
        da = float(cal.coef_[0, 2])
        db = float(cal.coef_[0, 1])
        if np.all(bc == bc[0]):
            da, db = 0.0, 0.0
        if (np.isfinite(a) and np.isfinite(b) and np.isfinite(da)
                and np.isfinite(db) and a > 0 and a + da > 0):
            # Two parameters fitted on thousands of storm-held-out rows have
            # little variance, so halving them gave back most of the correction
            # for the blend's averaging-induced underconfidence. Keep a light
            # shrink only because the fold models, fitted on 75% of the rows,
            # are slightly less sharp than the full-data model.
            model.cal = (0.8 * a + 0.2, 0.8 * b, 0.8 * da, 0.8 * db)
    okc = np.all(np.isfinite(comp), axis=1)
    if model.cal is not None and okc.sum() > 200 and 0 < y[okc].sum() < okc.sum():
        model.stack = _fit_stack(comp[okc], y[okc], basin[okc])
    return model


def _fit_stack(comp, y, basin):
    """Learn non-negative logit-space weights for the components.

    The hand-set blend weights were never tuned on held-out storms. Fitting the
    six weights plus an intercept on storm-held-out out-of-fold predictions
    (non-negative, lightly ridge-penalized) lets data decide how much each
    component earns while keeping the combination low-variance. A basin
    offset (unconstrained in sign, ridge-penalized) is learned alongside.
    """
    z = np.column_stack([_logit(comp), basin])
    n, k = z.shape
    lam = 1.0 / n

    def loss(theta):
        w, b = theta[:k], theta[k]
        q = expit(z @ w + b)
        q = np.clip(q, 1e-9, 1.0 - 1e-9)
        r = q - y
        val = -np.mean(y * np.log(q) + (1 - y) * np.log(1.0 - q)) + lam * w @ w
        grad = np.concatenate([z.T @ r / n + 2.0 * lam * w, [r.mean()]])
        return val, grad

    theta0 = np.concatenate([np.full(k - 1, 1.0 / (k - 1)), [0.0, 0.0]])
    res = minimize(loss, theta0, jac=True, method="L-BFGS-B",
                   bounds=[(0.0, None)] * (k - 1) + [(None, None)] * 2)
    w, b = res.x[:k], float(res.x[k])
    if not np.all(np.isfinite(w)) or not np.isfinite(b) or w[:-1].sum() <= 0:
        return None
    return (w, b)


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    f = _features(x, feature_names)
    f[~np.isfinite(f)] = np.nan
    # Cross-fit bagging: the storm-held-out fold models are already fitted, so
    # averaging them with the full-data model reduces variance at no fit cost.
    folds = model.folds
    p = _blend(model, f)
    if folds:
        p = 0.5 * p + 0.5 * np.mean([_blend(m, f) for m in folds], axis=0)
    basin = _basin(x, feature_names)
    cal = model.cal
    if cal is not None:
        p = expit((cal[0] + cal[2] * basin) * _logit(p) + cal[1] + cal[3] * basin)
    stack = model.stack
    if stack is not None:
        c = _components(model, f)
        if c is not None and folds:
            cs = [_components(m, f) for m in folds]
            c = 0.5 * c + 0.5 * np.mean(cs, axis=0)
        if c is not None:
            # Half learned stack, half calibrated fixed blend: hedges against
            # the stack overfitting the out-of-fold folds.
            zs = np.column_stack([_logit(c), basin])
            p = 0.5 * p + 0.5 * expit(zs @ stack[0] + stack[1])
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)


def _components(model, f):
    if model.et is None or model.rf is None or model.rii is None or model.gam is None:
        return None
    filled = np.where(np.isfinite(f), f, model.med)
    z = model.rii_input(f)[:, :model.rii_mu.shape[0] - 3]
    return np.column_stack([
        np.mean([g.predict_proba(f)[:, 1] for g in model.gbm], axis=0),
        model.lr.predict_proba(model.linear_input(f))[:, 1],
        model.rii.predict_proba(model.rii_input(f))[:, 1],
        model.gam.predict_proba(model.spl.transform(z))[:, 1],
        model.et.predict_proba(filled)[:, 1],
        model.rf.predict_proba(filled)[:, 1],
    ])


def _blend(model, f):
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
                    p = (0.35 * p_gbm + 0.12 * p_lr + 0.10 * p_rii
                         + 0.12 * p_gam + 0.17 * p_et + 0.14 * p_rf)
                else:
                    p = (0.38 * p_gbm + 0.15 * p_lr + 0.15 * p_rii
                         + 0.18 * p_et + 0.14 * p_rf)
            else:
                p = 0.4 * p_gbm + 0.25 * p_lr + 0.2 * p_et + 0.15 * p_rf
        else:
            p = 0.45 * p_gbm + 0.3 * p_lr + 0.25 * p_et
    else:
        p = 0.6 * p_gbm + 0.4 * p_lr
    return p
