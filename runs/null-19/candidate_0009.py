"""Rapid-intensification probability: blend of regularized logistic regression and
gradient-boosted trees on SHIPS predictors plus physically motivated derived features
(intensification potential, recent intensity trend, shear, IR convection).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shear = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    irsd = _col(x, names, "IRM1_p05") / 10.0
    ircold = _col(x, names, "IRM1_p09")
    d200 = _col(x, names, "D200_h+000")
    pot = vmpi - v0
    extra = np.column_stack([
        pot,
        np.clip(pot, 0, None) / np.maximum(vmpi, 1.0),
        v0 - v12,
        v0 - v6,
        v6 - v12,
        shear,
        np.log1p(np.clip(shear, 0, None)),
        pot / (1.0 + shear),
        rhlo,
        rhmd,
        ohc,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        irsd,
        ircold,
        d200,
        v0,
        (v0 < 35).astype(float),
        ((v0 >= 35) & (v0 < 90)).astype(float),
    ])
    return np.column_stack([x, extra])


def _key_features(x, feature_names):
    """Compact, physically chosen subset for the linear model."""
    f = _features(x, feature_names)
    n = len(list(feature_names))
    return f[:, n:]


# Signs for the derived columns, in the order of `extra` in _features: more
# potential, recent intensification, moisture, ocean heat, cold cloud and upper
# divergence favour RI; stronger shear opposes it; 0 leaves a column unconstrained.
# Raw duplicates of constrained quantities are constrained too, so trees cannot route
# around a sign through an unconstrained copy; a cold, symmetric inner core favours RI.
_EXTRA_SIGNS = [1, 1, 1, 1, 0, -1, -1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0]
_RAW_SIGNS = {
    "SHDC_h+000": -1,
    "SHRD_h+000": -1,
    "SHRG_h+000": -1,
    "RHLO_h+000": 1,
    "RHMD_h+000": 1,
    "NOHC_h+000": 1,
    "D200_h+000": 1,
    "IRM1_p09": 1,
    "SHGC_h+000": -1,
    "SHRS_h+000": -1,
    "VMPI_h+000": 1,
    "RHHI_h+000": 1,
    "PW21_h+000": 1,
    "IRM1_p02": -1,
    "IRM1_p03": -1,
    "IRM1_p08": 1,
    "IRM1_p10": 1,
    "IRM1_p11": 1,
}


def _monotonic_cst(feature_names, n_cols):
    """Monotone constraints keep the trees physically consistent and reduce variance."""
    names = list(feature_names)
    cst = np.zeros(n_cols, dtype=int)
    cst[len(names):len(names) + len(_EXTRA_SIGNS)] = _EXTRA_SIGNS
    for name, sign in _RAW_SIGNS.items():
        if name in names:
            cst[names.index(name)] = sign
    return cst


def _make_gbm(seed, monotonic_cst):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        monotonic_cst=monotonic_cst,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        scoring="loss",
        random_state=seed,
    )


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full = _features(fit_x, feature_names)
    key = _key_features(fit_x, feature_names)

    gbms = [_make_gbm(seed, _monotonic_cst(feature_names, full.shape[1])).fit(full, y)
            for seed in range(5)]

    lin_full = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.02, max_iter=3000),
    )
    lin_full.fit(np.nan_to_num(full, nan=np.nan, posinf=np.nan, neginf=np.nan), y)

    lin_key = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=3000),
    )
    lin_key.fit(np.nan_to_num(key, nan=np.nan, posinf=np.nan, neginf=np.nan), y)

    gam = _fit_gam(key, y)

    return {"gbms": gbms, "lin_full": lin_full, "lin_key": lin_key, "gam": gam}


def _gam_design(gam, key):
    """Robustly scale the continuous key features to [0, 1] and expand them in splines."""
    k = np.array(_clean(key), dtype=np.float64)
    k = np.where(np.isnan(k), gam["med"], k)
    z = np.clip((k - gam["lo"]) / gam["span"], 0.0, 1.0)
    cont = gam["spline"].transform(z[:, gam["cont"]])
    return np.column_stack([cont, z[:, ~gam["cont"]]])


def _fit_gam(key, y):
    """Additive spline logistic model on the key features.

    RI odds are strongly nonlinear in several key predictors (they peak at moderate
    initial intensity, saturate in ocean heat and potential, and fall off sharply
    above modest shear), which a linear logit cannot follow; cubic B-splines on
    clipped, rescaled predictors with a strong ridge penalty let the smooth component
    of the blend capture those shapes without the variance of trees.
    """
    k = _clean(key)
    med = np.nanmedian(k, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    k = np.where(np.isnan(k), med, k)
    lo = np.percentile(k, 1, axis=0)
    hi = np.percentile(k, 99, axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    cont = np.array([len(np.unique(k[:, j])) > 2 for j in range(k.shape[1])])
    n_cont = int(cont.sum())
    knots = np.tile(np.linspace(0.0, 1.0, 5)[:, None], (1, max(n_cont, 1)))
    spline = SplineTransformer(degree=3, knots=knots, extrapolation="constant")
    spline.fit(np.zeros((2, max(n_cont, 1))) + np.array([[0.0], [1.0]]))
    gam = {"med": med, "lo": lo, "span": span, "cont": cont, "spline": spline}
    if n_cont == 0:
        gam["cont"] = np.zeros_like(cont)
        gam["spline"] = None
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))
    gam["clf"] = clf.fit(_gam_design_safe(gam, key), y)
    return gam


def _gam_design_safe(gam, key):
    if gam["spline"] is None:
        k = np.array(_clean(key), dtype=np.float64)
        k = np.where(np.isnan(k), gam["med"], k)
        return np.clip((k - gam["lo"]) / gam["span"], 0.0, 1.0)
    return _gam_design(gam, key)


def _clean(a):
    return np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)


def predict(model, x, feature_names):
    full = _features(x, feature_names)
    key = _key_features(x, feature_names)
    clean = lambda a: np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    p_lf = model["lin_full"].predict_proba(clean(full))[:, 1]
    p_lk = model["lin_key"].predict_proba(clean(key))[:, 1]
    p_gam = model["gam"]["clf"].predict_proba(_gam_design_safe(model["gam"], key))[:, 1]
    p = 0.5 * p_gbm + 0.25 * p_lf + 0.1 * p_lk + 0.15 * p_gam
    return np.clip(p, 0.0, 1.0)
