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
from sklearn.preprocessing import StandardScaler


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
    land = np.clip(_col(x, names, "distance_to_land_km"), 0, None)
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
        np.log1p(land),
        np.minimum(land, 300.0),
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
# The last two are distance to land: land interaction cuts off the moisture and heat
# supply, so a centre farther from land favours RI.
_EXTRA_SIGNS = [1, 1, 1, 1, 0, -1, -1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1]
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
    "distance_to_land_km": 1,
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


def _clean(a):
    return np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)


def _fit_components(full, key, y, feature_names, n_seeds):
    cst = _monotonic_cst(feature_names, full.shape[1])
    gbms = [_make_gbm(seed, cst).fit(full, y) for seed in range(n_seeds)]

    lin_full = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.02, max_iter=3000),
    )
    lin_full.fit(_clean(full), y)

    lin_key = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=3000),
    )
    lin_key.fit(_clean(key), y)
    return {"gbms": gbms, "lin_full": lin_full, "lin_key": lin_key}


def _components(model, full, key):
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    p_lf = model["lin_full"].predict_proba(_clean(full))[:, 1]
    p_lk = model["lin_key"].predict_proba(_clean(key))[:, 1]
    return np.column_stack([p_gbm, p_lf, p_lk])


_FIXED_WEIGHTS = np.array([0.5, 0.3, 0.2])


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _combine(comps, combiner):
    """Either the fixed probability blend with a Platt map, or a logit-space stack."""
    kind, params = combiner
    if kind == "stack":
        return _sigmoid(params[0] + _logit(comps) @ np.asarray(params[1:]))
    a, b = params
    return _sigmoid(a + b * _logit(comps @ _FIXED_WEIGHTS))


def _choose_combiner(full, key, y, feature_names, n_folds=4):
    """Choose how to combine the components from out-of-fold predictions.

    Contiguous folds keep a storm's near-duplicate 6-h rows out of its own holdout.
    Two candidates are compared by out-of-fold Brier: the fixed 0.5/0.3/0.2 blend
    Platt-recalibrated (shrunk toward identity), and a logistic stack on the
    component logits, which learns the weights and the sharpening in one step and
    avoids the pull toward the middle that averaging probabilities causes.
    """
    identity = ("platt", (0.0, 1.0))
    n = len(y)
    if y.min() == y.max():
        return identity
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    oof = np.full((n, 3), np.nan)
    for k in range(n_folds):
        test = np.zeros(n, dtype=bool)
        test[edges[k]:edges[k + 1]] = True
        if test.sum() < 20 or y[~test].min() == y[~test].max():
            return identity
        part = _fit_components(full[~test], key[~test], y[~test], feature_names, 2)
        oof[test] = _components(part, full[test], key[test])

    def brier(c):
        return np.mean((_combine(oof, c) - y) ** 2)

    best, best_s = identity, brier(identity)
    blend = oof @ _FIXED_WEIGHTS
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(blend)[:, None], y)
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    # Shrink toward the identity to damp noise, and keep the map increasing.
    a, b = 0.75 * a, 1.0 + 0.75 * (b - 1.0)
    if np.isfinite(a) and np.isfinite(b) and b > 0:
        cand = ("platt", (a, b))
        if brier(cand) < best_s:
            best, best_s = cand, brier(cand)

    st = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof), y)
    w = st.coef_[0]
    if np.all(np.isfinite(w)) and np.all(w >= 0) and np.isfinite(st.intercept_[0]):
        cand = ("stack", tuple([float(st.intercept_[0])] + [float(v) for v in w]))
        if brier(cand) < best_s:
            best, best_s = cand, brier(cand)
    return best


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full = _features(fit_x, feature_names)
    key = _key_features(fit_x, feature_names)
    try:
        combiner = _choose_combiner(full, key, y, feature_names)
    except ValueError:
        combiner = ("platt", (0.0, 1.0))
    model = _fit_components(full, key, y, feature_names, 5)
    model["combiner"] = combiner
    return model


def predict(model, x, feature_names):
    full = _features(x, feature_names)
    key = _key_features(x, feature_names)
    p = _combine(_components(model, full, key), model.get("combiner", ("platt", (0.0, 1.0))))
    return np.clip(p, 0.0, 1.0)
