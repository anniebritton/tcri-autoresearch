"""Rapid-intensification probability: blend of regularized logistic regression and
gradient-boosted trees on SHIPS predictors plus physically motivated derived features
(intensification potential, recent intensity trend, shear, IR convection).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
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
    ircore_sd = _col(x, names, "IRM1_p03") / 10.0
    dry_upshear = _col(x, names, "PW19_h+000")
    basin_al = _col(x, names, "basin_is_al")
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
        ircore_sd,
        dry_upshear,
        basin_al,
        basin_al * pot,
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
# supply, so a centre farther from land favours RI. Then the SHIPS-RII inner-core IR
# asymmetry and upshear dry-air fraction (both oppose RI), and the basin with its
# interaction with potential, left free because RI climatology differs by basin.
_EXTRA_SIGNS = [1, 1, 1, 1, 0, -1, -1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, -1, -1, 0, 0]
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
    "PW19_h+000": -1,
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


_FIXED_WEIGHTS = np.array([0.5, 0.3, 0.2])


def _components(model, full, key):
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    p_lf = model["lin_full"].predict_proba(_clean(full))[:, 1]
    p_lk = model["lin_key"].predict_proba(_clean(key))[:, 1]
    return np.column_stack([p_gbm, p_lf, p_lk])


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _combine(comps, combo):
    """Fixed probability blend then Platt map, or a learned logit-space stack."""
    kind, params = combo
    if kind == "stack":
        a, w = params
        return _sigmoid(a + _logit(comps) @ np.asarray(w))
    a, b = params
    return _sigmoid(a + b * _logit(comps @ _FIXED_WEIGHTS))


def _fit_stack(z, y, l2=1e-3):
    """Logistic stack of component logits with non-negative weights.

    The two linear components are strongly correlated, so an unconstrained fit can
    give one a negative weight; bounds keep the stack a genuine weighted average.
    """
    def loss(theta):
        s = theta[0] + z @ theta[1:]
        p = _sigmoid(s)
        nll = np.mean(np.logaddexp(0.0, s) - y * s)
        g = np.concatenate([[np.mean(p - y)], z.T @ (p - y) / len(y)])
        g[1:] += 2 * l2 * theta[1:]
        return nll + l2 * np.sum(theta[1:] ** 2), g

    theta0 = np.concatenate([[0.0], _FIXED_WEIGHTS])
    bounds = [(None, None)] + [(0.0, None)] * z.shape[1]
    res = minimize(loss, theta0, jac=True, method="L-BFGS-B", bounds=bounds)
    w = res.x
    if not np.all(np.isfinite(w)) or w[1:].sum() <= 0:
        return None
    return w


_IDENTITY = ("platt", (0.0, 1.0))


def _choose_combination(full, key, y, feature_names, n_folds=4):
    """Choose how to combine the components from out-of-fold predictions.

    Contiguous folds keep a storm's near-duplicate 6-h rows out of its own holdout.
    The candidates are the fixed blend, the fixed blend with a shrunk Platt map
    (averaging pulls probabilities toward the middle, which Brier penalizes), and a
    shrunk logistic stack of the component logits whose weights must stay positive.
    The stack replaces the Platt blend only if it clearly lowers out-of-fold Brier.
    """
    n = len(y)
    if y.min() == y.max():
        return _IDENTITY
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    oof = np.full((n, 3), np.nan)
    for k in range(n_folds):
        test = np.zeros(n, dtype=bool)
        test[edges[k]:edges[k + 1]] = True
        if test.sum() < 20 or y[~test].min() == y[~test].max():
            return _IDENTITY
        part = _fit_components(full[~test], key[~test], y[~test], feature_names, 2)
        oof[test] = _components(part, full[test], key[test])

    def brier(combo):
        return np.mean((_combine(oof, combo) - y) ** 2)

    best = _IDENTITY
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof @ _FIXED_WEIGHTS)[:, None], y)
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    # Shrink toward the identity to damp noise, and keep the map increasing.
    a, b = 0.75 * a, 1.0 + 0.75 * (b - 1.0)
    if np.isfinite(a) and np.isfinite(b) and b > 0:
        platt = ("platt", (a, b))
        if brier(platt) < brier(best):
            best = platt

    w = _fit_stack(_logit(oof), y)
    if w is not None:
        # Shrink the learned weights halfway toward the fixed blend's weights, then
        # refit only the intercept and overall scale for the shrunk weights.
        w = 0.5 * w[1:] + 0.5 * _FIXED_WEIGHTS * w[1:].sum()
        z = _logit(oof) @ w
        lr0 = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
        scale = float(lr0.coef_[0, 0])
        if np.isfinite(scale) and scale > 0:
            stack = ("stack", (float(lr0.intercept_[0]), [float(v) for v in scale * w]))
            if brier(stack) < 0.995 * brier(best):
                best = stack
    return best


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full = _features(fit_x, feature_names)
    key = _key_features(fit_x, feature_names)
    try:
        combo = _choose_combination(full, key, y, feature_names)
    except ValueError:
        combo = _IDENTITY
    model = _fit_components(full, key, y, feature_names, 5)
    model["combination"] = combo
    return model


def predict(model, x, feature_names):
    full = _features(x, feature_names)
    key = _key_features(x, feature_names)
    p = _combine(_components(model, full, key), model.get("combination", _IDENTITY))
    return np.clip(p, 0.0, 1.0)
