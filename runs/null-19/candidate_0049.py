"""Rapid-intensification probability: blend of regularized logistic regression and
gradient-boosted trees on SHIPS predictors plus physically motivated derived features
(intensification potential, recent intensity trend, shear, IR convection).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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


def _make_gbm(seed, monotonic_cst, n_iter=None):
    """Boosted trees; with n_iter given, a fixed round count replaces early stopping."""
    if n_iter is not None:
        return HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=int(n_iter),
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            monotonic_cst=monotonic_cst,
            early_stopping=False,
            random_state=seed,
        )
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


_MAX_ROUNDS = 600


def _clean(a):
    return np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)


def _fit_components(full, key, y, feature_names, n_seeds, n_iter=None):
    cst = _monotonic_cst(feature_names, full.shape[1])
    gbms = [_make_gbm(seed, cst, n_iter).fit(full, y) for seed in range(n_seeds)]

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

    # Bagged, deep-ish trees average many local frequency estimates; their errors are
    # largely uncorrelated with the boosted and linear models, which helps the blend.
    rf = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=15,
            max_features=0.3,
            max_samples=0.7,
            n_jobs=-1,
            random_state=0,
        ),
    )
    rf.fit(_clean(full), y)
    return {"gbms": gbms, "lin_full": lin_full, "lin_key": lin_key, "rf": rf}


def _blend(model, full, key, p_gbm=None):
    if p_gbm is None:
        p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    p_lf = model["lin_full"].predict_proba(_clean(full))[:, 1]
    p_lk = model["lin_key"].predict_proba(_clean(key))[:, 1]
    p_rf = model["rf"].predict_proba(_clean(full))[:, 1]
    return 0.4 * p_gbm + 0.2 * p_rf + 0.25 * p_lf + 0.15 * p_lk


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _apply_calibration(p, cal):
    a, b = cal
    return 1.0 / (1.0 + np.exp(-(a + b * _logit(p))))


def _choose_calibration(full, key, y, feature_names, n_folds=4):
    """Choose the boosting round count, then Platt-recalibrate the blend, both on
    out-of-fold predictions from contiguous blocks.

    A storm's 6-h rows are near-duplicates, so the random holdout that early stopping
    uses leaks and lets the trees run too long; contiguous folds keep a storm out of
    its own holdout, so the round count with the lowest out-of-fold Brier is honest.
    Averaging differently calibrated models pulls probabilities toward the middle,
    which the Brier score penalizes; the Platt map is kept only if it helps.
    Returns (round count or None, calibration).
    """
    identity = (0.0, 1.0)
    n = len(y)
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    staged = np.full((_MAX_ROUNDS, n), np.nan)
    parts = []
    for k in range(n_folds):
        test = np.zeros(n, dtype=bool)
        test[edges[k]:edges[k + 1]] = True
        if test.sum() < 20 or y[~test].min() == y[~test].max():
            return None, identity
        part = _fit_components(full[~test], key[~test], y[~test], feature_names, 2,
                               n_iter=_MAX_ROUNDS)
        curves = []
        for g in part["gbms"]:
            c = np.array([p[:, 1] for p in g.staged_predict_proba(full[test])])
            if len(c) < _MAX_ROUNDS:
                c = np.vstack([c, np.repeat(c[-1:], _MAX_ROUNDS - len(c), axis=0)])
            curves.append(c)
        staged[:, test] = np.mean(curves, axis=0)
        parts.append((test, part))
    if y.min() == y.max():
        return None, identity
    brier = np.mean((staged - y[None, :]) ** 2, axis=1)
    # Lightly smooth the curve, and refit on all rows with proportionally more rounds.
    smooth = np.convolve(brier, np.ones(21) / 21, mode="same")
    smooth[:10], smooth[-10:] = brier[:10], brier[-10:]
    best = int(np.argmin(smooth)) + 1
    n_iter = int(np.clip(round(best * n_folds / (n_folds - 1)), 50, _MAX_ROUNDS))

    oof = np.full(n, np.nan)
    for test, part in parts:
        oof[test] = _blend(part, full[test], key[test], p_gbm=staged[best - 1, test])
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof)[:, None], y)
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    # Shrink toward the identity to damp noise, and keep the map increasing.
    a, b = 0.75 * a, 1.0 + 0.75 * (b - 1.0)
    if not (np.isfinite(a) and np.isfinite(b)) or b <= 0:
        return n_iter, identity
    raw_s = np.mean((oof - y) ** 2)
    cal_s = np.mean((_apply_calibration(oof, (a, b)) - y) ** 2)
    return n_iter, ((a, b) if cal_s < raw_s else identity)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    full = _features(fit_x, feature_names)
    key = _key_features(fit_x, feature_names)
    try:
        n_iter, cal = _choose_calibration(full, key, y, feature_names)
    except ValueError:
        n_iter, cal = None, (0.0, 1.0)
    model = _fit_components(full, key, y, feature_names, 5, n_iter=n_iter)
    model["calibration"] = cal
    return model


def predict(model, x, feature_names):
    full = _features(x, feature_names)
    key = _key_features(x, feature_names)
    p = _apply_calibration(_blend(model, full, key), model.get("calibration", (0.0, 1.0)))
    return np.clip(p, 0.0, 1.0)
