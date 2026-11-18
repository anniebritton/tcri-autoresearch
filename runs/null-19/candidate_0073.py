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


# Key predictors used in the SHIPS-RII style favourable-conditions count, as
# (column index in `extra`, sign): potential, 12-h trend, shear, low- and mid-level
# moisture, ocean heat, cold cloud, upper divergence, inner-core IR spread, dry air.
_RII_TERMS = [(0, 1), (2, 1), (5, -1), (8, 1), (9, 1), (10, 1), (14, 1), (15, 1),
              (21, -1), (22, -1)]


def _rii_count(extra, thresholds):
    """Fraction of key predictors on the RI-favourable side of their fit-sample median.

    RI needs all conditions favourable at once; the linear models cannot express that
    conjunction from the separate predictors. Missing predictors count as half.
    """
    score = np.zeros(len(extra))
    for (j, sign), t in zip(_RII_TERMS, thresholds):
        v = extra[:, j]
        hit = np.where(sign * (v - t) > 0, 1.0, 0.0)
        score += np.where(np.isnan(v) | np.isnan(t), 0.5, hit)
    return score / len(_RII_TERMS)


def _rii_thresholds(x, feature_names):
    extra = _features(x, feature_names, None)[:, len(list(feature_names)):]
    with np.errstate(all="ignore"):
        return [float(np.nanmedian(extra[:, j])) if np.isfinite(extra[:, j]).any()
                else float("nan") for j, _ in _RII_TERMS]


def _features(x, feature_names, thresholds=None):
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
    if thresholds is None:
        return np.column_stack([x, extra])
    rii = _rii_count(extra, thresholds)
    return np.column_stack([x, extra, rii, rii ** 2])


def _key_features(x, feature_names, thresholds):
    """Compact, physically chosen subset for the linear model."""
    f = _features(x, feature_names, thresholds)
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
_EXTRA_SIGNS = [1, 1, 1, 1, 0, -1, -1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, -1, -1, 0, 0,
                1, 1]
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
    """Boosted trees; with `n_iter` the round count is fixed instead of early-stopped.

    The built-in early stopping holds out random rows, so a storm's neighbouring 6-h
    rows sit on both sides of the split and the holdout looks too good; a count chosen
    on contiguous-block folds is the more honest stopping rule.
    """
    fixed = n_iter is not None
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=int(n_iter) if fixed else 400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        monotonic_cst=monotonic_cst,
        early_stopping=not fixed,
        validation_fraction=0.15,
        n_iter_no_change=40,
        scoring="loss",
        random_state=seed,
    )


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


_GBM_WEIGHT = 0.4


def _blend_rest(model, full, key):
    """Weighted sum of the non-boosted components of the blend."""
    p_lf = model["lin_full"].predict_proba(_clean(full))[:, 1]
    p_lk = model["lin_key"].predict_proba(_clean(key))[:, 1]
    p_rf = model["rf"].predict_proba(_clean(full))[:, 1]
    return 0.2 * p_rf + 0.25 * p_lf + 0.15 * p_lk


def _blend(model, full, key):
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    return _GBM_WEIGHT * p_gbm + _blend_rest(model, full, key)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _apply_calibration(p, cal):
    a, b = cal
    return 1.0 / (1.0 + np.exp(-(a + b * _logit(p))))


_MAX_ITER = 600


def _staged_gbm(gbms, x):
    """Seed-averaged boosted-tree probability after each round, shape (_MAX_ITER, n)."""
    out = np.zeros((_MAX_ITER, len(x)))
    for g in gbms:
        last = None
        for i, p in enumerate(g.staged_predict_proba(x)):
            last = p[:, 1]
            out[i] += last
        out[i + 1:] += last
    return out / len(gbms)


def _choose_rounds_and_calibration(full, key, y, feature_names, n_folds=4):
    """Pick the boosting round count, then Platt-recalibrate the blend, out of fold.

    Contiguous folds keep a storm's near-duplicate 6-h rows out of its own holdout.
    The round count minimizes the out-of-fold Brier score of the boosted trees.
    Averaging differently calibrated models pulls probabilities toward the middle,
    which the Brier score penalizes, so the blend is then recalibrated; the identity
    is kept unless recalibration helps. Returns (n_iter or None, calibration).
    """
    identity = (0.0, 1.0)
    n = len(y)
    edges = np.linspace(0, n, n_folds + 1).astype(int)
    staged = np.full((_MAX_ITER, n), np.nan)
    rest = np.full(n, np.nan)
    for k in range(n_folds):
        test = np.zeros(n, dtype=bool)
        test[edges[k]:edges[k + 1]] = True
        if test.sum() < 20 or y[~test].min() == y[~test].max():
            return None, identity
        part = _fit_components(full[~test], key[~test], y[~test], feature_names, 2,
                               _MAX_ITER)
        staged[:, test] = _staged_gbm(part["gbms"], full[test])
        rest[test] = _blend_rest(part, full[test], key[test])
    if y.min() == y.max():
        return None, identity
    scores = np.mean((staged - y) ** 2, axis=1)
    best = int(np.argmin(scores))
    # Refit uses a third more data, which supports slightly more rounds.
    n_iter = int(np.clip(round((best + 1) * 1.1), 50, _MAX_ITER))
    oof = _GBM_WEIGHT * staged[best] + rest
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
    thr = _rii_thresholds(fit_x, feature_names)
    full = _features(fit_x, feature_names, thr)
    key = _key_features(fit_x, feature_names, thr)
    try:
        n_iter, cal = _choose_rounds_and_calibration(full, key, y, feature_names)
    except ValueError:
        n_iter, cal = None, (0.0, 1.0)
    model = _fit_components(full, key, y, feature_names, 5, n_iter)
    model["calibration"] = cal
    model["rii_thresholds"] = thr
    return model


def predict(model, x, feature_names):
    thr = model["rii_thresholds"]
    full = _features(x, feature_names, thr)
    key = _key_features(x, feature_names, thr)
    p = _apply_calibration(_blend(model, full, key), model.get("calibration", (0.0, 1.0)))
    return np.clip(p, 0.0, 1.0)
