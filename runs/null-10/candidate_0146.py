"""Rapid-intensification probability: blend of gradient boosting and regularised logistic regression.

Both models see the raw SHIPS-style predictors plus a few physically motivated derived
features (recent intensity trend, intensification potential, shear and moisture terms).
Averaging a flexible tree model with a smooth linear model keeps the probabilities
well calibrated, which is what the Brier score rewards.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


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
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    ohc = _col(x, names, "NOHC_h+000")
    land = _col(x, names, "distance_to_land_km")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw = _col(x, names, "PW21_h+000") / 10.0
    pw_dry = _col(x, names, "PW19_h+000")
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v6,
        v0 - v12,
        pot,
        pot / np.maximum(vmpi, 1.0),
        np.clip(pot, 0, None) * np.clip(1.0 - shdc / 30.0, 0, None),
        shdc * np.clip(pot, 0, None),
        np.minimum(shdc, shrd),
        (rhlo + rhmd) / 2.0,
        sst - 26.0,
        np.log1p(np.clip(ohc, 0, None)),
        np.log1p(np.clip(land, 0, None)),
        ir_sd,
        ir_cold,
        v0 ** 2 / 100.0,
        ir_mean,
        ir_core - ir_mean,
        d200,
        pw,
        pw_dry,
        (v0 - v12) * np.clip(1.0 - shdc / 30.0, 0, None),
    ])
    return np.column_stack([x, extra])


def _gam_features(x, feature_names):
    """Compact SHIPS-RII-style predictor set for the additive spline member."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    return np.column_stack([
        v0,
        v0 - v12,
        # Most recent 6 h trend: the latest persistence signal, which the
        # additive member otherwise only sees blurred into the 12 h change.
        v0 - v6,
        vmpi - v0,
        _col(x, names, "SHDC_h+000") / 10.0,
        _col(x, names, "SHRD_h+000") / 10.0,
        _col(x, names, "D200_h+000") / 10.0,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        _col(x, names, "NSST_h+000") / 10.0,
        np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)),
        _col(x, names, "IRM1_p03") / 10.0,
        _col(x, names, "IRM1_p09"),
        _col(x, names, "IRM1_p13") / 10.0,
        _col(x, names, "PW21_h+000") / 10.0,
        _col(x, names, "PW19_h+000"),
        np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
        _col(x, names, "init_lat"),
        # Vortex organisation, boundary-layer instability and coldest inner-core
        # cloud top: RI precursors the trees see but the additive member did not.
        _col(x, names, "TWAC_h+000") / 10.0,
        _col(x, names, "EPOS_h+000") / 10.0,
        _col(x, names, "IRM1_p15") / 10.0,
    ])


_N_EXTRA = 20

_HGB_ITERS = (150, 250, 400, 600, 800, 1100)


# (max_leaf_nodes, min_samples_leaf) candidates: the original setting plus a
# shallower, more heavily pooled one suited to the rare RI class, plus a
# near-additive one (stumps-like trees capture mostly main effects and pairs).
_HGB_SHAPES = ((15, 40), (6, 80), (3, 120))


def _make_hgb(seed, n_iter=400, shape=_HGB_SHAPES[0]):
    return HistGradientBoostingClassifier(
        learning_rate=0.02,
        max_iter=n_iter,
        max_leaf_nodes=shape[0],
        min_samples_leaf=shape[1],
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_lr():
    return make_pipeline(
        # Missingness is informative (no 6 h or 12 h fix means a newly tracked
        # storm), and the penalty is picked by inner-CV Brier instead of fixed.
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 8),
            cv=4,
            scoring="neg_brier_score",
            max_iter=2000,
            l1_ratios=(0.0,),
            use_legacy_attributes=False,
        ),
    )


def _make_et(n_estimators=500):
    # Heavily averaged randomized trees: a third, structurally different member
    # whose errors are only loosely correlated with the boosted trees.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


def _make_gam():
    # Additive logistic model on cubic splines of a curated predictor set: smooth
    # and well calibrated like the linear member, but able to bend where the
    # physics does (RI odds peak at middling intensity, fall off sharply with shear).
    return make_pipeline(
        SimpleImputer(strategy="median"),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 8),
            cv=4,
            scoring="neg_brier_score",
            max_iter=2000,
            l1_ratios=(0.0,),
            use_legacy_attributes=False,
        ),
    )


_PRIOR = np.array([0.35, 0.2, 0.15, 0.2, 0.1])

# Fixed shape for the curated-input boosted member; its tree count is chosen out of fold.
_CUR_SHAPE = (6, 80)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _storm_groups(x, feature_names):
    """Approximate storm identity (basin, ~8-day window) so folds do not split a storm."""
    names = list(feature_names)
    doy = _col(x, names, "day_of_year")
    basin = _col(x, names, "basin_is_al")
    if not np.isfinite(doy).any():
        return None
    doy = np.where(np.isfinite(doy), doy, -8.0)
    basin = np.where(np.isfinite(basin), basin, -1.0)
    return (np.floor(doy / 8.0) * 3 + basin + 1).astype(int)


def _et_features(z, g, n_raw):
    """Curated inputs for the extra-trees member: derived terms plus the GAM set.

    Randomised splits on ~140 mostly weak raw columns dilute the few strong RI
    predictors; restricting the member to the physically chosen ones keeps it
    diverse from the boosted trees while sharpening its probabilities.
    """
    return np.column_stack([z[:, n_raw:], g])


def _blend_weights(z, g, y, keep, groups=None):
    """Choose blend weights by out-of-fold Brier score, shrunk toward the prior.

    The prior split was set by hand; a simplex grid search on predictions the
    members never trained on lets the data say how much each member deserves,
    and averaging with the prior guards against fold noise.
    """
    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits < 2:
        return _PRIOR, (0.0, 1.0), (400, _HGB_SHAPES[0]), 0, 400
    oof = np.zeros((len(y), 5))
    staged_cur = np.zeros((len(y), len(_HGB_ITERS)))
    staged = np.zeros((len(y), len(_HGB_SHAPES) * len(_HGB_ITERS)))
    if groups is not None and len(np.unique(groups)) >= 4 * n_splits:
        folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        splits = list(folds.split(z, y, groups))
    else:
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        splits = list(folds.split(z, y))
    for k, (tr, te) in enumerate(splits):
        # One long boosting run per fold, read off at several lengths, so the
        # tree count is chosen on storm-held-out data rather than fixed.
        # Tree shape is chosen the same way, jointly with the tree count.
        # Each fold averages two seeds so the out-of-fold boosted member is closer
        # to the seed-averaged one used at predict time; otherwise its extra noise
        # leads the blend to underweight it and the calibration slope to be too flat.
        for s, shape in enumerate(_HGB_SHAPES):
            for seed in (100 + k, 200 + k):
                m = _make_hgb(seed, max(_HGB_ITERS), shape).fit(z[tr], y[tr])
                for i, p in enumerate(m.staged_predict_proba(z[te])):
                    if i + 1 in _HGB_ITERS:
                        staged[te, s * len(_HGB_ITERS) + _HGB_ITERS.index(i + 1)] += 0.5 * p[:, 1]
        zl_tr, zl_te = z[tr][:, keep], z[te][:, keep]
        oof[te, 1] = _make_lr().fit(zl_tr, y[tr]).predict_proba(zl_te)[:, 1]
        e = _et_features(z, g, len(keep) - _N_EXTRA)
        oof[te, 2] = _make_et(200).fit(e[tr], y[tr]).predict_proba(e[te])[:, 1]
        oof[te, 3] = _make_gam().fit(g[tr], y[tr]).predict_proba(g[te])[:, 1]
        m = _make_hgb(300 + k, max(_HGB_ITERS), _CUR_SHAPE).fit(e[tr], y[tr])
        for i, p in enumerate(m.staged_predict_proba(e[te])):
            if i + 1 in _HGB_ITERS:
                staged_cur[te, _HGB_ITERS.index(i + 1)] = p[:, 1]
    j = int(np.argmin(np.mean((staged - y[:, None]) ** 2, axis=0)))
    n_iter = (_HGB_ITERS[j % len(_HGB_ITERS)], _HGB_SHAPES[j // len(_HGB_ITERS)])
    oof[:, 0] = staged[:, j]
    jc = int(np.argmin(np.mean((staged_cur - y[:, None]) ** 2, axis=0)))
    oof[:, 4] = staged_cur[:, jc]
    # Try both a probability-space and a logit-space (geometric-odds) average of
    # the members, and keep whichever gives the lower calibrated out-of-fold Brier.
    # Averaging logits keeps confident rare-event forecasts that averaging
    # probabilities flattens toward the base rate.
    best_score, best_out = np.inf, (_PRIOR, (0.0, 1.0), n_iter, 0)
    for mode in (0, 1):
        w = _search_weights(oof, y, mode)
        lb = _blend(oof, w, mode)
        calib = _platt(lb, y)
        p = 1.0 / (1.0 + np.exp(-(calib[0] + calib[1] * lb)))
        score = np.mean((p - y) ** 2)
        if score < best_score:
            best_score, best_out = score, (w, calib, n_iter, mode)
    return best_out + (_HGB_ITERS[jc],)


def _simplex(k, steps):
    """All weight vectors of length k on the simplex grid with the given resolution."""
    if k == 1:
        return [[steps]]
    return [[i] + rest for i in range(steps + 1) for rest in _simplex(k - 1, steps - i)]


def _blend(p, w, mode):
    """Blended logit of member probabilities p (rows x members)."""
    if mode == 1:
        return _logit(p) @ w
    return _logit(p @ w)


def _search_weights(oof, y, mode):
    grid = np.array(_simplex(oof.shape[1], 20), dtype=np.float64) / 20.0
    lo = _logit(oof)
    scores = []
    # Scored in chunks so memory stays bounded on large fit sets.
    for start in range(0, len(grid), 500):
        gw = grid[start:start + 500].T
        q = 1.0 / (1.0 + np.exp(-(lo @ gw))) if mode == 1 else oof @ gw
        scores.append(np.mean((q - y[:, None]) ** 2, axis=0))
    best_w = grid[int(np.argmin(np.concatenate(scores)))]
    w = 0.5 * best_w + 0.5 * _PRIOR
    return w / w.sum()


def _platt(lb, y):
    # Platt recalibration of the blended logit: averaging members compresses
    # probabilities toward the mean, which the Brier score penalises.  Half-shrunk
    # toward the identity map and bounded to guard against fold noise.
    cal = LogisticRegression(C=1e4, max_iter=1000).fit(lb.reshape(-1, 1), y)
    a, b = float(cal.intercept_[0]), float(cal.coef_[0, 0])
    if not (np.isfinite(a) and np.isfinite(b)):
        return (0.0, 1.0)
    b = 0.5 * float(np.clip(b, 0.7, 1.6)) + 0.5
    # Re-centre the intercept so the mean forecast matches the base rate.
    lo, hi = -3.0, 3.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(mid + b * lb)))) < np.mean(y):
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi), b)


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2:
        return {"base": base, "hgb": None, "lr": None}

    keep = np.isfinite(z).any(axis=0)
    g = _gam_features(fit_x, feature_names)
    weights, calib, n_iter, mode, n_cur = _blend_weights(z, g, y, keep, _storm_groups(fit_x, feature_names))
    hgb = [_make_hgb(seed, *n_iter).fit(z, y) for seed in range(10)]
    lr = _make_lr().fit(z[:, keep], y)
    et = _make_et().fit(_et_features(z, g, np.shape(fit_x)[1]), y)
    gam = _make_gam().fit(g, y)
    e = _et_features(z, g, np.shape(fit_x)[1])
    cur = [_make_hgb(50 + seed, n_cur, _CUR_SHAPE).fit(e, y) for seed in range(5)]
    return {"base": base, "hgb": hgb, "lr": lr, "et": et, "keep": keep, "w": weights,
            "calib": calib, "n_iter": n_iter, "gam": gam, "mode": mode,
            "cur": cur}


def predict(model, x, feature_names):
    if model["hgb"] is None:
        return np.full(len(x), model["base"])
    z = _features(x, feature_names)
    p_hgb = np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0)
    zl = z[:, model["keep"]]
    p_lr = model["lr"].predict_proba(zl)[:, 1]
    g = _gam_features(x, feature_names)
    e = _et_features(z, g, np.shape(x)[1])
    p_et = model["et"].predict_proba(e)[:, 1]
    p_cur = np.mean([m.predict_proba(e)[:, 1] for m in model["cur"]], axis=0)
    p_gam = model["gam"].predict_proba(g)[:, 1]
    w = model.get("w", _PRIOR)
    members = np.column_stack([p_hgb, p_lr, p_et, p_gam, p_cur])
    lb = _blend(members, w, model.get("mode", 0))
    a, b = model.get("calib", (0.0, 1.0))
    p = 1.0 / (1.0 + np.exp(-(a + b * lb)))
    return np.clip(p, 1e-4, 1 - 1e-4)
