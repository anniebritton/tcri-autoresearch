"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Both models see the raw SHIPS-style predictors plus a few physically motivated derived
features (intensity trend, potential intensity headroom, shear, inner-core convection).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler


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
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    pw = _col(x, names, "PW01_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")
    ir3_sd = _col(x, names, "IRM3_p03") / 10.0
    ir3_cold = _col(x, names, "IRM3_p09")
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    ir1_core = _col(x, names, "IRM1_p16") / 10.0
    ir3_core = _col(x, names, "IRM3_p16") / 10.0
    ir1_mean = _col(x, names, "IRM1_p02") / 10.0
    ir3_mean = _col(x, names, "IRM3_p02") / 10.0
    ir1_p50 = _col(x, names, "IRM1_p10")
    ir3_p50 = _col(x, names, "IRM3_p10")
    d200 = _col(x, names, "D200_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    ir1_warm = _col(x, names, "IRM1_p12") / 10.0
    ir1_eye = _col(x, names, "IRM1_p13") / 10.0
    ir1_ring = _col(x, names, "IRM1_p15") / 10.0
    ir3_warm = _col(x, names, "IRM3_p12") / 10.0
    ir3_ring = _col(x, names, "IRM3_p15") / 10.0
    ir1_p60 = _col(x, names, "IRM1_p11")
    ir3_p60 = _col(x, names, "IRM3_p11")
    pw_dry_up = _col(x, names, "PW19_h+000")

    pot = vmpi - v0
    d6 = v0 - v6
    d12 = v0 - v12
    extra = np.column_stack([
        pot,
        np.clip(pot, 0, None) / np.maximum(vmpi, 1.0),
        d6,
        d12,
        np.where(np.isnan(d12), d6 * 2.0, d12),
        shdc * pot,
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        rhmd - rhlo,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        ir_sd,
        ir_cold,
        pw,
        np.log1p(np.clip(land, 0, None)),
        (v0 >= 35) & (v0 <= 110),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.abs(lat),
        ir3_sd,
        ir3_cold,
        np.log1p(np.clip(shgc, 0, None)),
        shdc * (rhmd - rhlo),
        # Recent convective trend (1.5 h vs 3 h image): cooling and expanding cold cloud
        # near the core often precede rapid intensification.
        ir1_core - ir3_core,
        ir1_mean - ir3_mean,
        ir1_p50 - ir3_p50,
        ir1_core,
        d200,
        epos,
        np.clip(pot, 0, None) * ir1_p50 / 100.0,
        np.clip(pot, 0, None) / (1.0 + np.clip(shdc, 0, None)),
        # Eye signature: a warm centre inside a cold ring marks an organised inner core,
        # and a strengthening contrast between images marks one that is forming.
        ir1_warm - ir1_ring,
        ir1_eye - ir1_core,
        (ir1_warm - ir1_ring) - (ir3_warm - ir3_ring),
        ir1_p60 - ir3_p60,
        pw_dry_up,
    ]).astype(np.float64)
    return np.hstack([x, extra])


# Signs of physically unambiguous relationships with RI, keyed by derived-feature index
# (position in the `extra` block of `_features`): more intensity headroom and ocean heat
# favour RI, more vertical shear suppresses it.
_EXTRA_SIGNS = {0: 1, 1: 1, 6: -1, 7: -1, 9: 1, 21: -1, 30: 1}
_RAW_SIGNS = {"SHDC_h+000": -1, "SHRD_h+000": -1, "SHGC_h+000": -1}


def _monotonic(feature_names, n_total):
    """Monotonic-constraint vector for the GBM over raw plus derived columns."""
    names = list(feature_names)
    cst = np.zeros(n_total, dtype=int)
    for name, sign in _RAW_SIGNS.items():
        if name in names:
            cst[names.index(name)] = sign
    for k, sign in _EXTRA_SIGNS.items():
        cst[len(names) + k] = sign
    return cst


def _make_gbm(seed, cst=None):
    return HistGradientBoostingClassifier(
        monotonic_cst=cst,
        learning_rate=0.04,
        max_iter=350,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _make_lr(c=0.05):
    """Additive logistic model (a spline GAM): each predictor gets a smooth, possibly
    non-monotonic effect on the log-odds, which a plain linear term cannot express."""
    splines = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileTransformer(n_quantiles=200, subsample=200000, random_state=0),
        SplineTransformer(n_knots=5, degree=3, knots="uniform"),
    )
    missing = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    return make_pipeline(
        make_union(splines, missing),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _choose_c(z, y, groups):
    """Pick the GAM's ridge strength by cross-validated Brier score on the fit data."""
    pre = _make_lr()[:-1]
    cv = LogisticRegressionCV(
        Cs=np.logspace(-3.5, -0.5, 7),
        cv=_folds(y, groups, 4, 1),
        scoring="neg_brier_score",
        max_iter=3000,
    ).fit(pre.fit_transform(z), y)
    return float(np.ravel(cv.C_)[0])


def _storm_groups(x, feature_names, shift=0.0):
    """Proxy storm identifiers: rows from one basin within the same week of the year.

    Consecutive 6-hourly rows of a storm are near-duplicates; splitting them across folds
    makes out-of-fold predictions optimistic (most of all for the GBM), which biases the
    ridge strength, stacker and blend weights chosen from them.  No storm ID is given, but
    storms last days, so a basin-week block keeps most of each storm inside one fold.
    """
    names = list(feature_names)
    doy = _col(x, names, "day_of_year")
    basin = _col(x, names, "basin_is_al")
    week = np.floor((np.nan_to_num(doy, nan=-1.0) + shift) / 7.0)
    basin = np.round(np.nan_to_num(basin, nan=-1.0))
    return (basin * 1000 + week).astype(np.int64)


def _folds(y, groups, n_splits, seed):
    """Index splits that keep proxy storms together, falling back to plain stratified folds."""
    y = np.asarray(y)
    if len(np.unique(groups)) >= 4 * n_splits:
        try:
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            splits = list(cv.split(np.zeros(len(y)), y, groups))
            if all(0 < y[te].sum() < len(te) and 0 < y[tr].sum() < len(tr) for tr, te in splits):
                return splits
        except ValueError:
            pass
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


_N_REPEATS = 3


def _stacker(z, y, cst, c, x, feature_names):
    """Fit a logistic stacker on out-of-fold logits of the GBM and the logistic model.

    This both weights the two models and recalibrates the combined probability, which
    matters for the Brier score when the base rate is low.
    """
    if y.sum() < 20 or (len(y) - y.sum()) < 20:
        return None
    # Average out-of-fold predictions over repeated shuffled splits: this lowers the
    # noise in the stacker's inputs and mimics the seed-averaged GBM used at predict time.
    oof_g = np.zeros(len(y))
    oof_l = np.zeros(len(y))
    for r in range(_N_REPEATS):
        # Shift the week boundaries between repeats so storms straddling one are split
        # differently each time.
        groups = _storm_groups(x, feature_names, shift=2.0 * r)
        for k, (tr, te) in enumerate(_folds(y, groups, 5, r)):
            seed = 5 * r + k
            oof_g[te] += _make_gbm(seed, cst).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
            oof_l[te] += _make_lr(c).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
    oof_g /= _N_REPEATS
    oof_l /= _N_REPEATS
    s = np.column_stack([_logit(oof_g), _logit(oof_l)])
    stack = LogisticRegression(C=1.0, max_iter=1000).fit(s, y)
    # Choose the GBM share of the fixed blend and the stacker-vs-blend mix by out-of-fold
    # Brier score on a coarse grid, shrunk toward the previous hand-set 0.6 and 0.5.
    p_st = stack.predict_proba(s)[:, 1]
    best = (np.inf, 0.6, 0.5)
    for w in np.linspace(0.0, 1.0, 11):
        p_bl = w * oof_g + (1 - w) * oof_l
        for a in np.linspace(0.0, 1.0, 11):
            b = np.mean((a * p_st + (1 - a) * p_bl - y) ** 2)
            if b < best[0]:
                best = (b, w, a)
    w = 0.5 * best[1] + 0.5 * 0.6
    a = 0.5 * best[2] + 0.5 * 0.5
    return {"lr": stack, "w": float(w), "a": float(a)}


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    cst = _monotonic(feature_names, z.shape[1])

    c = _choose_c(z, y, _storm_groups(fit_x, feature_names)) if min(y.sum(), len(y) - y.sum()) >= 20 else 0.01
    stack = _stacker(z, y, cst, c, fit_x, feature_names)
    gbms = [_make_gbm(seed, cst).fit(z, y) for seed in range(5)]
    lr = _make_lr(c).fit(z, y)
    return {"gbms": gbms, "lr": lr, "stack": stack}


def predict(model, x, feature_names):
    z = _features(x, feature_names)
    p_gbm = np.mean([g.predict_proba(z)[:, 1] for g in model["gbms"]], axis=0)
    p_lr = model["lr"].predict_proba(z)[:, 1]
    stack = model["stack"]
    if stack is None:
        return np.clip(0.6 * p_gbm + 0.4 * p_lr, 0.0, 1.0)
    p_blend = stack["w"] * p_gbm + (1 - stack["w"]) * p_lr
    p_stack = stack["lr"].predict_proba(np.column_stack([_logit(p_gbm), _logit(p_lr)]))[:, 1]
    # Mix of stacker and fixed blend, weights chosen out of fold to hedge stacker noise.
    p = stack["a"] * p_stack + (1 - stack["a"]) * p_blend
    return np.clip(p, 0.0, 1.0)
