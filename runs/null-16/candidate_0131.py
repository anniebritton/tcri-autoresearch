"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, intensification
potential, shear, moisture, ocean heat) are added to the raw columns. A regularized
logistic regression, a shallow histogram gradient-boosting model, a heavily
regularized extra-trees forest, an additive spline (GAM-like) logistic model, a
depth-2 (pairwise-interaction) boosting model and a small, strongly regularized neural
net are fitted; nonnegative blend weights summing to one are chosen by minimizing the
out-of-fold Brier score on the fitting data, with folds
grouped by storm tracks reconstructed from chained fixes so that near-duplicate fixes of
one storm do not leak across folds. A
two-parameter logistic recalibration of the blend is then fitted on the same
out-of-fold predictions. A logit-space stack of the members (logarithmic pooling),
also fitted to out-of-fold Brier, replaces that blend when it scores better. The
boosting member is monotonically constrained in shear, potential, persistence, ocean
heat, cold-cloud coverage, inner-core moisture and dry upshear air. Both boosters'
lengths are chosen from staged out-of-fold predictions on the same storm-grouped folds.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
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
    mpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    ir_sd_core = _col(x, names, "IRM1_p03") / 10.0
    ir_vcold = _col(x, names, "IRM1_p11")
    pw_core = _col(x, names, "PW01_h+000") / 10.0
    d200 = _col(x, names, "D200_h+000")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")
    ir_cold30 = _col(x, names, "IRM1_p08")
    ir_sd_core3 = _col(x, names, "IRM3_p03") / 10.0
    pw_upshear = _col(x, names, "PW19_h+000")
    twxc = _col(x, names, "TWXC_h+000") / 10.0
    basin = _col(x, names, "basin_is_al")
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = mpi - v0
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            pot,
            np.clip(pot, 0, None) / np.clip(mpi, 1.0, None),
            shdc,
            np.log1p(np.clip(shdc, 0, None)),
            shrd,
            pot * np.exp(-shdc / 15.0),
            (rhlo + rhmd) / 2.0,
            ohc,
            sst,
            np.log1p(np.clip(land, 0, None)),
            ir_sd,
            ir_cold,
            ir_cold - ir_cold3,
            np.isnan(v12).astype(float),
            ir_sd_core,
            ir_vcold,
            pw_core,
            d200,
            np.abs(lat),
            np.cos(2 * np.pi * (doy - 245.0) / 365.25),
            # RI climatology peaks for tropical storms and weak hurricanes.
            np.exp(-(((v0 - 65.0) / 30.0) ** 2)),
            (v0 - v12) * np.exp(-shdc / 15.0),
            # Further SHIPS-RII predictors: cold-cloud coverage, its trend, dry upshear air.
            ir_cold30,
            ir_sd_core - ir_sd_core3,
            pw_upshear,
            twxc,
            np.clip(pot, 0, None) * ir_cold30 / 100.0,
            # RI climatology and predictor sensitivities differ between AL and EP.
            basin * shdc,
            basin * (v0 - v12),
            basin * ohc,
            basin * np.clip(pot, 0, None),
        ])
    return np.hstack([x, extra])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _make_gam():
    # Additive spline logistic model (GAM-like): smooth nonlinear per-predictor effects,
    # in the spirit of SHIPS-RII thresholds, but with no interactions.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=0.003, max_iter=3000),
    )


# Derived predictors (indices into the extra block of _features) whose effect on RI
# probability has a physically certain sign: recent intensification, intensification
# potential and moisture raise it; vertical wind shear lowers it.
# Ocean heat content, cold-cloud coverage and inner-core moisture raise it; dry upshear
# air and an asymmetric (high brightness-temperature spread) cloud field lower it.
# Proximity to land and a poleward position (cooler, more sheared environment) lower it.
_MONO_EXTRA = {0: 1, 1: 1, 2: 1, 3: 1, 4: -1, 5: -1, 6: -1, 7: 1, 8: 1, 9: 1, 13: 1, 16: -1,
               11: 1, 17: 1, 18: 1, 20: -1, 23: 1, 24: 1, 26: -1, 28: 1}
_MONO_RAW = {"SHDC_h+000": -1, "SHRD_h+000": -1, "RHLO_h+000": 1, "RHMD_h+000": 1,
             "NOHC_h+000": 1, "IRM1_p03": -1, "IRM1_p08": 1, "IRM1_p09": 1, "IRM1_p11": 1,
             "PW01_h+000": 1, "PW19_h+000": -1, "distance_to_land_km": 1}


def _monotonic(feature_names):
    """Monotonic constraints for the boosting member, aligned with the _features columns.

    Constraining a few shear, potential and persistence predictors removes spurious
    wiggles that shallow trees fit to noise in a small, rare-event sample.
    """
    names = list(feature_names)
    n_extra = _features(np.zeros((1, len(names))), names).shape[1] - len(names)
    cst = [_MONO_RAW.get(n, 0) for n in names] + [0] * n_extra
    for i, s in _MONO_EXTRA.items():
        if i < n_extra:
            cst[len(names) + i] = s
    return cst


def _make_gb(seed=0, monotonic=None, max_iter=600):
    return HistGradientBoostingClassifier(
        monotonic_cst=monotonic,
        learning_rate=0.02,
        max_iter=max_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_gb2(seed=0, monotonic=None, max_iter=500):
    # Depth-2 booster: main effects plus pairwise interactions only, a smoother and more
    # diverse member than the 15-leaf trees (e.g. shear x potential, as in SHIPS-RII).
    return HistGradientBoostingClassifier(
        monotonic_cst=monotonic,
        learning_rate=0.03,
        max_iter=max_iter,
        max_depth=2,
        min_samples_leaf=60,
        l2_regularization=3.0,
        max_features=0.7,
        early_stopping=False,
        random_state=seed,
    )


# Boosting lengths: the previous fixed values are the defaults, the maxima bound the
# out-of-fold search, and staged predictions are scored every _STAGE_STEP iterations.
_GB_DEFAULT, _GB_MAX = 600, 1000
_GB2_DEFAULT, _GB2_MAX = 500, 900
_STAGE_STEP = 25


def _staged(model, x):
    """Positive-class probabilities after every _STAGE_STEP boosting iterations."""
    out = [p[:, 1] for i, p in enumerate(model.staged_predict_proba(x), 1) if i % _STAGE_STEP == 0]
    return np.column_stack(out)


def _pick_stage(staged, y, default):
    """Boosting length with the lowest out-of-fold Brier score, and its predictions.

    A fixed length with no early stopping either under- or over-fits depending on the
    sample; choosing it on the storm-grouped out-of-fold predictions adapts it. A
    stage is preferred over the previous default only when it is clearly better, and
    shorter lengths are preferred among near-ties, to limit selection optimism.
    """
    briers = np.mean((staged - y[:, None]) ** 2, axis=0)
    d = min(default // _STAGE_STEP, staged.shape[1]) - 1
    tol = 1e-5
    best = int(np.argmin(briers))
    if briers[best] > briers[d] - tol:
        best = d
    else:
        best = int(np.flatnonzero(briers <= briers[best] + tol)[0])
    return (best + 1) * _STAGE_STEP, staged[:, best]


def _make_mlp(seed=0, n=1000):
    # Small, strongly L2-regularized neural net on Gaussianized predictors: smooth
    # nonlinear interactions, a different inductive bias from the trees and the GAM.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileTransformer(n_quantiles=int(min(1000, max(10, n))), output_distribution="normal",
                            random_state=seed),
        MLPClassifier(hidden_layer_sizes=(32,), alpha=3.0, learning_rate_init=1e-3,
                      batch_size=256, max_iter=150, early_stopping=False, random_state=seed),
    )


def _fit_mlps(x, y, n_seeds=5):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [_make_mlp(seed, len(y)).fit(x, y) for seed in range(n_seeds)]


def _make_et(seed=0):
    return ExtraTreesClassifier(
        n_estimators=500,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=seed,
    )


def _imputer():
    return SimpleImputer(strategy="median", keep_empty_features=True)


def _blend_weights(oofs, y):
    k = oofs.shape[1]

    def loss(z):
        w = np.exp(z - z.max())
        w = w / w.sum()
        return np.mean((oofs @ w - y) ** 2)

    res = minimize(loss, np.zeros(k), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 2000})
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _calibration(p_oof, y):
    """Platt-style slope and intercept on the blend's logit, fitted to out-of-fold Brier.

    A convex average of probabilities is pulled toward the middle (the leaf-smoothed
    forest especially), so the blend tends to be under-confident for rare RI events.
    A mild ridge toward the identity map keeps the correction small and stable.
    """
    z = _logit(p_oof)

    def loss(theta):
        p = 1.0 / (1.0 + np.exp(-(theta[0] * z + theta[1])))
        return np.mean((p - y) ** 2) + 1e-4 * ((theta[0] - 1.0) ** 2 + theta[1] ** 2)

    res = minimize(loss, np.array([1.0, 0.0]), method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-10, "maxiter": 1000})
    theta = res.x if np.all(np.isfinite(res.x)) else np.array([1.0, 0.0])
    theta[0] = float(np.clip(theta[0], 0.5, 2.0))
    theta[1] = float(np.clip(theta[1], -1.0, 1.0))
    if np.mean((1.0 / (1.0 + np.exp(-(theta[0] * z + theta[1]))) - y) ** 2) >= np.mean((p_oof - y) ** 2):
        theta = np.array([1.0, 0.0])
    return (float(theta[0]), float(theta[1]))


def _logit_stack(oofs, y, w, calib):
    """Logarithmic pooling: Brier-fitted logistic combination of the members' logits.

    A linear average of probabilities is under-confident even after a single Platt
    map; pooling in logit space with per-member slopes sharpens agreement between
    members. The ridge pulls toward the linear blend's weights times the Platt slope,
    and the stack is kept only if its out-of-fold Brier beats the linear blend.
    """
    z = _logit(oofs)
    a0, b0 = calib
    prior = np.append(a0 * w, b0)

    def loss(theta):
        p = 1.0 / (1.0 + np.exp(-(z @ theta[:-1] + theta[-1])))
        return np.mean((p - y) ** 2) + 1e-4 * np.sum((theta - prior) ** 2)

    res = minimize(loss, prior, method="L-BFGS-B",
                   bounds=[(0.0, 2.0)] * z.shape[1] + [(-3.0, 3.0)])
    theta = res.x
    if not np.all(np.isfinite(theta)):
        return None
    p_stack = 1.0 / (1.0 + np.exp(-(z @ theta[:-1] + theta[-1])))
    p_lin = 1.0 / (1.0 + np.exp(-(a0 * _logit(oofs @ w) + b0)))
    if np.mean((p_stack - y) ** 2) >= np.mean((p_lin - y) ** 2):
        return None
    return theta


def _clip_finite(x):
    x = np.where(np.isinf(x), np.nan, x)
    return x


def _storm_groups(fit_x, feature_names):
    """Pseudo-storm groups: fixes chained into tracks, falling back to season blocks.

    Consecutive 6-hourly fixes of one storm are near-duplicates; keeping them in the
    same fold makes the out-of-fold scores (and hence blend weights) honest. A fix is
    linked to an earlier one in the same basin when its 6 h (or 12 h) prior intensity
    equals that fix's initial intensity, the dates are at most a day apart and the
    centres are close (with a consistent 12 h prior when
    known); connected components of these links are the groups. Spurious
    links only merge groups, which keeps the folds conservative.
    """
    names = list(feature_names)
    x = np.asarray(fit_x, dtype=np.float64)
    n = len(x)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=-10.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    blocks = (np.round(basin) * 100 + np.floor(doy / 10.0)).astype(np.int64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    if np.all(np.isnan(v0)) or np.all(np.isnan(lat)) or np.all(np.isnan(lon)):
        return blocks

    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for j in range(n):
        for prior, dist in ((v6, 2.5), (v12, 4.0)):
            if not np.isfinite(prior[j]):
                continue
            dd = doy[j] - doy
            dd = np.where(dd < -300, dd + 365, dd)
            cand = ((basin == basin[j]) & (dd >= 0) & (dd <= 1) & (v0 == prior[j])
                    & (np.abs(lat - lat[j]) <= dist) & (np.abs(lon - lon[j]) <= dist))
            cand[j] = False
            if prior is v6 and np.isfinite(v12[j]):
                # The predecessor's own 6 h prior must then match this fix's 12 h prior.
                cand &= ~(np.isfinite(v6) & (v6 != v12[j]))
            if cand.any():
                for i in np.flatnonzero(cand):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
                break
    roots = np.array([find(i) for i in range(n)])
    _, groups = np.unique(roots, return_inverse=True)
    # Too much chaining across seasons would collapse the folds; keep the blocks then.
    if np.bincount(groups).max() > n / 10 or len(np.unique(groups)) < 20:
        return blocks
    return groups.astype(np.int64)


def _folds(feats, y, groups, n_splits):
    if len(np.unique(groups)) >= 4 * n_splits:
        try:
            skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
            folds = list(skf.split(feats, y, groups))
            if all(0 < y[tr].sum() < len(tr) and len(te) > 0 for tr, te in folds):
                return folds
        except ValueError:
            pass
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    return list(skf.split(feats, y))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    feats = _clip_finite(_features(fit_x, feature_names))
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    # Out-of-fold predictions to choose the blend weights.
    n_splits = int(min(5, max(2, np.bincount(y).min())))
    oofs = np.zeros((len(y), 6))
    groups = _storm_groups(fit_x, feature_names)
    mono = _monotonic(feature_names)
    staged_gb = np.zeros((len(y), _GB_MAX // _STAGE_STEP))
    staged_gb2 = np.zeros((len(y), _GB2_MAX // _STAGE_STEP))
    for tr, te in _folds(feats, y, groups, n_splits):
        lr = _make_lr().fit(feats[tr], y[tr])
        oofs[te, 0] = lr.predict_proba(feats[te])[:, 1]
        # Same seed-bagged average as the final model, so blend weights and calibration
        # are fitted to predictions with the variance the deployed member actually has.
        staged_gb[te] = np.mean([_staged(_make_gb(seed, mono, _GB_MAX).fit(feats[tr], y[tr]), feats[te])
                                 for seed in range(5)], axis=0)
        imp = _imputer().fit(feats[tr])
        et = _make_et().fit(imp.transform(feats[tr]), y[tr])
        oofs[te, 2] = et.predict_proba(imp.transform(feats[te]))[:, 1]
        oofs[te, 3] = _make_gam().fit(feats[tr], y[tr]).predict_proba(feats[te])[:, 1]
        staged_gb2[te] = np.mean([_staged(_make_gb2(seed, mono, _GB2_MAX).fit(feats[tr], y[tr]), feats[te])
                                  for seed in range(3)], axis=0)
        oofs[te, 5] = np.mean([m.predict_proba(feats[te])[:, 1] for m in _fit_mlps(feats[tr], y[tr])],
                              axis=0)
    # Boosting length per booster, chosen on the storm-grouped out-of-fold Brier score.
    n_gb, oofs[:, 1] = _pick_stage(staged_gb, y, _GB_DEFAULT)
    n_gb2, oofs[:, 4] = _pick_stage(staged_gb2, y, _GB2_DEFAULT)
    w = _blend_weights(oofs, y)
    calib = _calibration(oofs @ w, y)
    stack = _logit_stack(oofs, y, w, calib)

    lr = _make_lr().fit(feats, y)
    gbs = [_make_gb(seed, mono, n_gb).fit(feats, y) for seed in range(5)]
    imp = _imputer().fit(feats)
    et = _make_et().fit(imp.transform(feats), y)
    et.set_params(n_jobs=1)
    gam = _make_gam().fit(feats, y)
    gb2s = [_make_gb2(seed, mono, n_gb2).fit(feats, y) for seed in range(3)]
    mlps = _fit_mlps(feats, y)
    return {"const": None, "w": w, "calib": calib, "lr": lr, "gbs": gbs, "imp": imp, "et": et,
            "gam": gam, "stack": stack, "base": base,
            "gb2s": gb2s, "mlps": mlps}


def predict(model, x, feature_names):
    n = len(x)
    if model["const"] is not None:
        return np.full(n, model["const"])
    feats = _clip_finite(_features(x, feature_names))
    p_lr = model["lr"].predict_proba(feats)[:, 1]
    p_gb = np.mean([g.predict_proba(feats)[:, 1] for g in model["gbs"]], axis=0)
    p_et = model["et"].predict_proba(model["imp"].transform(feats))[:, 1]
    p_gam = model["gam"].predict_proba(feats)[:, 1]
    p_gb2 = np.mean([g.predict_proba(feats)[:, 1] for g in model["gb2s"]], axis=0)
    p_mlp = np.mean([m.predict_proba(feats)[:, 1] for m in model["mlps"]], axis=0)
    stack = model.get("stack")
    if stack is not None:
        z = _logit(np.column_stack([p_lr, p_gb, p_et, p_gam, p_gb2, p_mlp]))
        p = 1.0 / (1.0 + np.exp(-(z @ stack[:-1] + stack[-1])))
    else:
        w = model["w"]
        p = w[0] * p_lr + w[1] * p_gb + w[2] * p_et + w[3] * p_gam + w[4] * p_gb2 + w[5] * p_mlp
        a, b = model["calib"]
        p = 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
