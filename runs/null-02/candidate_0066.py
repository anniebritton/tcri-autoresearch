"""Rapid-intensification probability: blend of regularized logistic regression and
gradient boosting on SHIPS-style predictors plus physically motivated derived terms.

A third component is a spline logistic GAM on a short list of curated RI predictors,
which captures smooth nonlinear responses with far less variance than the trees.
Basin interaction terms give the linear component separate Atlantic and eastern-Pacific
slopes on the core predictors, and the GAM gets a basin offset.
A fourth component, heavily regularized extra-trees, adds a decorrelated nonlinear view.
The linear and GAM regularization strengths and the boosting length are chosen by
out-of-fold Brier score rather than fixed, and predictions average the cross-fitted fold models, so the blend and stacker see the inputs they were tuned on.
The booster is held monotone in the predictors whose RI response sign is well
established, which trades a little flexibility for less noise-fitting.
The four-way blend weights are chosen by out-of-fold Brier score on the fitting data,
and a logit-space logistic stacker on the same out-of-fold predictions recalibrates it;
the share given to the stacker is chosen from cross-fitted stacker predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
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
    sst = _col(x, names, "NSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    d200 = _col(x, names, "D200_h+000")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = np.deg2rad(_col(x, names, "day_of_year") * 360.0 / 365.25)
    shtd = np.deg2rad(_col(x, names, "SHTD_h+000"))
    al = _col(x, names, "basin_is_al")

    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v12,
        v0 - v6,
        pot,
        pot / np.maximum(vmpi, 1.0),
        v0 ** 2 / 100.0,
        np.log1p(np.maximum(shdc, 0.0)),
        shdc * v0 / 100.0,
        shrd,
        (rhlo + rhmd) / 2.0,
        np.log1p(np.maximum(ohc, 0.0)),
        sst,
        ir_sd,
        ir_cold,
        d200,
        np.log1p(np.maximum(land, 0.0)),
        np.abs(lat),
        np.minimum(pot, 120.0) * np.exp(-np.maximum(shdc, 0.0) / 15.0),
        # Day of year and shear heading are angles; encode them on the circle.
        np.cos(doy),
        np.sin(doy),
        shrd * np.cos(shtd),
        shrd * np.sin(shtd),
        # SHIPS-RII fits each basin separately; basin interactions let the linear
        # component learn basin-specific slopes for the core RI predictors.
        al * (v0 - v12),
        al * pot,
        al * np.log1p(np.maximum(shdc, 0.0)),
        al * (rhlo + rhmd) / 2.0,
        al * np.log1p(np.maximum(ohc, 0.0)),
        al * ir_cold,
    ])
    out = np.column_stack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _gam_features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    out = np.column_stack([
        v0,
        v0 - v12,
        vmpi - v0,
        _col(x, names, "SHDC_h+000"),
        _col(x, names, "SHRS_h+000"),
        _col(x, names, "RHMD_h+000"),
        _col(x, names, "NOHC_h+000"),
        _col(x, names, "IRM1_p05"),
        _col(x, names, "IRM1_p09"),
        _col(x, names, "IRM1_p13"),
        _col(x, names, "D200_h+000"),
        _col(x, names, "PW19_h+000"),
        _col(x, names, "EPOS_h+000"),
        _col(x, names, "distance_to_land_km"),
        np.abs(_col(x, names, "init_lat")),
        _col(x, names, "basin_is_al"),
    ])
    out[~np.isfinite(out)] = np.nan
    return out


def _linear(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _gam(c=0.1):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileTransformer(n_quantiles=200, output_distribution="uniform"),
        SplineTransformer(n_knots=5, degree=3),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _forest():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=20,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


# Physically established signs of the RI response (as in SHIPS-RII): more recent
# intensification, potential, moisture and ocean heat raise the odds; shear lowers them.
_RAW_SIGNS = {
    "SHDC_h+000": -1,
    "SHRD_h+000": -1,
    "RHLO_h+000": 1,
    "RHMD_h+000": 1,
    "NOHC_h+000": 1,
}
# Signs for the derived columns appended by _features, in order; 0 leaves one free.
_EXTRA_SIGNS = [1, 1, 1, 1, 0, -1, 0, -1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def _monotone(feature_names):
    names = list(feature_names)
    return [_RAW_SIGNS.get(n, 0) for n in names] + _EXTRA_SIGNS


def _boost(seed, n_iter=300, cst=None):
    return HistGradientBoostingClassifier(
        monotonic_cst=cst,
        learning_rate=0.03,
        max_iter=n_iter,
        early_stopping=False,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


_MAX_ITER = 600
# Candidate regularization strengths for the linear and GAM components, each grid
# centred on the previous fixed value.
_LIN_C = (0.01, 0.02, 0.05, 0.1, 0.2)
_GAM_C = (0.02, 0.05, 0.1, 0.2, 0.5)


def _boost_ensemble(f, y, n_iter=300, cst=None):
    return [_boost(s, n_iter, cst).fit(f, y) for s in range(5)]


def _boost_predict(models, f):
    return np.mean([m.predict_proba(f)[:, 1] for m in models], axis=0)


def _logits(parts):
    q = np.clip(np.nan_to_num(parts, nan=0.5), 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q)).T


def _staged_at(gb, f, n_iter):
    q = None
    for k, q in enumerate(gb.staged_predict_proba(f)):
        if k + 1 >= n_iter:
            break
    return q[:, 1]


def _fold_parts(fold, f, g, n_iter):
    lin, gam, gb, et = fold
    return np.vstack([
        lin.predict_proba(f)[:, 1],
        gam.predict_proba(g)[:, 1],
        _staged_at(gb, f, n_iter),
        et.predict_proba(f)[:, 1],
    ])


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    g = _gam_features(fit_x, feature_names)
    cst = _monotone(feature_names)
    base = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    if y.min() == y.max() or min(np.bincount(y, minlength=2)) < 10:
        return {"base": base, "lin": None, "gam": None, "gb": None, "et": None, "w": None, "stack": None}

    weights = np.array([0.2, 0.2, 0.4, 0.2])
    stack = None
    alpha = 0.5
    n_iter = 300
    lin_c, gam_c = 0.05, 0.1
    folds = int(min(5, np.bincount(y).min()))
    if folds >= 3:
        oof = np.zeros((4, len(y)))
        staged = np.zeros((_MAX_ITER, len(y)))
        # Unshuffled folds keep consecutive fixes of one storm mostly together, so
        # out-of-fold scores are less inflated by near-duplicate neighbouring rows.
        cv = StratifiedKFold(n_splits=folds, shuffle=False)
        lin_oof = np.zeros((len(_LIN_C), len(y)))
        gam_oof = np.zeros((len(_GAM_C), len(y)))
        fold_models = []
        for tr, te in cv.split(f, y):
            lin_k = [_linear(c).fit(f[tr], y[tr]) for c in _LIN_C]
            gam_k = [_gam(c).fit(g[tr], y[tr]) for c in _GAM_C]
            for k, m in enumerate(lin_k):
                lin_oof[k, te] = m.predict_proba(f[te])[:, 1]
            for k, m in enumerate(gam_k):
                gam_oof[k, te] = m.predict_proba(g[te])[:, 1]
            gb_fold = _boost(0, _MAX_ITER, cst).fit(f[tr], y[tr])
            for k, q in enumerate(gb_fold.staged_predict_proba(f[te])):
                staged[k, te] = q[:, 1]
            et_fold = _forest().fit(f[tr], y[tr])
            oof[3, te] = et_fold.predict_proba(f[te])[:, 1]
            fold_models.append((lin_k, gam_k, gb_fold, et_fold))
        # Choose the linear and GAM regularization strengths by out-of-fold Brier
        # rather than fixing them, so their shrinkage matches the fitting-set size.
        k_lin = int(np.argmin(np.mean((lin_oof - y) ** 2, axis=1)))
        k_gam = int(np.argmin(np.mean((gam_oof - y) ** 2, axis=1)))
        lin_c, gam_c = _LIN_C[k_lin], _GAM_C[k_gam]
        oof[0], oof[1] = lin_oof[k_lin], gam_oof[k_gam]
        # Pick the boosting length by out-of-fold Brier instead of a fixed count; the
        # curve is smoothed so a single noisy minimum does not set the stopping point.
        curve = np.mean((staged - y) ** 2, axis=1)
        curve = np.convolve(np.pad(curve, 12, mode="edge"), np.ones(25) / 25.0, mode="valid")
        n_iter = int(np.clip(np.argmin(curve[50:]) + 51, 100, _MAX_ITER))
        oof[2] = staged[n_iter - 1]
        steps = np.linspace(0.0, 1.0, 11)
        best, best_w = np.inf, weights
        for a in steps:
            for b in steps:
                for c in steps:
                    if a + b + c > 1.0 + 1e-9:
                        continue
                    w = np.array([a, b, c, max(0.0, 1.0 - a - b - c)])
                    score = np.mean((w @ oof - y) ** 2)
                    if score < best:
                        best, best_w = score, w
        # Shrink toward an equal blend to limit selection noise.
        weights = 0.5 * best_w + 0.5 / 4.0
        # Logit-space stacker recalibrates the blend: averaging probabilities of
        # models that disagree leaves the combined forecast under-confident.
        stack = LogisticRegression(C=1.0, max_iter=1000).fit(_logits(oof), y)
        # Choose how much to trust the stacker over the weighted blend from cross-fitted
        # stacker predictions, so the stacker is never scored on rows it was fit to.
        z = _logits(oof)
        stack_oof = np.zeros(len(y))
        for tr, te in cv.split(z, y):
            stack_oof[te] = LogisticRegression(C=1.0, max_iter=1000).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        blend_oof = weights @ oof
        scores = [np.mean(((1 - a) * blend_oof + a * stack_oof - y) ** 2) for a in steps]
        # Shrink toward the previous even split to limit selection noise.
        alpha = 0.5 * float(steps[int(np.argmin(scores))]) + 0.25
        # Predict with the same fold models whose out-of-fold outputs set the weights,
        # stacker and mix, so those are applied to inputs distributed as they were fit;
        # full-data refits are sharper than the fold models and skew the stacked blend.
        folds_out = [(lk[k_lin], gk[k_gam], gbm, etm) for lk, gk, gbm, etm in fold_models]
        return {"base": base, "lin": True, "folds": folds_out, "n_iter": n_iter,
                "w": weights, "stack": stack, "alpha": alpha}

    lin = _linear(lin_c).fit(f, y)
    gam = _gam(gam_c).fit(g, y)
    gb = _boost_ensemble(f, y, n_iter, cst)
    et = _forest().fit(f, y)
    return {"base": base, "lin": lin, "gam": gam, "gb": gb, "et": et, "w": weights, "stack": stack, "alpha": alpha}


def predict(model, x, feature_names):
    n = len(x)
    if model["lin"] is None:
        return np.full(n, model["base"])
    f = _features(x, feature_names)
    g = _gam_features(x, feature_names)
    if "folds" in model:
        parts = np.mean([_fold_parts(m, f, g, model["n_iter"]) for m in model["folds"]], axis=0)
    else:
        parts = np.vstack([
            model["lin"].predict_proba(f)[:, 1],
            model["gam"].predict_proba(g)[:, 1],
            _boost_predict(model["gb"], f),
            model["et"].predict_proba(f)[:, 1],
        ])
    p = model["w"] @ parts
    if model["stack"] is not None:
        # Mix the stacked and weighted blends with the out-of-fold-chosen share.
        a = model.get("alpha", 0.5)
        p = (1 - a) * p + a * model["stack"].predict_proba(_logits(parts))[:, 1]
    p = np.where(np.isfinite(p), p, model["base"])
    return np.clip(p, 0.0, 1.0)
