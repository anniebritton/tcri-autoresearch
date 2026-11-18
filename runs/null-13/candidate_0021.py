"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features (intensification potential, recent intensity trend,
shear, moisture, ocean heat) are added to the raw SHIPS-style predictors. A bagged
histogram gradient-boosting classifier (monotone in shear, moisture, ocean heat
and intensification potential; boosting rounds chosen by storm-grouped CV and then
refitted on all data) and an L2 logistic regression are fitted on
the same features (linear or additive-spline terms and L2 strength chosen by the
same grouped CV), together with an extremely randomized trees forest for
decorrelated errors, and a second, shallower boosted model restricted to a compact
SHIPS-RII-style predictor set. Their probabilities are averaged with weights fitted to
the same grouped out-of-fold predictions and shrunk halfway toward a
0.45/0.2/0.15/0.2 prior.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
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
    irsd = _col(x, names, "IRM1_p03") / 10.0
    ir50 = _col(x, names, "IRM1_p10")
    lat = _col(x, names, "init_lat")
    dland = _col(x, names, "distance_to_land_km")
    ir_mean1 = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    ir_cold1 = _col(x, names, "IRM1_p11")
    ir_cold3 = _col(x, names, "IRM3_p11")
    ir_inner = _col(x, names, "IRM1_p16") / 10.0
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw01 = _col(x, names, "PW01_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = vmpi - v0
        extra = np.column_stack([
            pot,
            pot / np.maximum(vmpi, 1.0),
            v0 - v6,
            v0 - v12,
            shdc * np.log1p(np.maximum(v0, 0.0)),
            shrd * shdc,
            pot * (rhmd / 100.0),
            pot / (1.0 + shdc / 10.0),
            np.log1p(np.maximum(ohc, 0.0)),
            sst - 26.0,
            ir50 * rhlo / 100.0,
            irsd,
            np.abs(lat),
            np.log1p(np.maximum(dland, 0.0)),
            ir_mean1 - ir_mean3,
            ir_cold1 - ir_cold3,
            ir_inner - ir_mean1,
            (v0 - v6) - (v6 - v12),
            np.exp(-(((v0 - 65.0) / 30.0) ** 2)),
            d200 * rhmd / 100.0,
            pw01 * (1.0 - shdc / 40.0),
            epos * rhmd / 100.0,
            pot * np.log1p(np.maximum(ohc, 0.0)) / (1.0 + shdc / 10.0),
        ])
    return np.column_stack([x, extra])


# Physically signed predictors for the boosted trees: +1 means RI probability may only
# rise with the value, -1 only fall. Indices past the raw columns refer to `extra`.
_RAW_SIGNS = {
    "SHDC_h+000": -1,
    "SHRD_h+000": -1,
    "RHMD_h+000": 1,
    "RHLO_h+000": 1,
    "NOHC_h+000": 1,
    "NSST_h+000": 1,
}
_EXTRA_SIGNS = {0: 1, 2: 1, 6: 1, 7: 1, 8: 1, 9: 1, 13: 1, 22: 1}


def _monotonic(feature_names, n_total):
    names = list(feature_names)
    cst = np.zeros(n_total, dtype=int)
    for name, sign in _RAW_SIGNS.items():
        if name in names:
            cst[names.index(name)] = sign
    for k, sign in _EXTRA_SIGNS.items():
        cst[len(names) + k] = sign
    return cst


# Compact SHIPS-RII-style predictor set for a second, heavily regularized boosted
# member: a few strong physical signals, so its errors differ from the full model's.
_COMPACT_RAW = (
    "SHDC_h+000", "SHRD_h+000", "D200_h+000", "RHLO_h+000", "RHMD_h+000",
    "NOHC_h+000", "NSST_h+000", "VMPI_h+000", "init_intensity_kt", "IRM1_p03",
    "IRM1_p10", "IRM1_p11", "IRM1_p16", "TWXC_h+000", "EPOS_h+000", "PW01_h+000",
    "init_lat", "distance_to_land_km", "basin_is_al",
)
_COMPACT_EXTRA = (0, 1, 2, 3, 7, 8, 13, 17, 18, 22)


def _compact_idx(feature_names):
    names = list(feature_names)
    idx = [names.index(n) for n in _COMPACT_RAW if n in names]
    idx += [len(names) + k for k in _COMPACT_EXTRA]
    return np.array(idx, dtype=int)


class _Model:
    def __init__(self, gbms, logit, forest, weights, compact_gbms=(), compact_idx=None):
        self.gbms = gbms
        self.logit = logit
        self.forest = forest
        self.weights = weights
        self.compact_gbms = compact_gbms
        self.compact_idx = compact_idx


def _make_gbm(cst, n_iter, seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        monotonic_cst=cst,
        random_state=seed,
    )


def _make_compact_gbm(cst, n_iter, seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=7,
        min_samples_leaf=60,
        l2_regularization=2.0,
        max_features=0.8,
        early_stopping=False,
        monotonic_cst=cst,
        random_state=seed,
    )


def _storm_groups(x, feature_names):
    """Approximate storm blocks: basin and week of year, so successive 6-hourly cases
    of one cyclone (near-duplicates) stay on the same side of a CV split."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=2.0)
    return (basin * 100 + np.floor(doy / 7.0)).astype(int)


# Logistic member variants compared by grouped out-of-fold Brier score: plain linear
# terms, or an additive spline expansion (cubic B-splines on quantile-ranked values)
# that lets each predictor act nonlinearly, each at several L2 strengths.
_LOGIT_CONFIGS = (
    ("linear", 0.05),
    ("linear", 0.01),
    ("linear", 0.2),
    ("spline", 0.003),
    ("spline", 0.01),
    ("spline", 0.03),
)


def _make_logit(n_features, config=("linear", 0.05)):
    kind, c = config
    if kind == "linear":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=c, max_iter=2000),
        )
    knots = np.repeat(np.linspace(0.0, 1.0, 5)[:, None], n_features, axis=1)
    return make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(n_quantiles=200, output_distribution="uniform"),
        SplineTransformer(degree=3, knots=knots, extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_forest():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


# Prior blend weights: full boosted trees, logistic, extra trees, compact boosted trees.
_PRIOR_WEIGHTS = np.array([0.45, 0.2, 0.15, 0.2])


def _simplex_grid(k, steps):
    if k == 1:
        return [(steps,)]
    return [(i,) + rest for i in range(steps + 1) for rest in _simplex_grid(k - 1, steps - i)]


def _blend_weights(oof, y, shrink=0.5):
    """Simplex weights minimising out-of-fold Brier score, shrunk toward the prior."""
    grid = np.array(_simplex_grid(oof.shape[1], 20), dtype=np.float64) / 20.0
    # Mean squared error as a quadratic form in w, so no n-by-grid matrix is built.
    gram = oof.T @ oof / len(y)
    cross = oof.T @ y / len(y)
    losses = np.einsum("gi,ij,gj->g", grid, gram, grid) - 2.0 * grid @ cross
    best_w = grid[int(np.argmin(losses))]
    if _PRIOR_WEIGHTS @ gram @ _PRIOR_WEIGHTS - 2.0 * _PRIOR_WEIGHTS @ cross <= losses.min():
        best_w = _PRIOR_WEIGHTS
    w = shrink * best_w + (1.0 - shrink) * _PRIOR_WEIGHTS
    return tuple(w / w.sum())


def _best_rounds(staged, y, max_iter):
    best = int(np.argmin(np.sum((staged - y[None, :]) ** 2, axis=1)))
    # Full data is ~25% larger than each training fold, so allow slightly more rounds.
    return best, int(np.clip(round((best + 1) * 1.1), 30, max_iter))


def _cv_select(z, y, groups, cst, cidx, max_iter=900):
    """Boosting rounds and blend weights from grouped out-of-fold Brier score."""
    fallback = (300, 300, tuple(_PRIOR_WEIGHTS), _LOGIT_CONFIGS[0])
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return fallback
    zf = np.where(np.isfinite(z), z, np.nan)
    staged = np.zeros((max_iter, len(y)), dtype=np.float32)
    staged_c = np.zeros((max_iter, len(y)), dtype=np.float32)
    oof_lr = np.zeros((len(_LOGIT_CONFIGS), len(y)))
    oof_et = np.zeros(len(y))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(z, y, groups)):
        if len(np.unique(y[tr])) < 2:
            return fallback
        m = _make_gbm(cst, max_iter, 1000 + k).fit(z[tr], y[tr])
        for i, p in enumerate(m.staged_predict_proba(z[te])):
            staged[i, te] = p[:, 1]
        zc = z[:, cidx]
        mc = _make_compact_gbm(cst[cidx], max_iter, 2000 + k).fit(zc[tr], y[tr])
        for i, p in enumerate(mc.staged_predict_proba(zc[te])):
            staged_c[i, te] = p[:, 1]
        for j, config in enumerate(_LOGIT_CONFIGS):
            lr = _make_logit(z.shape[1], config).fit(zf[tr], y[tr])
            oof_lr[j, te] = lr.predict_proba(zf[te])[:, 1]
        oof_et[te] = _make_forest().fit(zf[tr], y[tr]).predict_proba(zf[te])[:, 1]
    best, n_iter = _best_rounds(staged, y, max_iter)
    best_c, n_iter_c = _best_rounds(staged_c, y, max_iter)
    j = int(np.argmin(np.mean((oof_lr - y[None, :]) ** 2, axis=1)))
    oof = np.column_stack([
        staged[best].astype(np.float64), oof_lr[j], oof_et, staged_c[best_c].astype(np.float64),
    ])
    weights = _blend_weights(oof, y)
    return n_iter, n_iter_c, weights, _LOGIT_CONFIGS[j]


def fit(fit_x, fit_y, feature_names):
    z = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)
    cst = _monotonic(feature_names, z.shape[1])
    cidx = _compact_idx(feature_names)
    n_iter, n_iter_c, weights, logit_config = _cv_select(
        z, y, _storm_groups(fit_x, feature_names), cst, cidx
    )
    gbms = [_make_gbm(cst, n_iter, seed).fit(z, y) for seed in range(10)]
    compact_gbms = [
        _make_compact_gbm(cst[cidx], n_iter_c, 100 + seed).fit(z[:, cidx], y) for seed in range(5)
    ]
    zf = np.where(np.isfinite(z), z, np.nan)
    logit = _make_logit(z.shape[1], logit_config).fit(zf, y)
    forest = _make_forest().fit(zf, y)
    return _Model(gbms, logit, forest, weights, compact_gbms, cidx)


def predict(model, x, feature_names):
    z = _features(x, feature_names)
    p_gbm = np.mean([m.predict_proba(z)[:, 1] for m in model.gbms], axis=0)
    zf = np.where(np.isfinite(z), z, np.nan)
    p_lr = model.logit.predict_proba(zf)[:, 1]
    p_et = model.forest.predict_proba(zf)[:, 1]
    zc = z[:, model.compact_idx]
    p_cg = np.mean([m.predict_proba(zc)[:, 1] for m in model.compact_gbms], axis=0)
    w_gbm, w_lr, w_et, w_cg = model.weights
    p = w_gbm * p_gbm + w_lr * p_lr + w_et * p_et + w_cg * p_cg
    return np.clip(p, 0.0, 1.0)
