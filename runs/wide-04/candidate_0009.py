"""Rapid-intensification probability: blend of gradient boosting and a SHIPS-RII-style logistic model.

Both models see physically motivated derived predictors (intensity trend, potential
intensity deficit, shear components) alongside the raw columns. The boosted model uses
all columns with native NaN handling; the logistic model uses a compact, imputed and
standardized predictor set that is known to carry most of the RI signal. The boosted
component is a bag of five seeds (different early-stopping splits and feature subsamples)
to reduce variance. The two components are combined by a logistic stacker fit on
five-fold out-of-fold logits, which learns the blend weights and recalibrates jointly.
The folds block cases by basin and 10-day season window so a storm's near-duplicate
consecutive cases do not straddle train and held-out data; the same folds choose the
boosting length, after which the boosted bag is refit on all rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LINEAR_COLS = [
    "init_intensity_kt", "dv12", "dv6", "pot", "pot_sq", "SHDC_h+000", "SHRD_h+000",
    "SHRS_h+000", "RHLO_h+000", "RHMD_h+000", "NOHC_h+000", "DSST_h+000", "VMPI_h+000",
    "D200_h+000", "Z850_h+000", "IRM1_p03", "IRM1_p09", "IRM1_p11", "IRM1_p02",
    "IRM1_p16", "EPOS_h+000", "TWXC_h+000", "PW01_h+000", "PW19_h+000", "G200_h+000",
    "init_lat", "basin_is_al", "land_log", "vmax_sq",
]


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    u = _col(x, names, "U20C_h+000")
    v = _col(x, names, "V20C_h+000")
    land = _col(x, names, "distance_to_land_km")
    ir_mean = _col(x, names, "IRM1_p02")
    ir_mean3 = _col(x, names, "IRM3_p02")
    extra = {
        "dv12": v0 - v12,
        "dv6": v0 - v6,
        "pot": vmpi - v0,
        "pot_sq": (vmpi - v0) ** 2 / 100.0,
        "vmax_sq": v0 ** 2 / 100.0,
        "land_log": np.log1p(np.clip(land, 0, None)),
        "shear_uv": np.hypot(u, v),
        "ir_trend": ir_mean - ir_mean3,
        "shear_x_pot": _col(x, names, "SHDC_h+000") * (vmpi - v0) / 1000.0,
    }
    full_names = names + list(extra)
    full = np.column_stack([x] + [extra[k] for k in extra])
    return full, full_names


class Model:
    def __init__(self, gbm, lin, lin_idx, base, stack=None):
        self.gbm = gbm
        self.lin = lin
        self.lin_idx = lin_idx
        self.base = base
        self.stack = stack


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _make_gbm(seed, n_iter=600):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_lin():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def _folds(full, full_names, y, n_splits=5):
    """Storm-aware folds: 10-day blocks of the season (per basin) dealt round-robin to folds.

    Consecutive 6-hourly cases of one storm are nearly duplicates, so random splits leak
    a storm into both sides and make early stopping and the stacker overtrust the trees.
    Blocking by day of year keeps almost every storm inside one fold.
    """
    doy = _col(full, full_names, "day_of_year")
    basin = np.nan_to_num(_col(full, full_names, "basin_is_al"), nan=0.0)
    if np.isfinite(doy).mean() > 0.95:
        block = np.floor(np.nan_to_num(doy, nan=180.0) / 10.0) + 100.0 * basin
        ids = np.unique(block)
        if len(ids) >= 3 * n_splits:
            fold_of = {b: i % n_splits for i, b in enumerate(ids)}
            f = np.array([fold_of[b] for b in block])
            splits = [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n_splits)]
            if all(y[te].sum() >= 3 and y[tr].sum() >= 10 for tr, te in splits):
                return splits
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    return list(skf.split(full, y))


def _fit_cv(full, full_names, y, lin_idx):
    """Grouped CV: picks the boosting length and builds out-of-fold logits for the stacker."""
    splits = _folds(full, full_names, y)
    max_iter = 600
    gbm_oof = np.zeros((max_iter, len(y)))
    for k, (tr, te) in enumerate(splits):
        for s in range(2):
            m = _make_gbm(100 + 10 * k + s, max_iter).fit(full[tr], y[tr])
            last = None
            for i, pr in enumerate(m.staged_predict_proba(full[te])):
                last = pr[:, 1]
                gbm_oof[i, te] += last / 2.0
            for i in range(m.n_iter_, max_iter):
                gbm_oof[i, te] += last / 2.0
    brier = ((gbm_oof - y[None, :]) ** 2).mean(axis=1)
    n_best = int(np.argmin(brier)) + 1
    n_iter = max(30, int(round(n_best * 1.1)))
    oof = np.zeros((len(y), 2))
    oof[:, 0] = _logit(gbm_oof[n_best - 1])
    if lin_idx:
        for tr, te in splits:
            oof[te, 1] = _logit(_make_lin().fit(full[tr][:, lin_idx], y[tr])
                                .predict_proba(full[te][:, lin_idx])[:, 1])
    else:
        return n_iter, None
    if int(y.sum()) < 10 or int(len(y) - y.sum()) < 10:
        return n_iter, None
    stack = LogisticRegression(C=1.0, max_iter=1000)
    stack.fit(oof, y)
    w = stack.coef_.ravel()
    if not np.all(np.isfinite(w)) or w.min() < -0.2 or w.sum() < 0.3:
        return n_iter, None
    return n_iter, stack


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
    full, full_names = _features(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2:
        return Model(None, None, [], base)

    lin_idx = [full_names.index(c) for c in LINEAR_COLS if c in full_names]
    xl = full[:, lin_idx]
    lin_idx = [j for i, j in enumerate(lin_idx) if np.isfinite(xl[:, i]).any()]

    n_iter, stack = 300, None
    try:
        n_iter, stack = _fit_cv(full, full_names, y, lin_idx)
    except ValueError:
        stack = None

    gbm = [_make_gbm(seed, n_iter).fit(full, y) for seed in range(5)]
    lin = _make_lin().fit(full[:, lin_idx], y) if lin_idx else None
    return Model(gbm, lin, lin_idx, base, stack)


def predict(model, x, feature_names):
    full, _ = _features(x, feature_names)
    n = len(full)
    if model.gbm is None:
        return np.full(n, model.base)
    p = np.mean([m.predict_proba(full)[:, 1] for m in model.gbm], axis=0)
    if model.lin is not None:
        p_lin = model.lin.predict_proba(full[:, model.lin_idx])[:, 1]
        stack = model.stack
        if stack is not None:
            z = np.column_stack([_logit(p), _logit(p_lin)])
            p = stack.predict_proba(z)[:, 1]
        else:
            p = 0.6 * p + 0.4 * p_lin
    p = np.where(np.isfinite(p), p, model.base)
    return np.clip(p, 0.001, 0.999)
