"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived features (recent intensity change, intensification
potential relative to MPI, shear, inner-core convection) are added to the raw
SHIPS-style predictors. A histogram gradient-boosting classifier (native NaN
handling, early stopping on log loss) is averaged with an L2-regularised logistic
regression on robustly clipped, standardised features. The boosting component is
bagged over several seeds (different early-stopping splits and column subsamples)
to reduce variance. The boosting length and blend weight are chosen by
cross-validation over storm-disjoint groups (basin by calendar window) rather than
a random holdout, which leaks between consecutive forecasts of the same storm; the
final models then train on all rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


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
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhmd = _col(x, names, "RHMD_h+000")
    rhlo = _col(x, names, "RHLO_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    d200 = _col(x, names, "D200_h+000")
    ir1_mean = _col(x, names, "IRM1_p02") / 10.0
    ir3_mean = _col(x, names, "IRM3_p02") / 10.0
    ir3_cold = _col(x, names, "IRM3_p09")
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    with np.errstate(invalid="ignore", divide="ignore"):
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            v6 - v12,
            vmpi - v0,
            v0 / np.where(vmpi > 0, vmpi, np.nan),
            (vmpi - v0) / np.maximum(shdc, 1.0),
            shdc * np.sign(np.nan_to_num(v0 - 64.0)),
            shdc * shrd,
            (rhmd + rhlo) / 2.0,
            np.log1p(np.maximum(ohc, 0.0)),
            ir_cold - ir_sd,
            d200 / np.maximum(shdc, 1.0),
            np.abs(v0 - 55.0),
            ir1_mean - ir3_mean,
            ir_cold - ir3_cold,
            np.log1p(np.clip(land, 0.0, None)),
            np.cos(2.0 * np.pi * (doy - 250.0) / 365.25),
        ])
    return np.column_stack([x, extra])


class Model:
    def __init__(self, gbms, lr, med, lo, hi, mu, sd, w):
        self.gbms = gbms
        self.lr = lr
        self.med = med
        self.lo = lo
        self.hi = hi
        self.mu = mu
        self.sd = sd
        self.w = w

    def linear_input(self, f):
        f = np.where(np.isnan(f), self.med, f)
        f = np.clip(f, self.lo, self.hi)
        return (f - self.mu) / self.sd


def _groups(fit_x, feature_names):
    """Pseudo-storm groups: basin by 8-day calendar window.

    Consecutive forecasts of one storm are strongly correlated, so a random
    holdout leaks and makes early stopping overshoot. Holding out whole
    calendar windows (across all years) keeps each storm on one side.
    """
    names = list(feature_names)
    doy = np.nan_to_num(_col(fit_x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(fit_x, names, "basin_is_al"), nan=0.0)
    return (basin * 100 + np.floor(doy / 8.0)).astype(int)


def _make_gbm(seed, n_iter):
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


def _fit_linear(f, y):
    med = np.nanmedian(f, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    filled = np.where(np.isnan(f), med, f)
    lo = np.percentile(filled, 1, axis=0)
    hi = np.percentile(filled, 99, axis=0)
    clipped = np.clip(filled, lo, hi)
    mu = clipped.mean(axis=0)
    sd = clipped.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    lr = LogisticRegression(C=0.05, max_iter=5000)
    lr.fit((clipped - mu) / sd, y)
    return lr, med, lo, hi, mu, sd


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    f = _features(fit_x, feature_names)
    groups = _groups(fit_x, feature_names)

    # Storm-grouped cross-validation picks the boosting length and blend weight.
    max_iter = 1500
    n_iter, w = 300, 0.6
    n_splits = int(min(5, len(np.unique(groups))))
    if n_splits >= 2 and np.bincount(y, minlength=2).min() >= n_splits:
        oof_lr = np.zeros(len(y))
        sq_sum = np.zeros(max_iter)
        folds = []
        for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(f, y, groups)):
            gbm = _make_gbm(100 + k, max_iter).fit(f[tr], y[tr])
            for i, p in enumerate(gbm.staged_predict_proba(f[te])):
                sq_sum[i] += np.sum((p[:, 1] - y[te]) ** 2)
            folds.append((gbm, te))
            m = Model(None, *_fit_linear(f[tr], y[tr]), 0.0)
            oof_lr[te] = m.lr.predict_proba(m.linear_input(f[te]))[:, 1]
        sq_err = sq_sum / len(y)
        # Smooth the curve and pick the shortest model within a hair of the best.
        smooth = np.convolve(sq_err, np.ones(25) / 25.0, mode="same")
        smooth[:12] = sq_err[:12]
        smooth[-12:] = sq_err[-12:]
        best = smooth[50:].min()
        n_iter = int(50 + np.argmax(smooth[50:] <= best * 1.0005)) + 1
        oof_gbm = np.zeros(len(y))
        for gbm, te in folds:
            for i, p in enumerate(gbm.staged_predict_proba(f[te])):
                if i == n_iter - 1:
                    oof_gbm[te] = p[:, 1]
                    break
        grid = np.linspace(0.0, 1.0, 21)
        scores = [np.mean((g * oof_gbm + (1.0 - g) * oof_lr - y) ** 2) for g in grid]
        w = float(grid[int(np.argmin(scores))])
        # Shrink towards the proven 0.6 blend to limit selection noise.
        w = 0.5 * w + 0.5 * 0.6

    gbms = [_make_gbm(seed, n_iter).fit(f, y) for seed in range(7)]
    lr, med, lo, hi, mu, sd = _fit_linear(f, y)
    return Model(gbms, lr, med, lo, hi, mu, sd, w)


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbms], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    p = model.w * p_gbm + (1.0 - model.w) * p_lr
    return np.clip(np.nan_to_num(p, nan=0.1), 0.0, 1.0)
