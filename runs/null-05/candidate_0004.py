"""Rapid-intensification probability: blend of bagged gradient boosting and logistic regression.

Physically motivated derived features (recent intensity trend, intensification
potential VMPI minus current intensity, ocean and shear terms) are appended to the
raw SHIPS-style columns. A histogram gradient-boosting classifier (native NaN
handling, early stopping on log-loss) is averaged with an L2 logistic regression
on median-imputed, standardized, clipped features; both are probabilistic models
trained on log-loss. Boosting length, logistic penalty and blend weight are chosen
by 5-fold out-of-fold Brier score on the full fit set, then models are refit on all rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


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
    irsd = _col(x, names, "IRM1_p03") / 10.0
    ir40 = _col(x, names, "IRM1_p09")
    land = _col(x, names, "distance_to_land_km")
    d200 = _col(x, names, "D200_h+000")
    irmin = _col(x, names, "IRM1_p15") / 10.0
    irin = _col(x, names, "IRM1_p16") / 10.0
    doy = _col(x, names, "day_of_year")
    with np.errstate(invalid="ignore", divide="ignore"):
        pot = mpi - v0
        extra = np.column_stack([
            v0 - v6,
            v0 - v12,
            pot,
            pot / np.maximum(mpi, 1.0),
            shdc * 1.0,
            shrd * shdc,
            pot / (1.0 + shdc),
            0.5 * (rhlo + rhmd),
            np.log1p(np.clip(ohc, 0, None)),
            sst,
            irsd,
            ir40,
            np.log1p(np.clip(land, 0, None)),
            v0 * v0 / 100.0,
            d200,
            irin - irmin,
            pot * 0.5 * (rhlo + rhmd) / 100.0,
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(2.0 * np.pi * doy / 365.25),
        ])
    return np.column_stack([x, extra])


class Model:
    def __init__(self, gbm, lr, med, mu, sd, prior):
        self.gbm = gbm
        self.lr = lr
        self.med = med
        self.mu = mu
        self.sd = sd
        self.prior = prior
        self.w = 0.6

    def linear_input(self, f):
        f = np.where(np.isfinite(f), f, self.med)
        return np.clip((f - self.mu) / self.sd, -5.0, 5.0)


def _scaler(f, prior=None):
    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(f), f, med)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return Model(None, None, med, mu, sd, prior)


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


_MAX_ITER = 700
_C_GRID = (0.01, 0.03, 0.1, 0.3)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int).ravel()
    f = _features(fit_x, feature_names)
    f[~np.isfinite(f)] = np.nan
    prior = float(np.mean(y))
    if y.min() == y.max():
        return Model(None, None, None, None, None, prior)

    # Cross-validation on the whole fit set (instead of a noisy 15% early-stopping
    # holdout per model) picks the boosting length, the logistic penalty and the
    # blend weight by out-of-fold Brier score; final models then use all rows.
    n_iter, c_best, w_best = 250, 0.05, 0.6
    n_pos = int(y.sum())
    n_splits = min(5, n_pos, len(y) - n_pos)
    if n_splits >= 2:
        n = len(y)
        stage = np.zeros((_MAX_ITER, n))
        oof_lr = np.zeros((len(_C_GRID), n))
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for k, (tr, te) in enumerate(folds.split(f, y)):
            g = _make_gbm(100 + k, _MAX_ITER).fit(f[tr], y[tr])
            for i, p in enumerate(g.staged_predict_proba(f[te])):
                stage[i, te] = p[:, 1]
            sc = _scaler(f[tr])
            xtr, xte = sc.linear_input(f[tr]), sc.linear_input(f[te])
            for j, c in enumerate(_C_GRID):
                lr_k = LogisticRegression(C=c, max_iter=2000).fit(xtr, y[tr])
                oof_lr[j, te] = lr_k.predict_proba(xte)[:, 1]
        brier_iter = np.mean((stage - y) ** 2, axis=1)
        # Smooth the curve so a lucky dip does not set the length.
        kern = np.ones(21) / 21.0
        smooth = np.convolve(np.pad(brier_iter, 10, mode="edge"), kern, mode="valid")
        best = int(np.argmin(smooth))
        n_iter = max(50, int(round((best + 1) * n / (n - n / n_splits))))
        j_best = int(np.argmin(np.mean((oof_lr - y) ** 2, axis=1)))
        c_best = _C_GRID[j_best]
        p_g, p_l = stage[best], oof_lr[j_best]
        grid = np.linspace(0.0, 1.0, 21)
        scores = [np.mean((w * p_g + (1.0 - w) * p_l - y) ** 2) for w in grid]
        # Shrink the chosen weight toward the previous 60/40 blend.
        w_best = 0.5 * float(grid[int(np.argmin(scores))]) + 0.5 * 0.6

    gbms = [_make_gbm(seed, n_iter).fit(f, y) for seed in range(5)]
    model = _scaler(f, prior)
    model.gbm = gbms
    model.w = w_best
    lr = LogisticRegression(C=c_best, max_iter=2000)
    lr.fit(model.linear_input(f), y)
    model.lr = lr
    return model


def predict(model, x, feature_names):
    n = len(x)
    if model.gbm is None:
        return np.full(n, model.prior)
    f = _features(x, feature_names)
    f[~np.isfinite(f)] = np.nan
    p_gbm = np.mean([g.predict_proba(f)[:, 1] for g in model.gbm], axis=0)
    p_lr = model.lr.predict_proba(model.linear_input(f))[:, 1]
    p = model.w * p_gbm + (1.0 - model.w) * p_lr
    p = np.where(np.isfinite(p), p, model.prior)
    return np.clip(p, 0.0, 1.0)
