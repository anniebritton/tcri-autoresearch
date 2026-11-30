"""Rapid-intensification probability: LightGBM + CatBoost + regularized logistic blend.

Raw SHIPS-style predictors are augmented with physically motivated features from the
SHIPS-RII literature (intensity trend, MPI headroom, shear, moisture, inner-core IR),
then shallow, cross-validated LightGBM and seed-bagged CatBoost models are blended with an L2
logistic regression on standardized, median-imputed inputs, with simplex blend
weights fitted to out-of-fold Brier score and a shrunken Platt recalibration.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def _col(x, names, key):
    if key in names:
        return x[:, names.index(key)]
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "XOHC_h+000"), ohc)
    sst = _col(x, names, "DSST_h+000") / 10.0
    irstd = _col(x, names, "IRM1_p03") / 10.0
    irstd = np.where(np.isnan(irstd), _col(x, names, "IRM3_p03") / 10.0, irstd)
    cold = _col(x, names, "IRM1_p09")
    cold = np.where(np.isnan(cold), _col(x, names, "IRM3_p09"), cold)
    d200 = _col(x, names, "D200_h+000")
    land = _col(x, names, "distance_to_land_km")

    dv12 = v0 - v12
    dv6 = v0 - v6
    pot = vmpi - v0
    extra = np.column_stack([
        dv12,
        dv6,
        pot,
        pot / np.maximum(vmpi, 1.0),
        shdc * shdc,
        shdc / np.maximum(v0, 10.0),
        np.fmax(shrd, shdc),
        0.5 * (rhlo + rhmd),
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        irstd,
        cold,
        d200,
        np.log1p(np.clip(land, 0, None)),
        pot * (rhmd / 100.0) / np.maximum(shdc, 2.0),
        (v0 >= 30) & (v0 <= 100),
    ]).astype(np.float64)
    return np.hstack([x, extra])


class Model:
    def __init__(self):
        self.boosters = []
        self.med = None
        self.mu = None
        self.sd = None
        self.lr = None
        self.cats = []
        self.calib = (0.0, 1.0)
        self.weights = None
        self.const = 0.5


def _gbm_params(seed):
    return dict(
        objective="binary",
        learning_rate=0.02,
        num_leaves=8,
        max_depth=4,
        min_child_samples=30,
        min_sum_hessian_in_leaf=1.0,
        feature_fraction=0.5,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=10.0,
        verbose=-1,
        seed=seed,
        num_threads=4,
    )


def _cat(seed, iters, use_best):
    return CatBoostClassifier(
        iterations=iters,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=5.0,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        use_best_model=use_best,
    )


def _simplex_weights(y, preds):
    k = preds.shape[1]

    def loss(a):
        w = np.exp(a - a.max())
        w = w / w.sum()
        return _brier(y, preds @ w)

    res = minimize(loss, np.zeros(k), method="Nelder-Mead",
                   options=dict(maxiter=2000, xatol=1e-4, fatol=1e-8))
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def _logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _apply_calib(ab, p):
    a, b = ab
    return 1.0 / (1.0 + np.exp(-(a + b * _logit(p))))


def _fit_calib(y, p):
    """Platt-style recalibration of the blend, kept only if it helps out-of-fold Brier."""
    res = minimize(lambda ab: _brier(y, _apply_calib(ab, p)), np.array([0.0, 1.0]),
                   method="Nelder-Mead", options=dict(maxiter=500))
    a, b = res.x
    # Shrink halfway toward identity to guard against overfitting the calibration.
    ab = (0.5 * a, 0.5 * (b - 1.0) + 1.0)
    if _brier(y, _apply_calib(ab, p)) < _brier(y, p):
        return ab
    return (0.0, 1.0)


def _brier(y, p):
    return float(np.mean((p - y) ** 2))


def fit(fit_x, fit_y, feature_names):
    m = Model()
    y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
    m.const = float(np.clip(np.mean(y), 1e-4, 1 - 1e-4))
    f = _features(fit_x, feature_names)
    f = np.where(np.isfinite(f), f, np.nan)

    # Linear model inputs.
    med = np.nanmedian(f, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    m.med = med
    fl = np.where(np.isnan(f), med, f)
    m.mu = fl.mean(axis=0)
    sd = fl.std(axis=0)
    m.sd = np.where(sd > 1e-9, sd, 1.0)
    zl = np.clip((fl - m.mu) / m.sd, -5, 5)

    n_pos = int(y.sum())
    if n_pos < 5 or n_pos > len(y) - 5:
        return m

    n_splits = int(min(5, n_pos, len(y) - n_pos))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    oof = np.zeros((len(y), 3))
    best_iters = []
    cat_iters = []
    for tr, va in skf.split(f, y):
        ds = lgb.Dataset(f[tr], y[tr])
        dv = lgb.Dataset(f[va], y[va], reference=ds)
        b = lgb.train(_gbm_params(0), ds, num_boost_round=2000, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        best_iters.append(max(b.best_iteration, 20))
        oof[va, 0] = b.predict(f[va], num_iteration=b.best_iteration)
        lr = LogisticRegression(C=0.05, max_iter=2000)
        lr.fit(zl[tr], y[tr])
        oof[va, 1] = lr.predict_proba(zl[va])[:, 1]
        c = _cat(0, 1500, True)
        c.fit(f[tr], y[tr], eval_set=(f[va], y[va]), early_stopping_rounds=100)
        cat_iters.append(max(int(c.get_best_iteration() or 0) + 1, 20))
        oof[va, 2] = c.predict_proba(f[va])[:, 1]

    m.weights = _simplex_weights(y, oof)
    m.calib = _fit_calib(y, oof @ m.weights)

    n_iter = int(np.mean(best_iters) * 1.1)
    for seed in range(5):
        ds = lgb.Dataset(f, y)
        m.boosters.append(lgb.train(_gbm_params(seed), ds, num_boost_round=n_iter))
    m.lr = LogisticRegression(C=0.05, max_iter=2000)
    m.lr.fit(zl, y)
    m.cats = []
    for seed in range(5):
        c = _cat(seed, int(np.mean(cat_iters) * 1.1), False)
        c.fit(f, y)
        m.cats.append(c)
    return m


def predict(model, x, feature_names):
    n = len(x)
    if model.lr is None:
        return np.full(n, model.const)
    f = _features(x, feature_names)
    f = np.where(np.isfinite(f), f, np.nan)
    pg = np.mean([b.predict(f) for b in model.boosters], axis=0)
    fl = np.where(np.isnan(f), model.med, f)
    zl = np.clip((fl - model.mu) / model.sd, -5, 5)
    pl = model.lr.predict_proba(zl)[:, 1]
    pc = np.mean([c.predict_proba(f)[:, 1] for c in model.cats], axis=0)
    p = np.column_stack([pg, pl, pc]) @ model.weights
    p = _apply_calib(model.calib, p)
    return np.clip(p, 0.0, 1.0)
