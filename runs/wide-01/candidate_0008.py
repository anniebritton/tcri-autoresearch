"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived predictors (recent intensity change, MPI deficit, shear,
ocean heat, inner-core convection) are appended to the raw columns. A regularised
gradient-boosting model, a CatBoost model and an extra-trees LightGBM model (all with native NaN handling) are averaged with a median-imputed,
standardised logistic regression on a compact SHIPS-RII-style predictor set, which
keeps probabilities well calibrated for the Brier score. A spline-based additive
logistic model (GAM-like) on the same derived predictors adds smooth nonlinear effects. Blend weights and a Platt
recalibration are learned from 5-fold out-of-fold predictions on the fit data; the
CatBoost and LightGBM boosting lengths are set by early stopping inside those folds and
the logistic/spline regularisation strengths by inner cross-validated Brier score.
"""

from __future__ import annotations

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import SplineTransformer
from sklearn.model_selection import StratifiedKFold


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _derived(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    mpi = _col(x, names, "VMPI_h+000")
    shr = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    ir_mean = _col(x, names, "IRM1_p16") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p16") / 10.0
    d200 = _col(x, names, "D200_h+000")
    t200 = _col(x, names, "T200_h+000") / 10.0
    pw = _col(x, names, "PW08_h+000")
    land = _col(x, names, "distance_to_land_km")
    ir_sd_core = _col(x, names, "IRM1_p03") / 10.0
    ir_cold60 = _col(x, names, "IRM1_p11")
    ir_eye = _col(x, names, "IRM1_p13") / 10.0
    ir_min = _col(x, names, "IRM1_p15") / 10.0
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    twac = _col(x, names, "TWAC_h+000") / 10.0
    penc = _col(x, names, "PENC_h+000") / 10.0
    penv = _col(x, names, "PENV_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    divc = _col(x, names, "DIVC_h+000")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")
    rhhi = _col(x, names, "RHHI_h+000")
    vmfx = _col(x, names, "VMFX_h+000")
    feats = np.column_stack([
        v0,
        v0 - v12,
        v0 - v6,
        mpi - v0,
        (mpi - v0) / np.maximum(mpi, 1.0),
        shr,
        shrd,
        np.log1p(np.clip(shr, 0, None)),
        rhlo,
        rhmd,
        ohc,
        sst,
        ir_sd,
        ir_cold,
        ir_cold - ir_cold3,
        ir_mean,
        ir_mean - ir_mean3,
        d200,
        t200,
        pw,
        np.log1p(np.clip(land, 0, None)),
        shr * (mpi - v0),
        (v0 - v6) - (v6 - v12),
        ir_sd_core,
        ir_cold60,
        ir_eye - ir_min,
        shgc,
        twac,
        penv - penc,
        epos,
        divc,
        np.abs(lat),
        ohc * (mpi - v0) / np.maximum(mpi, 1.0),
        rhmd / (1.0 + np.clip(shr, 0, None)),
        np.sin(2.0 * np.pi * doy / 365.25),
        np.cos(2.0 * np.pi * doy / 365.25),
        rhhi,
        vmfx,
        (v0 - v12) * (mpi - v0) / np.maximum(mpi, 1.0),
    ])
    return feats


def _full(x, names):
    x = np.asarray(x, dtype=np.float64)
    return np.hstack([x, _derived(x, names)])


def _fit_gbm(xf, y, seed):
    g = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=600,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        scoring="loss",
        random_state=seed,
    )
    return g.fit(xf, y)


def _inner_split(y, seed):
    tr, va = next(StratifiedKFold(n_splits=6, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    return tr, va


def _fit_cat(xf, y, seed, iters=700, early=False):
    c = CatBoostClassifier(
        iterations=iters,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=6.0,
        rsm=0.5,
        loss_function="Logloss",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    if early:
        tr, va = _inner_split(y, seed)
        c.fit(xf[tr], y[tr], eval_set=(xf[va], y[va]), early_stopping_rounds=100)
        return c, max(int(c.get_best_iteration()) + 1, 50)
    return c.fit(xf, y)


def _fit_lgb(xf, y, seed, iters=500, early=False):
    m = LGBMClassifier(
        n_estimators=iters,
        learning_rate=0.02,
        num_leaves=12,
        min_child_samples=40,
        reg_lambda=5.0,
        colsample_bytree=0.5,
        subsample=0.8,
        subsample_freq=1,
        extra_trees=True,
        random_state=seed,
        n_jobs=2,
        verbose=-1,
    )
    if early:
        tr, va = _inner_split(y, seed)
        m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])], eval_metric="binary_logloss",
              callbacks=[early_stopping(100, verbose=False)])
        return m, max(int(m.best_iteration_ or iters), 50)
    return m.fit(xf, y)


_CS = np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1.0])


def _fit_logit(z, y, default_c, tune):
    """L2 logistic regression; when tuning, C is picked by inner 4-fold CV on Brier score."""
    if tune:
        lr = LogisticRegressionCV(Cs=_CS, cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=1),
                                  scoring="neg_brier_score", max_iter=4000)
        lr.fit(z, y)
        return lr
    lr = LogisticRegression(C=default_c, max_iter=4000)
    return lr.fit(z, y)


def _fit_lr(x, y, names, tune=True):
    xd = _derived(np.asarray(x, dtype=np.float64), names)
    med = np.nanmedian(xd, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    xd = np.where(np.isfinite(xd), xd, med)
    mu = xd.mean(axis=0)
    sd = xd.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    z = np.clip((xd - mu) / sd, -5, 5)
    lr = _fit_logit(z, y, 0.3, tune)
    return {"lr": lr, "med": med, "mu": mu, "sd": sd}


def _pred_lr(m, x, names):
    xd = _derived(np.asarray(x, dtype=np.float64), names)
    xd = np.where(np.isfinite(xd), xd, m["med"])
    z = np.clip((xd - m["mu"]) / m["sd"], -5, 5)
    return m["lr"].predict_proba(z)[:, 1]


def _fit_gam(x, y, names):
    """Additive logistic model: cubic splines on each standardised derived predictor."""
    m = _fit_lr(x, y, names, tune=False)
    xd = _derived(np.asarray(x, dtype=np.float64), names)
    xd = np.where(np.isfinite(xd), xd, m["med"])
    z = np.clip((xd - m["mu"]) / m["sd"], -3, 3)
    st = SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="constant")
    b = st.fit_transform(z)
    bmu = b.mean(axis=0)
    bsd = b.std(axis=0)
    bsd = np.where(bsd > 1e-9, bsd, 1.0)
    lr = _fit_logit((b - bmu) / bsd, y, 0.03, True)
    return {"med": m["med"], "mu": m["mu"], "sd": m["sd"], "st": st, "bmu": bmu, "bsd": bsd, "lr": lr}


def _pred_gam(m, x, names):
    xd = _derived(np.asarray(x, dtype=np.float64), names)
    xd = np.where(np.isfinite(xd), xd, m["med"])
    z = np.clip((xd - m["mu"]) / m["sd"], -3, 3)
    b = (m["st"].transform(z) - m["bmu"]) / m["bsd"]
    return m["lr"].predict_proba(b)[:, 1]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


_PRIOR_W = np.array([0.25, 0.25, 0.2, 0.15, 0.15])


def _combine(P, w, a, b):
    return 1.0 / (1.0 + np.exp(-(a * _logit(P @ w) + b)))


def _stack(P, y):
    """Fit simplex blend weights plus a Platt recalibration on out-of-fold predictions,
    minimising Brier with a shrinkage penalty toward the prior blend."""
    def unpack(t):
        k = len(_PRIOR_W)
        e = np.exp(t[:k] - t[:k].max())
        return e / e.sum(), t[k], t[k + 1]

    def loss(t):
        w, a, b = unpack(t)
        q = _combine(P, w, a, b)
        return np.mean((q - y) ** 2) + 1e-3 * (np.sum((w - _PRIOR_W) ** 2) + (a - 1.0) ** 2 + 0.1 * b ** 2)

    t0 = np.concatenate([np.log(_PRIOR_W), [1.0, 0.0]])
    res = minimize(loss, t0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-9})
    w, a, b = unpack(res.x)
    base = np.mean((P @ _PRIOR_W - y) ** 2)
    if not np.isfinite(res.fun) or np.mean((_combine(P, w, a, b) - y) ** 2) > base:
        return _PRIOR_W.copy(), 1.0, 0.0
    return w, float(np.clip(a, 0.7, 1.5)), float(np.clip(b, -0.5, 0.5))


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    fit_x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    xf = _full(fit_x, names)

    oof = np.zeros((len(y), len(_PRIOR_W)))
    cat_its, lgb_its = [], []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(skf.split(xf, y)):
        oof[te, 0] = _fit_gbm(xf[tr], y[tr], 100 + k).predict_proba(xf[te])[:, 1]
        cm, ci = _fit_cat(xf[tr], y[tr], 100 + k, iters=2500, early=True)
        oof[te, 1] = cm.predict_proba(xf[te])[:, 1]
        cat_its.append(ci)
        lm, li = _fit_lgb(xf[tr], y[tr], 100 + k, iters=2500, early=True)
        oof[te, 2] = lm.predict_proba(xf[te])[:, 1]
        lgb_its.append(li)
        oof[te, 3] = _pred_lr(_fit_lr(fit_x[tr], y[tr], names), fit_x[te], names)
        oof[te, 4] = _pred_gam(_fit_gam(fit_x[tr], y[tr], names), fit_x[te], names)
    w, a, b = _stack(oof, y.astype(np.float64))

    gbms = [_fit_gbm(xf, y, s) for s in range(3)]
    # Full-data boosting length: median early-stopped length, scaled up for the larger sample.
    cat_n = int(np.median(cat_its) * 1.2)
    lgb_n = int(np.median(lgb_its) * 1.2)
    cats = [_fit_cat(xf, y, s, iters=cat_n) for s in range(2)]
    lgbs = [_fit_lgb(xf, y, s, iters=lgb_n) for s in range(3)]
    lrm = _fit_lr(fit_x, y, names)
    gam = _fit_gam(fit_x, y, names)
    return {"names": names, "gbms": gbms, "cats": cats, "lgbs": lgbs, "lrm": lrm, "gam": gam, "w": w, "a": a, "b": b}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    xf = _full(x, names)
    P = np.column_stack([
        np.mean([g.predict_proba(xf)[:, 1] for g in model["gbms"]], axis=0),
        np.mean([c.predict_proba(xf)[:, 1] for c in model["cats"]], axis=0),
        np.mean([m.predict_proba(xf)[:, 1] for m in model["lgbs"]], axis=0),
        _pred_lr(model["lrm"], x, names),
        _pred_gam(model["gam"], x, names),
    ])
    p = _combine(P, model["w"], model["a"], model["b"])
    return np.clip(p, 0.0, 1.0)
