"""Rapid-intensification probability: blend of a regularized LightGBM and a
logistic regression on SHIPS-RII-style physical predictors.

Engineered predictors follow the operational RII: recent intensity change,
potential intensity gap, deep shear, low-level humidity, ocean heat content,
upper divergence, and IR convective structure. Boosting rounds are chosen by
stratified cross-validation inside `fit`, then a final model is refit.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def _col(x, names, name):
    idx = {n: i for i, n in enumerate(names)}
    if name in idx:
        return x[:, idx[name]].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineer(x, names):
    c = lambda n: _col(x, names, n)
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    extra = {
        "dv12": v0 - v12,
        "dv6": v0 - v6,
        "pot": vmpi - v0,
        "pot_ratio": v0 / np.where(vmpi > 1, vmpi, np.nan),
        "shdc": c("SHDC_h+000") / 10.0,
        "shrd": c("SHRD_h+000") / 10.0,
        "rhlo": c("RHLO_h+000"),
        "rhmd": c("RHMD_h+000"),
        "ohc": c("NOHC_h+000"),
        "d200": c("D200_h+000"),
        "ir_sd": c("IRM1_p03") / 10.0,
        "ir_cold": c("IRM1_p09"),
        "ir_cold3": c("IRM3_p09"),
        "ir_trend": c("IRM1_p09") - c("IRM3_p09"),
        "ir_mean": c("IRM1_p02") / 10.0,
        "sst": c("NSST_h+000") / 10.0,
        "land": c("distance_to_land_km"),
        "lat": c("init_lat"),
        "v0": v0,
    }
    keys = list(extra)
    eng = np.column_stack([extra[k] for k in keys])
    return eng, keys


def _full(x, names):
    eng, _ = _engineer(x, names)
    return np.hstack([np.asarray(x, dtype=np.float64), eng])


_LIN_KEYS = ["dv12", "pot", "shdc", "rhlo", "ohc", "d200", "ir_sd",
             "ir_cold", "ir_trend", "land", "v0", "sst", "lat"]

_LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=12,
    max_depth=5,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=5.0,
    min_split_gain=0.0,
    verbose=-1,
    n_jobs=4,
)


def _lin_matrix(x, names, stats):
    eng, keys = _engineer(x, names)
    sel = np.column_stack([eng[:, keys.index(k)] for k in _LIN_KEYS])
    med, mu, sd = stats
    sel = np.where(np.isfinite(sel), sel, med)
    sel = np.clip((sel - mu) / sd, -5, 5)
    return sel


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=np.float64).astype(int)
    xf = _full(fit_x, names)

    # Linear part.
    eng, keys = _engineer(fit_x, names)
    sel = np.column_stack([eng[:, keys.index(k)] for k in _LIN_KEYS])
    med = np.nanmedian(sel, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(sel), sel, med)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    stats = (med, mu, sd)
    lr = LogisticRegression(C=0.3, max_iter=2000)
    lr.fit(_lin_matrix(fit_x, names, stats), y)

    # Boosting: choose rounds by CV.
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos // 10)) if n_pos >= 20 else 0
    best_iters = []
    if n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        folds = list(skf.split(xf, y))
        for tr, va in folds:
            m = lgb.LGBMClassifier(n_estimators=3000, random_state=0, **_LGB_PARAMS)
            m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
            best_iters.append(m.best_iteration_ or 100)
    n_rounds = int(np.clip(np.mean(best_iters) * 1.1, 50, 3000)) if best_iters else 200

    # Out-of-fold predictions at the fixed round count (different fold split
    # from the round selection) to learn the blend and recalibrate it.
    stack = None
    if n_splits:
        oof_g = np.zeros(len(y))
        oof_l = np.zeros(len(y))
        skf2 = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)
        for tr, va in skf2.split(xf, y):
            m = lgb.LGBMClassifier(n_estimators=n_rounds, random_state=0, **_LGB_PARAMS)
            m.fit(xf[tr], y[tr])
            oof_g[va] = m.predict_proba(xf[va])[:, 1]
            lr_f = LogisticRegression(C=0.3, max_iter=2000)
            lr_f.fit(_lin_matrix(fit_x[tr], names, stats), y[tr])
            oof_l[va] = lr_f.predict_proba(_lin_matrix(fit_x[va], names, stats))[:, 1]
        z = np.column_stack([_logit(oof_g), _logit(oof_l)])
        st = LogisticRegression(C=1.0, max_iter=2000)
        st.fit(z, y)
        p_st = st.predict_proba(z)[:, 1]
        p_fix = 0.65 * oof_g + 0.35 * oof_l
        # Only use the stacker if it beats the fixed blend out of fold.
        if np.mean((p_st - y) ** 2) < np.mean((p_fix - y) ** 2):
            stack = st

    boosters = []
    for seed in range(5):
        m = lgb.LGBMClassifier(n_estimators=n_rounds, random_state=seed, **_LGB_PARAMS)
        m.fit(xf, y)
        boosters.append(m)

    return {"lr": lr, "stats": stats, "gbm": boosters, "w": 0.65, "stack": stack}


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    p_lin = model["lr"].predict_proba(_lin_matrix(x, names, model["stats"]))[:, 1]
    xf = _full(x, names)
    p_gbm = np.mean([m.predict_proba(xf)[:, 1] for m in model["gbm"]], axis=0)
    if model.get("stack") is not None:
        z = np.column_stack([_logit(p_gbm), _logit(p_lin)])
        p = model["stack"].predict_proba(z)[:, 1]
    else:
        p = model["w"] * p_gbm + (1 - model["w"]) * p_lin
    return np.clip(p, 0.0, 1.0)
