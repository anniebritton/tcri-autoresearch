"""Rapid-intensification probability: LightGBM plus a SHIPS-RII-style logistic model.

Physically motivated predictors (recent intensity change, intensification potential,
shear, moisture, inner-core convection, ocean heat) are added to the raw columns. A
regularised LightGBM model, with its number of rounds chosen by cross-validated early
stopping, is averaged with a CatBoost model (also early-stopped by cross-validation),
and the components are combined by a logistic stacker fitted on out-of-fold logits, which
both weights the models and recalibrates the combined probability.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineered(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrs = _col(x, names, "SHRS_h+000") / 10.0
    pot = vmpi - v0
    feats = {
        "dv12": v0 - v12,
        "dv6": v0 - v6,
        "pot": pot,
        "pot_ratio": v0 / np.where(vmpi > 0, vmpi, np.nan),
        "shrd": shrd,
        "shdc": shdc,
        "shrs": shrs,
        "shear_x_v": shdc * v0,
        "rhlo": _col(x, names, "RHLO_h+000"),
        "rhmd": _col(x, names, "RHMD_h+000"),
        "d200": _col(x, names, "D200_h+000"),
        "irsd": _col(x, names, "IRM1_p05") / 10.0,
        "irsd_core": _col(x, names, "IRM1_p03") / 10.0,
        "pct50": _col(x, names, "IRM1_p10"),
        "pct30": _col(x, names, "IRM1_p08"),
        "ir_trend": _col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02"),
        "ohc": _col(x, names, "NOHC_h+000"),
        "sst": _col(x, names, "NSST_h+000") / 10.0,
        "epos": _col(x, names, "EPOS_h+000") / 10.0,
        "pw_up": _col(x, names, "PW19_h+000"),
        "land": np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
        "v0": v0,
        "lat": _col(x, names, "init_lat"),
    }
    return np.column_stack(list(feats.values()))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def _full(x, names):
    return np.column_stack([x, _engineered(x, names)])


_LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=15,
    max_depth=5,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=5.0,
    min_split_gain=0.0,
    verbose=-1,
    n_jobs=4,
)


_CB_PARAMS = dict(
    learning_rate=0.03,
    depth=5,
    l2_leaf_reg=5.0,
    rsm=0.5,
    loss_function="Logloss",
    thread_count=4,
    verbose=False,
    allow_writing_files=False,
)


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=np.float64).ravel().astype(int)
    xf = _full(np.asarray(fit_x, dtype=np.float64), names)
    xe = _engineered(np.asarray(fit_x, dtype=np.float64), names)

    if y.min() == y.max():
        return {"const": float(y.mean())}

    # Choose boosting rounds by cross-validated early stopping.
    n_splits = int(min(5, max(2, min(np.bincount(y)))))
    best, best_cb = [], []
    oof = np.zeros((len(y), 3))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, va in skf.split(xf, y):
        m = lgb.LGBMClassifier(n_estimators=2000, random_state=0, **_LGB_PARAMS)
        m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        best.append(m.best_iteration_ or 200)
        oof[va, 0] = m.predict_proba(xf[va])[:, 1]
        c = CatBoostClassifier(iterations=2000, random_seed=0, **_CB_PARAMS)
        c.fit(xf[tr], y[tr], eval_set=(xf[va], y[va]), early_stopping_rounds=100)
        best_cb.append(c.get_best_iteration() or 300)
        oof[va, 1] = c.predict_proba(xf[va])[:, 1]
        lr = _make_lr().fit(xe[tr], y[tr])
        oof[va, 2] = lr.predict_proba(xe[va])[:, 1]
    n_rounds = int(max(50, np.mean(best) * 1.1))
    n_cb = int(max(100, np.mean(best_cb) * 1.1))

    boosters = []
    for seed in range(3):
        m = lgb.LGBMClassifier(n_estimators=n_rounds, random_state=seed, **_LGB_PARAMS)
        m.fit(xf, y)
        boosters.append(m)

    cats = []
    for seed in range(2):
        c = CatBoostClassifier(iterations=n_cb, random_seed=seed, **_CB_PARAMS)
        c.fit(xf, y)
        cats.append(c)

    logit = _make_lr()
    logit.fit(xe, y)

    # Stack on out-of-fold logits: learns component weights and recalibrates the blend.
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(_logit(oof), y)

    return {"boosters": boosters, "cats": cats, "logit": logit, "stacker": stacker}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    names = list(feature_names)
    xf = _full(x, names)
    xe = _engineered(x, names)
    p_lgb = np.mean([b.predict_proba(xf)[:, 1] for b in model["boosters"]], axis=0)
    p_cb = np.mean([c.predict_proba(xf)[:, 1] for c in model["cats"]], axis=0)
    p_lr = model["logit"].predict_proba(xe)[:, 1]
    z = _logit(np.column_stack([p_lgb, p_cb, p_lr]))
    p = model["stacker"].predict_proba(z)[:, 1]
    return np.clip(p, 0.0, 1.0)
