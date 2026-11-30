"""Rapid-intensification probability: LightGBM plus a SHIPS-RII-style logistic model.

Physically motivated predictors (recent intensity change, intensification potential,
shear, moisture, inner-core convection, ocean heat) are added to the raw columns. A
regularised LightGBM model, with its number of rounds chosen by cross-validated early
stopping, is averaged with a CatBoost model (also early-stopped by cross-validation; folds are
grouped by approximate storm, from basin and 4-day window, to avoid serial-correlation leakage),
and the tree average is blended with an L2 logistic regression on the compact predictor set,
with the blend weight chosen from storm-grouped out-of-fold Brier and shrunk toward 0.7.
The storm-grouped cross-validation is repeated with two shuffles, and all early-stopped
fold models are kept and averaged with the full-data seed ensembles as a bagging-style
variance reduction.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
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


def _storm_groups(x, names):
    """Approximate storm identity so cases from one storm stay in one CV fold."""
    names = list(names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return (basin * 1000 + np.floor(doy / 4.0)).astype(int)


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


def _make_logit():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=np.float64).ravel().astype(int)
    xf = _full(np.asarray(fit_x, dtype=np.float64), names)
    xe = _engineered(np.asarray(fit_x, dtype=np.float64), names)

    if y.min() == y.max():
        return {"const": float(y.mean())}

    # Choose boosting rounds by cross-validated early stopping, with folds grouped by
    # approximate storm so serially correlated 6-hourly cases do not leak across folds.
    groups = _storm_groups(np.asarray(fit_x, dtype=np.float64), names)
    n_splits = int(max(2, min(5, min(np.bincount(y)), len(np.unique(groups)))))
    if len(np.unique(groups)) < n_splits:
        groups = np.arange(len(y))
    best, best_cb = [], []
    fold_lgb, fold_cb = [], []
    oof_gbm_sum = np.zeros(len(y))
    oof_lr_sum = np.zeros(len(y))
    oof_n = np.zeros(len(y))
    # Two repeats with different storm-to-fold assignments: more fold models to bag
    # and a less noisy estimate of the round counts and out-of-fold blend weight.
    for rep in range(2):
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        for tr, va in skf.split(xf, y, groups):
            if y[tr].min() == y[tr].max() or y[va].min() == y[va].max():
                continue
            m = lgb.LGBMClassifier(n_estimators=2000, random_state=rep, **_LGB_PARAMS)
            m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            best.append(m.best_iteration_ or 200)
            c = CatBoostClassifier(iterations=2000, random_seed=rep, **_CB_PARAMS)
            c.fit(xf[tr], y[tr], eval_set=(xf[va], y[va]), early_stopping_rounds=100)
            best_cb.append(c.get_best_iteration() or 300)
            fold_lgb.append(m)
            fold_cb.append(c)
            oof_gbm_sum[va] += 0.5 * m.predict_proba(xf[va])[:, 1] + 0.5 * c.predict_proba(xf[va])[:, 1]
            lr = _make_logit()
            lr.fit(xe[tr], y[tr])
            oof_lr_sum[va] += lr.predict_proba(xe[va])[:, 1]
            oof_n[va] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        oof_gbm = np.where(oof_n > 0, oof_gbm_sum / oof_n, np.nan)
        oof_lr = np.where(oof_n > 0, oof_lr_sum / oof_n, np.nan)
    n_rounds = int(max(50, np.mean(best) * 1.1)) if best else 200
    n_cb = int(max(100, np.mean(best_cb) * 1.1)) if best_cb else 300

    boosters = []
    for seed in range(3):
        m = lgb.LGBMClassifier(n_estimators=n_rounds, random_state=seed, **_LGB_PARAMS)
        m.fit(xf, y)
        boosters.append(m)
    # Storm-grouped fold models from both repeats (each on ~80% of storms) add bagging-style diversity.
    boosters.extend(fold_lgb)

    cats = []
    for seed in range(2):
        c = CatBoostClassifier(iterations=n_cb, random_seed=seed, **_CB_PARAMS)
        c.fit(xf, y)
        cats.append(c)
    cats.extend(fold_cb)

    logit = _make_logit()
    logit.fit(xe, y)

    # Blend weight from storm-grouped out-of-fold Brier, shrunk toward the prior 0.7.
    w = 0.7
    ok = np.isfinite(oof_gbm) & np.isfinite(oof_lr)
    if ok.sum() >= 50:
        grid = np.linspace(0.3, 1.0, 15)
        briers = [np.mean((g * oof_gbm[ok] + (1 - g) * oof_lr[ok] - y[ok]) ** 2) for g in grid]
        w = 0.5 * 0.7 + 0.5 * float(grid[int(np.argmin(briers))])

    return {"boosters": boosters, "cats": cats, "logit": logit, "w": w}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    names = list(feature_names)
    xf = _full(x, names)
    xe = _engineered(x, names)
    p_lgb = np.mean([b.predict_proba(xf)[:, 1] for b in model["boosters"]], axis=0)
    p_cb = np.mean([c.predict_proba(xf)[:, 1] for c in model["cats"]], axis=0)
    p_gbm = 0.5 * p_lgb + 0.5 * p_cb
    p_lr = model["logit"].predict_proba(xe)[:, 1]
    p = model["w"] * p_gbm + (1.0 - model["w"]) * p_lr
    return np.clip(p, 0.0, 1.0)
