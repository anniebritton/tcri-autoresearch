"""Rapid-intensification probability: LightGBM plus a SHIPS-RII-style logistic model.

Physically motivated predictors (recent intensity change, intensification potential,
shear, moisture, inner-core convection, ocean heat) are added to the raw columns. A
regularised LightGBM model, with its number of rounds chosen by cross-validated early
stopping, is averaged with an L2 logistic regression on the compact predictor set, with the
blend weight set from out-of-fold Brier scores.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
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
        "v0_sq": (v0 - 65.0) ** 2 / 100.0,
        "pot_sq": np.clip(pot, 0, None) ** 2 / 100.0,
        "lat": _col(x, names, "init_lat"),
        "eye_contrast": (_col(x, names, "IRM1_p13") - _col(x, names, "IRM1_p15")) / 10.0,
        "core_tb": _col(x, names, "IRM1_p16") / 10.0,
        "pw_core": _col(x, names, "PW01_h+000") / 10.0,
        "rhhi": _col(x, names, "RHHI_h+000"),
        "sst_anom": (_col(x, names, "NSST_h+000") - _col(x, names, "XNST_h+000")) / 10.0,
        "twxc": _col(x, names, "TWXC_h+000") / 10.0,
        "basin": _col(x, names, "basin_is_al"),
    }
    return np.column_stack(list(feats.values()))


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


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=np.float64).ravel().astype(int)
    xf = _full(np.asarray(fit_x, dtype=np.float64), names)
    xe = _engineered(np.asarray(fit_x, dtype=np.float64), names)

    if y.min() == y.max():
        return {"const": float(y.mean())}

    # Choose boosting rounds by cross-validated early stopping, and collect
    # out-of-fold predictions from both models to set the blend weight.
    n_splits = int(min(5, max(2, min(np.bincount(y)))))
    best = []
    oof_gbm = np.zeros(len(y))
    oof_lr = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, va in skf.split(xf, y):
        m = lgb.LGBMClassifier(n_estimators=2000, random_state=0, **_LGB_PARAMS)
        m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        best.append(m.best_iteration_ or 200)
        oof_gbm[va] = m.predict_proba(xf[va])[:, 1]
        lr = _make_logit()
        lr.fit(xe[tr], y[tr])
        oof_lr[va] = lr.predict_proba(xe[va])[:, 1]
    n_rounds = int(max(50, np.mean(best) * 1.1))

    grid = np.linspace(0.0, 1.0, 21)
    scores = [np.mean((w * oof_gbm + (1 - w) * oof_lr - y) ** 2) for w in grid]
    # Shrink the chosen weight toward the prior default to limit selection noise.
    w = float(0.5 * grid[int(np.argmin(scores))] + 0.5 * 0.7)

    boosters = []
    for seed in range(5):
        m = lgb.LGBMClassifier(n_estimators=n_rounds, random_state=seed, **_LGB_PARAMS)
        m.fit(xf, y)
        boosters.append(m)

    logit = _make_logit()
    logit.fit(xe, y)

    return {"boosters": boosters, "logit": logit, "w": w}


def _make_logit():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    names = list(feature_names)
    xf = _full(x, names)
    xe = _engineered(x, names)
    p_gbm = np.mean([b.predict_proba(xf)[:, 1] for b in model["boosters"]], axis=0)
    p_lr = model["logit"].predict_proba(xe)[:, 1]
    p = model["w"] * p_gbm + (1.0 - model["w"]) * p_lr
    return np.clip(p, 0.0, 1.0)
