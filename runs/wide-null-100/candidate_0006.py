"""Rapid-intensification probability: LightGBM plus a SHIPS-RII-style logistic model.

Physically motivated predictors (recent intensity change, intensification potential,
shear, moisture, inner-core convection, ocean heat) are added to the raw columns. A
regularised LightGBM model, with its number of rounds chosen by cross-validated early
stopping, is averaged with a CatBoost model (also early-stopped by cross-validation; folds are
grouped by storm tracks reconstructed from basin, day and position, to avoid serial-correlation leakage),
and the tree average is blended with an L2 logistic regression on the compact predictor set.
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
    """Approximate storm identity so cases from one storm stay in one CV fold.

    Cases are linked into tracks: same basin, day of year at most one apart, and centres
    within about 3 degrees (a 6-hourly step). Connected cases form one group. If the linking
    fails or produces an oversized group, fall back to basin plus 4-day window.
    """
    names = list(names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    fallback = (basin * 1000 + np.floor(doy / 4.0)).astype(int)
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    n = len(x)
    ok = np.isfinite(lat) & np.isfinite(lon)
    if n < 2 or ok.mean() < 0.9:
        return fallback

    parent = np.arange(n)

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    day = np.round(doy).astype(int)
    order = np.argsort(day, kind="stable")
    coslat = np.cos(np.deg2rad(np.clip(np.nan_to_num(lat), -80, 80)))
    sorted_day = day[order]
    for k, i in enumerate(order):
        if not ok[i]:
            continue
        hi = np.searchsorted(sorted_day, day[i] + 1, side="right")
        cand = order[k + 1:hi]
        cand = cand[ok[cand] & (basin[cand] == basin[i])]
        if len(cand) == 0:
            continue
        dlat = lat[cand] - lat[i]
        dlon = (lon[cand] - lon[i]) * coslat[i]
        near = cand[dlat * dlat + dlon * dlon <= 9.0]
        ri = find(i)
        for j in near:
            rj = find(j)
            if rj != ri:
                parent[rj] = ri
    groups = np.array([find(i) for i in range(n)])
    _, groups = np.unique(groups, return_inverse=True)
    if np.bincount(groups).max() > 0.1 * n or len(np.unique(groups)) < 10:
        return fallback
    return groups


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

    # Choose boosting rounds by cross-validated early stopping, with folds grouped by
    # approximate storm so serially correlated 6-hourly cases do not leak across folds.
    groups = _storm_groups(np.asarray(fit_x, dtype=np.float64), names)
    n_splits = int(max(2, min(5, min(np.bincount(y)), len(np.unique(groups)))))
    if len(np.unique(groups)) < n_splits:
        groups = np.arange(len(y))
    best, best_cb = [], []
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, va in skf.split(xf, y, groups):
        if y[tr].min() == y[tr].max() or y[va].min() == y[va].max():
            continue
        m = lgb.LGBMClassifier(n_estimators=2000, random_state=0, **_LGB_PARAMS)
        m.fit(xf[tr], y[tr], eval_set=[(xf[va], y[va])], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        best.append(m.best_iteration_ or 200)
        c = CatBoostClassifier(iterations=2000, random_seed=0, **_CB_PARAMS)
        c.fit(xf[tr], y[tr], eval_set=(xf[va], y[va]), early_stopping_rounds=100)
        best_cb.append(c.get_best_iteration() or 300)
    n_rounds = int(max(50, np.mean(best) * 1.1)) if best else 200
    n_cb = int(max(100, np.mean(best_cb) * 1.1)) if best_cb else 300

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

    logit = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )
    logit.fit(xe, y)

    return {"boosters": boosters, "cats": cats, "logit": logit, "w": 0.7}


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
