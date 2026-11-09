"""Rapid-intensification probability: storm-aware stacked ensemble.

Physically motivated SHIPS-RII style predictors (recent intensity trend, intensification
potential, shear, humidity, ocean heat, inner-core convection) are added to the raw
columns. Consecutive cases from one storm are strongly correlated, so model selection
uses grouped cross-validation with pseudo-storm groups (basin plus 8-day block of the
year) instead of shuffled folds, which otherwise reward overfit models. Candidate
models (a full regularized logistic regression with C picked by grouped CV, a compact
SHIPS-RII style logistic model, and bagged shallow gradient boosting) are combined by a
lightly regularized logistic stacker on their out-of-fold logits, which also
recalibrates the blend.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    irsd = _col(x, names, "IRM1_p05") / 10.0
    ircold = _col(x, names, "IRM1_p09")
    d200 = _col(x, names, "D200_h+000")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")

    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v12,
        v0 - v6,
        pot,
        np.clip(pot, 0, None) * np.exp(-np.clip(shdc, 0, None) / 20.0),
        shdc * np.sin(np.radians(np.clip(np.nan_to_num(lat, nan=15.0), 1, 60))),
        shrd,
        (rhlo + rhmd) / 2.0,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        irsd,
        ircold,
        d200,
        np.log1p(np.clip(land, 0, None)),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        v0 ** 2 / 100.0,
        np.isnan(v12).astype(np.float64),
    ])
    out = np.hstack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _compact(x, feature_names):
    """Small SHIPS-RII style predictor set for a low-variance logistic model."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    dv = np.where(np.isnan(v12), 2.0 * (v0 - v6), v0 - v12)
    pot = np.clip(_col(x, names, "VMPI_h+000") - v0, 0, None)
    shdc = np.clip(_col(x, names, "SHDC_h+000") / 10.0, 0, None)
    land = np.clip(_col(x, names, "distance_to_land_km"), 0, None)
    out = np.column_stack([
        dv,
        pot,
        pot * np.exp(-shdc / 20.0),
        shdc,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)),
        _col(x, names, "IRM1_p05") / 10.0,
        _col(x, names, "IRM1_p09"),
        _col(x, names, "D200_h+000"),
        np.log1p(land),
        _col(x, names, "basin_is_al"),
        v0,
        v0 ** 2 / 100.0,
    ]).astype(np.float64)
    out[~np.isfinite(out)] = np.nan
    return out


def _groups(x, feature_names):
    """Pseudo-storm groups: basin and 8-day block of the year keep a storm's cases together."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return (np.floor(doy / 8.0) * 2 + (basin > 0.5)).astype(int)


def _make_lr(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=250,
        max_leaf_nodes=8,
        min_samples_leaf=60,
        l2_regularization=3.0,
        max_features=0.5,
        random_state=seed,
    )


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _splits(f, y, groups):
    n_groups = len(np.unique(groups))
    if n_groups >= 5:
        return list(GroupKFold(n_splits=5).split(f, y, groups))
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(f, y))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).ravel()
    f = _features(fit_x, feature_names)
    c = _compact(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2 or np.min(np.bincount(y.astype(int))) < 10:
        return {"base": base, "lr": None}

    folds = [(tr, te) for tr, te in _splits(f, y, _groups(fit_x, feature_names))
             if len(np.unique(y[tr])) == 2]
    if len(folds) < 3:
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(f, y))

    c_grid = [0.005, 0.01, 0.02, 0.05, 0.1]
    oof_lr = np.full((len(c_grid), len(y)), base)
    oof = np.full((3, len(y)), base)
    for tr, te in folds:
        for i, cv in enumerate(c_grid):
            oof_lr[i, te] = _make_lr(cv).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        oof[1, te] = _make_lr(0.1).fit(c[tr], y[tr]).predict_proba(c[te])[:, 1]
        oof[2, te] = np.mean([_make_gb(s).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
                              for s in range(2)], axis=0)
    best = int(np.argmin([_brier(p, y) for p in oof_lr]))
    best_c = c_grid[best]
    oof[0] = oof_lr[best]

    # Stack on logits; keep only base models with positive weight so the stacker stays sane.
    z = _logit(oof).T
    stacker = LogisticRegression(C=1.0, max_iter=2000).fit(z, y)
    coef = stacker.coef_.ravel()
    if np.any(coef <= 0):
        keep = coef > 0
        if not np.any(keep):
            keep = np.array([True, False, False])
        stacker = LogisticRegression(C=1.0, max_iter=2000).fit(z[:, keep], y)
    else:
        keep = np.ones(3, dtype=bool)

    # Fall back to the plain best single model if stacking does not beat it out of fold.
    p_stack = stacker.predict_proba(z[:, keep])[:, 1]
    singles = [_brier(oof[i], y) for i in range(3)]
    use_stack = _brier(p_stack, y) <= min(singles)

    lr = _make_lr(best_c).fit(f, y)
    lrc = _make_lr(0.1).fit(c, y)
    gbs = [_make_gb(seed).fit(f, y) for seed in range(5)]
    return {"base": base, "lr": lr, "lrc": lrc, "gb": gbs, "stacker": stacker,
            "keep": keep, "use_stack": use_stack, "single": int(np.argmin(singles))}


def predict(model, x, feature_names):
    if model["lr"] is None:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    c = _compact(x, feature_names)
    p = np.vstack([
        model["lr"].predict_proba(f)[:, 1],
        model["lrc"].predict_proba(c)[:, 1],
        np.mean([g.predict_proba(f)[:, 1] for g in model["gb"]], axis=0),
    ])
    if model["use_stack"]:
        out = model["stacker"].predict_proba(_logit(p).T[:, model["keep"]])[:, 1]
    else:
        out = p[model["single"]]
    return np.clip(out, 0.0, 1.0)
