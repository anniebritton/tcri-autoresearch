"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated SHIPS-RII style predictors (recent intensity trend, intensification
potential, shear, humidity, ocean heat, inner-core convection) are added to the raw
columns. A regularized logistic regression and a shallow histogram gradient-boosting
model are tuned with storm-grouped cross-validation (LR penalty, boosting rounds), and
their out-of-fold forecasts are stacked on the logit scale (or linearly blended if that
scores better) to recalibrate the combined probability.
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
    irsd_in = _col(x, names, "IRM1_p03") / 10.0
    pw = _col(x, names, "PW01_h+000") / 10.0
    shgc = _col(x, names, "SHGC_h+000") / 10.0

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
        irsd_in,
        pw,
        shgc,
        (v0 - v12) * np.clip(pot, 0, None) / 100.0,
        np.isnan(x).sum(axis=1).astype(np.float64),
    ])
    out = np.hstack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _make_lr(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_gb(seed=0, n_iter=600):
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


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _groups(x, feature_names):
    """Pseudo-storm groups (basin by week of year) so CV rows from one storm stay together."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return basin * 1000 + np.floor(doy / 7.0)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).ravel()
    f = _features(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2 or np.min(np.bincount(y.astype(int))) < 10:
        return {"base": base, "lr": None, "gb": None, "stack": None}

    groups = _groups(np.asarray(fit_x, dtype=np.float64), feature_names)
    k = 5
    if len(np.unique(groups)) >= k:
        splits = list(GroupKFold(n_splits=k).split(f, y, groups))
    else:
        splits = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=0).split(f, y))

    cs = [0.01, 0.03, 0.1, 0.3]
    max_iter = 600
    p_lr = np.zeros((len(cs), len(y)))
    p_gb = np.zeros((max_iter, len(y)))
    for tr, te in splits:
        for j, c in enumerate(cs):
            p_lr[j, te] = _make_lr(c).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        g = _make_gb(0, max_iter).fit(f[tr], y[tr])
        for it, pp in enumerate(g.staged_predict_proba(f[te])):
            p_gb[it, te] = pp[:, 1]

    j_best = int(np.argmin([_brier(p, y) for p in p_lr]))
    gb_scores = np.mean((p_gb - y) ** 2, axis=1)
    n_best = int(np.argmin(gb_scores)) + 1
    n_best = max(50, min(max_iter, int(round(n_best * 1.1))))

    # Stack the two out-of-fold forecasts on the logit scale; this blends and recalibrates.
    z = np.column_stack([_logit(p_lr[j_best]), _logit(p_gb[n_best - 1])])
    stack = LogisticRegression(C=1.0, max_iter=1000).fit(z, y)
    s_stack = _brier(stack.predict_proba(z)[:, 1], y)
    best_w, best_s = 0.5, np.inf
    for w in np.linspace(0, 1, 21):
        s_w = _brier(w * p_gb[n_best - 1] + (1 - w) * p_lr[j_best], y)
        if s_w < best_s:
            best_w, best_s = float(w), s_w
    use_stack = s_stack < best_s

    lr = _make_lr(cs[j_best]).fit(f, y)
    gbs = [_make_gb(seed, n_best).fit(f, y) for seed in range(5)]
    return {"base": base, "lr": lr, "gb": gbs, "w": best_w,
            "stack": stack if use_stack else None}


def predict(model, x, feature_names):
    if model["lr"] is None:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    pl = model["lr"].predict_proba(f)[:, 1]
    pg = np.mean([g.predict_proba(f)[:, 1] for g in model["gb"]], axis=0)
    if model["stack"] is not None:
        p = model["stack"].predict_proba(np.column_stack([_logit(pl), _logit(pg)]))[:, 1]
    else:
        w = model["w"]
        p = w * pg + (1 - w) * pl
    return np.clip(p, 0.0, 1.0)
