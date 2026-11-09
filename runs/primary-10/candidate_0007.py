"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated SHIPS-RII style predictors (recent intensity trend, intensification
potential, shear, humidity, ocean heat, inner-core convection) are added to the raw
columns. A CV-tuned logistic regression on all features, a compact SHIPS-RII logistic
model, and strongly regularized boosting are blended with climatology; regularization and
blend weights are chosen by Brier score under storm-blocked (basin, 10-day) group CV, so
autocorrelated cases from one storm cannot leak across folds and reward overfitting.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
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


_COMPACT = [
    "init_intensity_kt", "intensity_12h_before_kt", "VMPI_h+000", "SHDC_h+000",
    "RHMD_h+000", "NOHC_h+000", "IRM1_p05", "IRM1_p09", "D200_h+000", "PENC_h+000",
    "distance_to_land_km", "basin_is_al",
]


def _compact(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    cols = [_col(x, names, n) for n in _COMPACT]
    v0, v12, vmpi, shdc = cols[0], cols[1], cols[2], cols[3] / 10.0
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v12,
        pot,
        np.clip(pot, 0, None) * np.exp(-np.clip(shdc, 0, None) / 20.0),
        np.log1p(np.clip(cols[5], 0, None)),
        np.log1p(np.clip(cols[10], 0, None)),
        (v0 - 65.0) ** 2 / 100.0,
    ])
    out = np.hstack([np.column_stack(cols), extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _make_lr(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=250,
        max_leaf_nodes=8,
        min_samples_leaf=80,
        l2_regularization=5.0,
        max_features=0.5,
        random_state=seed,
    )


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def _groups(x, feature_names):
    """Pseudo-storm blocks (basin and 10-day window), so CV does not leak within storms."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return (basin * 100 + np.floor(doy / 10.0)).astype(int)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).ravel()
    f = _features(fit_x, feature_names)
    c = _compact(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2 or np.min(np.bincount(y.astype(int))) < 10:
        return {"base": base, "lr": None}

    groups = _groups(fit_x, feature_names)
    k = int(min(5, len(np.unique(groups))))
    if k >= 3:
        splits = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
                      .split(f, y, groups))
    else:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(f, y))

    c_full = [0.005, 0.02, 0.05]
    c_small = [0.02, 0.1, 1.0]
    p_lr = np.zeros((len(c_full), len(y)))
    p_cp = np.zeros((len(c_small), len(y)))
    p_gb = np.zeros(len(y))
    for tr, te in splits:
        for i, cc in enumerate(c_full):
            p_lr[i, te] = _make_lr(cc).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        for i, cc in enumerate(c_small):
            p_cp[i, te] = _make_lr(cc).fit(c[tr], y[tr]).predict_proba(c[te])[:, 1]
        p_gb[te] = _make_gb().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
    li = int(np.argmin([_brier(p, y) for p in p_lr]))
    ci = int(np.argmin([_brier(p, y) for p in p_cp]))

    # Simplex search over (full lr, compact lr, boosting, climatology) in steps of 0.1.
    comps = [p_lr[li], p_cp[ci], p_gb, np.full(len(y), base)]
    steps = np.linspace(0, 1, 11)
    best_w, best_s = (1.0, 0.0, 0.0, 0.0), np.inf
    for a in steps:
        for b in steps:
            for g in steps:
                h = 1.0 - a - b - g
                if h < -1e-9:
                    continue
                w = (a, b, g, max(0.0, h))
                s = _brier(sum(wi * pi for wi, pi in zip(w, comps)), y)
                if s < best_s - 1e-12:
                    best_w, best_s = tuple(float(v) for v in w), s

    lr = _make_lr(c_full[li]).fit(f, y)
    cp = _make_lr(c_small[ci]).fit(c, y)
    gbs = [_make_gb(seed).fit(f, y) for seed in range(3)] if best_w[2] > 0 else []
    return {"base": base, "lr": lr, "cp": cp, "gb": gbs, "w": best_w}


def predict(model, x, feature_names):
    if model["lr"] is None:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    wl, wc, wg, wb = model["w"]
    p = wl * model["lr"].predict_proba(f)[:, 1] + wb * model["base"]
    if wc > 0:
        p = p + wc * model["cp"].predict_proba(_compact(x, feature_names))[:, 1]
    if wg > 0 and model["gb"]:
        p = p + wg * np.mean([g.predict_proba(f)[:, 1] for g in model["gb"]], axis=0)
    return np.clip(p, 0.0, 1.0)
