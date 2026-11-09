"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated SHIPS-RII style predictors (recent intensity trend, intensification
potential, shear, humidity, ocean heat, inner-core convection) are added to the raw
columns. A regularized logistic regression and a shallow histogram gradient-boosting
model are fitted, together with a generalized additive logistic model (cubic splines
on a compact set of SHIPS-RII predictors) that captures the non-monotone, saturating
responses (e.g. RI peaking at mid-range intensity, shear and humidity thresholds) that
the linear model cannot. Blend weights over the three models are chosen on the simplex
by cross-validated Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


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
    """Compact SHIPS-RII style predictors for the additive spline model."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    dv12 = np.where(np.isnan(v12), 2.0 * (v0 - v6), v0 - v12)
    pot = _col(x, names, "VMPI_h+000") - v0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    out = np.column_stack([
        v0,
        dv12,
        pot,
        shdc,
        _col(x, names, "SHRS_h+000") / 10.0,
        _col(x, names, "RHMD_h+000"),
        _col(x, names, "RHLO_h+000"),
        np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)),
        _col(x, names, "IRM1_p05") / 10.0,
        _col(x, names, "IRM1_p09"),
        _col(x, names, "IRM1_p16") / 10.0,
        _col(x, names, "D200_h+000"),
        _col(x, names, "PW01_h+000") / 10.0,
        _col(x, names, "TWXC_h+000") / 10.0,
        _col(x, names, "EPOS_h+000") / 10.0,
        np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
        _col(x, names, "init_lat"),
        _col(x, names, "basin_is_al"),
    ])
    out[~np.isfinite(out)] = np.nan
    return out


def _make_gam(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=5000),
    )


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=3000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).ravel()
    f = _features(fit_x, feature_names)
    c = _compact(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2 or np.min(np.bincount(y.astype(int))) < 10:
        return {"base": base, "lr": None}

    c_grid = [0.01, 0.03, 0.1]
    p_lr = np.zeros(len(y))
    p_gb = np.zeros(len(y))
    p_gam = np.zeros((len(c_grid), len(y)))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in skf.split(f, y):
        p_lr[te] = _make_lr().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        p_gb[te] = _make_gb().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        for i, cv in enumerate(c_grid):
            p_gam[i, te] = _make_gam(cv).fit(c[tr], y[tr]).predict_proba(c[te])[:, 1]
    gi = int(np.argmin([_brier(p, y) for p in p_gam]))

    # Simplex search over blend weights (lr, gb, gam) in steps of 0.05.
    best_w, best_s = (1.0, 0.0, 0.0), np.inf
    steps = np.linspace(0, 1, 21)
    for a in steps:
        for b in steps:
            if a + b > 1 + 1e-9:
                continue
            g = max(0.0, 1.0 - a - b)
            s = _brier(a * p_lr + b * p_gb + g * p_gam[gi], y)
            if s < best_s:
                best_w, best_s = (float(a), float(b), float(g)), s

    lr = _make_lr().fit(f, y)
    gbs = [_make_gb(seed).fit(f, y) for seed in range(3)] if best_w[1] > 0 else []
    gam = _make_gam(c_grid[gi]).fit(c, y) if best_w[2] > 0 else None
    return {"base": base, "lr": lr, "gb": gbs, "gam": gam, "w": best_w}


def predict(model, x, feature_names):
    if model["lr"] is None:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    wl, wg, wa = model["w"]
    p = wl * model["lr"].predict_proba(f)[:, 1]
    if wg > 0 and model["gb"]:
        p = p + wg * np.mean([g.predict_proba(f)[:, 1] for g in model["gb"]], axis=0)
    if wa > 0 and model["gam"] is not None:
        p = p + wa * model["gam"].predict_proba(_compact(x, feature_names))[:, 1]
    return np.clip(p, 0.0, 1.0)
