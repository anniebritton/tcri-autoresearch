"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated SHIPS-RII style predictors (recent intensity trend, intensification
potential, shear, humidity, ocean heat, inner-core convection) are added to the raw
columns. A regularized logistic regression and a shallow histogram gradient-boosting
model are fitted alongside a compact SHIPS-RII style logistic model; the three are
blended with simplex weights chosen by repeated cross-validated Brier score and shrunk
toward equal weights.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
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
        np.clip(dv, 0, None),
        pot,
        pot * np.exp(-shdc / 20.0),
        shdc,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)),
        _col(x, names, "NSST_h+000") / 10.0,
        _col(x, names, "IRM1_p03") / 10.0,
        _col(x, names, "IRM1_p08"),
        _col(x, names, "D200_h+000"),
        _col(x, names, "EPOS_h+000") / 10.0,
        np.log1p(land),
        land < 50,
        _col(x, names, "init_lat"),
        v0,
        v0 ** 2 / 100.0,
    ]).astype(np.float64)
    out[~np.isfinite(out)] = np.nan
    return out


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


def _make_lrc():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=3000),
    )


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def _simplex(n_models, step=0.05):
    m = int(round(1 / step))
    if n_models == 1:
        return [np.array([1.0])]
    out = []
    for i in range(m + 1):
        for rest in _simplex(n_models - 1, step):
            out.append(np.concatenate([[i * step], rest * (1 - i * step)]))
    return out


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).ravel()
    f = _features(fit_x, feature_names)
    c = _compact(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2 or np.min(np.bincount(y.astype(int))) < 10:
        return {"base": base, "lr": None}

    # Out-of-fold forecasts from two repeats of 5-fold CV to pick blend weights.
    oof = np.zeros((3, len(y)))
    for rep in range(2):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)
        for tr, te in skf.split(f, y):
            oof[0, te] += _make_lr().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1] / 2
            oof[1, te] += _make_lrc().fit(c[tr], y[tr]).predict_proba(c[te])[:, 1] / 2
            oof[2, te] += _make_gb(rep).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1] / 2

    weights = [w for w in _simplex(3) if abs(w.sum() - 1) < 1e-9]
    scores = [_brier(w @ oof, y) for w in weights]
    w = weights[int(np.argmin(scores))]
    # Shrink toward equal weights so the choice is less sensitive to CV noise.
    w = 0.7 * w + 0.3 * np.full(3, 1 / 3)

    lr = _make_lr().fit(f, y)
    lrc = _make_lrc().fit(c, y)
    gbs = [_make_gb(seed).fit(f, y) for seed in range(5)]
    return {"base": base, "lr": lr, "lrc": lrc, "gb": gbs, "w": w}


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
    return np.clip(model["w"] @ p, 0.0, 1.0)
