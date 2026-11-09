"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated SHIPS-RII style predictors (recent intensity trend, intensification
potential, shear, humidity, ocean heat, inner-core convection) are added to the raw
columns. A regularized logistic regression and a shallow histogram gradient-boosting
model are fitted, and their blend weight is chosen by cross-validated Brier score.
Short-term IR cloud-top trends (1.5 h vs 3 h image), an eye signal, SST and OHC
anomalies, and piecewise intensity terms give the linear model more RI structure.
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

    def _ir_trend(p, scale):
        return (_col(x, names, "IRM1_" + p) - _col(x, names, "IRM3_" + p)) / scale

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
        # Short-term inner-core convective trend (1.5 h vs 3 h image): cooling cloud tops
        # and growing cold coverage often precede rapid intensification.
        _ir_trend("p02", 10.0),
        _ir_trend("p03", 10.0),
        _ir_trend("p09", 1.0),
        _ir_trend("p11", 1.0),
        _ir_trend("p16", 10.0),
        # Eye signal: warm centre relative to the cold eyewall ring.
        (_col(x, names, "IRM1_p13") - _col(x, names, "IRM1_p15")) / 10.0,
        # Ocean anomalies relative to climatology.
        sst - _col(x, names, "XNST_h+000") / 10.0,
        ohc - _col(x, names, "XOHC_h+000"),
        # Relative intensity and piecewise intensity terms (RI favours mid-range storms).
        v0 / np.clip(vmpi, 20, None),
        np.clip(v0 - 35.0, 0, None),
        np.clip(v0 - 65.0, 0, None),
        np.clip(v0 - 100.0, 0, None),
        _col(x, names, "PW01_h+000") / 10.0,
        _col(x, names, "TWXC_h+000") / 10.0,
    ])
    out = np.hstack([x, extra])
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


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).ravel()
    f = _features(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2 or np.min(np.bincount(y.astype(int))) < 10:
        return {"base": base, "lr": None, "gb": None, "w": 0.0}

    k = 5
    p_lr = np.zeros(len(y))
    p_gb = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    for tr, te in skf.split(f, y):
        m = _make_lr().fit(f[tr], y[tr])
        p_lr[te] = m.predict_proba(f[te])[:, 1]
        g = _make_gb().fit(f[tr], y[tr])
        p_gb[te] = g.predict_proba(f[te])[:, 1]

    best_w, best_s = 0.5, np.inf
    for w in np.linspace(0, 1, 21):
        s = _brier(w * p_gb + (1 - w) * p_lr, y)
        if s < best_s:
            best_w, best_s = float(w), s

    lr = _make_lr().fit(f, y)
    gbs = [_make_gb(seed).fit(f, y) for seed in range(5)] if best_w > 0 else []
    return {"base": base, "lr": lr, "gb": gbs, "w": best_w}


def predict(model, x, feature_names):
    if model["lr"] is None:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    p = model["lr"].predict_proba(f)[:, 1]
    w = model["w"]
    if w > 0 and model["gb"]:
        pg = np.mean([g.predict_proba(f)[:, 1] for g in model["gb"]], axis=0)
        p = w * pg + (1 - w) * p
    return np.clip(p, 0.0, 1.0)
