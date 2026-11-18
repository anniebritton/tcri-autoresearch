"""Rapid-intensification probability: SHIPS-RII-style engineered predictors fed to a
blend of an L2 logistic regression and a shallow gradient-boosted tree model, with
the blend weight chosen by cross-validated Brier score on the fitting data.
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
    """Raw columns plus physically motivated derived predictors."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    vmax = _col(x, names, "init_intensity_kt")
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
    cold = _col(x, names, "IRM1_p08")
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    pot = vmpi - vmax
    extra = np.column_stack([
        vmax - v12,
        vmax - v6,
        pot,
        np.clip(pot, 0, None) * np.exp(-np.clip(shdc, 0, None) / 15.0),
        shdc * vmax,
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        rhlo * np.exp(-np.clip(shdc, 0, None) / 20.0),
        (rhlo + rhmd) / 2.0,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        irsd,
        cold,
        np.log1p(np.clip(land, 0, None)),
        vmax,
        vmax ** 2 / 100.0,
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
    ])
    out = np.hstack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _make_lr(c):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _clip(p):
    return np.clip(p, 1e-4, 1 - 1e-4)


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int).ravel()
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"base": base}

    cs = [0.003, 0.01, 0.03, 0.1]
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos, len(y) - n_pos))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    oof_lr = {c: np.zeros(len(y)) for c in cs}
    oof_gb = np.zeros(len(y))
    for tr, te in skf.split(f, y):
        for c in cs:
            oof_lr[c][te] = _make_lr(c).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        oof_gb[te] = _make_gb().fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]

    best_c = min(cs, key=lambda c: np.mean((oof_lr[c] - y) ** 2))
    weights = np.linspace(0, 1, 11)
    briers = [np.mean((w * oof_lr[best_c] + (1 - w) * oof_gb - y) ** 2) for w in weights]
    w = float(weights[int(np.argmin(briers))])

    lr = _make_lr(best_c).fit(f, y)
    gbs = [_make_gb(seed).fit(f, y) for seed in range(3)] if w < 1 else []
    return {"base": base, "w": w, "lr": lr, "gbs": gbs}


def predict(model, x, feature_names):
    if "lr" not in model:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    p = model["w"] * model["lr"].predict_proba(f)[:, 1]
    if model["gbs"]:
        pg = np.mean([g.predict_proba(f)[:, 1] for g in model["gbs"]], axis=0)
        p = p + (1 - model["w"]) * pg
    return _clip(p)
