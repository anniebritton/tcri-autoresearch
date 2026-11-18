"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated derived features (intensification potential, recent intensity
trend, shear components, ocean heat) are added to the raw predictors. A regularised
logistic regression and a shallow histogram gradient-boosting model are fitted, and
they are combined by a logistic stacker fitted on their out-of-fold logits, which also
recalibrates the blended probability.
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
    mpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_cold = _col(x, names, "IRM1_p08")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")
    d200 = _col(x, names, "D200_h+000")
    epos = _col(x, names, "EPOS_h+000")
    penc = _col(x, names, "PENC_h+000")
    ir3_cold = _col(x, names, "IRM3_p08")
    ir_mean = _col(x, names, "IRM1_p02")
    basin = _col(x, names, "basin_is_al")

    pot = mpi - v0
    extra = np.column_stack([
        pot,
        np.log1p(np.clip(pot, 0, None)),
        v0 / np.where(mpi > 0, mpi, np.nan),
        v0 - v12,
        v0 - v6,
        v0 ** 2 / 100.0,
        shdc * np.sin(sddc),
        shdc * np.cos(sddc),
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        pot * np.exp(-shdc / 10.0),
        (rhlo + rhmd) / 2.0,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        ir_sd,
        ir_cold,
        np.log1p(np.clip(land, 0, None)),
        np.abs(lat),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        ir_cold - ir3_cold,
        ir_mean,
        d200 * np.exp(-shdc / 10.0),
        epos,
        penc,
        pot * basin,
        (v0 - v12) * np.exp(-shdc / 10.0),
        np.clip(pot, 0, None) * (rhlo + rhmd) / 200.0,
    ])
    return np.column_stack([x, extra])


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=3000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_depth=3,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _clean(z):
    z = np.where(np.isfinite(z), z, np.nan)
    return np.clip(z, -1e6, 1e6)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack(p_lr, p_gb):
    return np.column_stack([_logit(p_lr), _logit(p_gb)])


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    z = _clean(_features(fit_x, feature_names))
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    # Cross-validated blend weight between the linear and boosted models.
    oof_lr = np.zeros(len(y))
    oof_gb = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in skf.split(z, y):
        lr = _make_lr().fit(z[tr], y[tr])
        gb = _make_gb().fit(z[tr], y[tr])
        oof_lr[te] = lr.predict_proba(z[te])[:, 1]
        oof_gb[te] = gb.predict_proba(z[te])[:, 1]
    # Logistic stacker on the out-of-fold logits blends and recalibrates jointly.
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(_stack(oof_lr, oof_gb), y)

    lr = _make_lr().fit(z, y)
    gbs = [_make_gb(seed).fit(z, y) for seed in range(5)]
    return {"const": None, "lr": lr, "gbs": gbs, "stacker": stacker}


def predict(model, x, feature_names):
    if model.get("const") is not None:
        return np.full(len(x), model["const"])
    z = _clean(_features(x, feature_names))
    p_lr = model["lr"].predict_proba(z)[:, 1]
    p_gb = np.mean([g.predict_proba(z)[:, 1] for g in model["gbs"]], axis=0)
    p = model["stacker"].predict_proba(_stack(p_lr, p_gb))[:, 1]
    return np.clip(p, 0.001, 0.999)
