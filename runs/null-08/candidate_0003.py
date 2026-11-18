"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Raw SHIPS-style predictors are augmented with physically motivated features used by the
SHIPS-RII (recent intensity change, intensification potential MPI - Vmax, shear, moisture,
convective structure, dry air, land proximity). A histogram gradient-boosting model
(native NaN handling) and an L2 logistic regression are averaged; the regression sees
standardized, median-imputed inputs plus cubic-spline expansions of the key RII predictors
so it can capture their nonlinear (e.g. peaked intensity) relationships.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

_KEY = [
    "init_intensity_kt",
    "VMPI_h+000",
    "SHDC_h+000",
    "SHRG_h+000",
    "RHLO_h+000",
    "IRM1_p05",
    "IRM1_p09",
    "IRM1_p03",
    "NOHC_h+000",
    "D200_h+000",
    "PW19_h+000",
    "distance_to_land_km",
]


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_cold = _col(x, names, "IRM1_p09")
    ir_cold3 = _col(x, names, "IRM3_p09")
    ohc = _col(x, names, "NOHC_h+000")
    d200 = _col(x, names, "D200_h+000")
    tlat = _col(x, names, "TLAT_h+000") / 10.0
    shrg = _col(x, names, "SHRG_h+000") / 10.0
    pw19 = _col(x, names, "PW19_h+000")
    pw01 = _col(x, names, "PW01_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    eneg = _col(x, names, "ENEG_h+000") / 10.0
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    ir_inner = _col(x, names, "IRM1_p16") / 10.0
    ir_inner_sd = _col(x, names, "IRM1_p03") / 10.0
    land = _col(x, names, "distance_to_land_km")
    pot = vmpi - v0
    extra = np.column_stack([
        v0 - v12,
        v0 - v6,
        pot,
        np.log1p(np.clip(pot, 0, None)),
        shrd * v0 / 100.0,
        pot * np.exp(-shdc / 20.0),
        rhlo * np.clip(pot, 0, None) / 100.0,
        ir_cold - ir_cold3,
        ir_sd,
        np.log1p(np.clip(ohc, 0, None)),
        d200 / 10.0,
        np.abs(tlat),
        (v0 >= 35) & (v0 <= 100),
        shrg * np.clip(pot, 0, None) / 100.0,
        pw19,
        pw01,
        epos - eneg,
        ir_core - ir_inner,
        ir_inner_sd,
        np.log1p(np.clip(land, 0, None)),
    ]).astype(np.float64)
    return np.hstack([x, extra])


def _key(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    cols = [_col(x, names, n) for n in _KEY]
    cols.append(v0 - _col(x, names, "intensity_12h_before_kt"))
    cols.append(_col(x, names, "VMPI_h+000") - v0)
    return np.column_stack(cols)


def _lr_design(model, f, k):
    fi = np.where(np.isnan(f), model["med"], f)
    fi = np.clip(fi, model["lo"], model["hi"])
    ki = np.where(np.isnan(k), model["kmed"], k)
    ki = np.clip(ki, model["klo"], model["khi"])
    s = model["spl"].transform(ki)
    return np.hstack([(fi - model["mu"]) / model["sd"], (s - model["smu"]) / model["ssd"]])


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int)

    med = np.nanmedian(f, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    fi = np.where(np.isnan(f), med, f)
    lo = np.percentile(fi, 1, axis=0)
    hi = np.percentile(fi, 99, axis=0)
    fi = np.clip(fi, lo, hi)
    mu = fi.mean(axis=0)
    sd = fi.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    k = _key(fit_x, feature_names)
    kmed = np.nanmedian(k, axis=0)
    kmed = np.where(np.isfinite(kmed), kmed, 0.0)
    ki = np.where(np.isnan(k), kmed, k)
    klo = np.percentile(ki, 1, axis=0)
    khi = np.percentile(ki, 99, axis=0)
    khi = np.where(khi > klo, khi, klo + 1.0)
    ki = np.clip(ki, klo, khi)
    spl = SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant")
    s = spl.fit_transform(ki)
    smu = s.mean(axis=0)
    ssd = s.std(axis=0)
    ssd = np.where(ssd > 1e-9, ssd, 1.0)
    model = {"med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd,
             "kmed": kmed, "klo": klo, "khi": khi, "spl": spl, "smu": smu, "ssd": ssd}
    lr = LogisticRegression(C=0.03, max_iter=5000)
    lr.fit(_lr_design(model, f, k), y)

    gb = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=0,
    )
    gb.fit(f, y)
    model["lr"] = lr
    model["gb"] = gb
    return model


def predict(model, x, feature_names):
    f = _features(x, feature_names)
    k = _key(x, feature_names)
    p_lr = model["lr"].predict_proba(_lr_design(model, f, k))[:, 1]
    p_gb = model["gb"].predict_proba(f)[:, 1]
    p = 0.5 * p_lr + 0.5 * p_gb
    return np.clip(p, 0.0, 1.0)
