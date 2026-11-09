"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated SHIPS-RII style predictors (recent intensity trend, intensification
potential, shear, humidity, ocean heat, inner-core convection) are added to the raw
columns, with IR fields falling back to the 3 h image and a count-based RII index. A
regularized logistic regression and a bagged shallow histogram gradient-boosting model
are fitted; the logistic penalty and blend weight are chosen by repeated cross-validated
Brier score, and the blend is Platt-recalibrated on out-of-fold predictions when that
lowers the CV Brier. Inner-core IR structure (eye contrast, core cooling trend, deep
convection) is included as well. A third, additive spline-logistic model on a compact
SHIPS-RII predictor set captures smooth threshold-like responses (shear, potential,
intensity) and joins the blend with a CV-chosen simplex weight.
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
    d200 = _col(x, names, "D200_h+000")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")

    # Fall back to the 3 h image when the 1.5 h IR image is missing.
    def ir(p, scale=1.0):
        a = _col(x, names, "IRM1_" + p)
        b = _col(x, names, "IRM3_" + p)
        return np.where(np.isfinite(a), a, b) / scale

    irsd = ir("p05", 10.0)
    ircold = ir("p09")
    ir_core = ir("p16", 10.0)
    ir_trend = _col(x, names, "IRM1_p09") - _col(x, names, "IRM3_p09")
    rhhi = _col(x, names, "RHHI_h+000")
    pw_up = _col(x, names, "PW19_h+000")
    epos = _col(x, names, "EPOS_h+000") / 10.0
    sst_anom = sst - _col(x, names, "XNST_h+000") / 10.0
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    twxc = _col(x, names, "TWXC_h+000") / 10.0
    z850 = _col(x, names, "Z850_h+000")
    u200 = _col(x, names, "U200_h+000") / 10.0
    # Inner-core structure: warm eye against a cold, symmetric eyewall ring.
    eye_contrast = ir("p12", 10.0) - ir("p15", 10.0)
    core_cold_trend = _col(x, names, "IRM1_p16") / 10.0 - _col(x, names, "IRM3_p16") / 10.0
    core_sd = ir("p03", 10.0)
    ir_deep = ir("p11")

    pot = vmpi - v0
    dv12 = v0 - v12
    extra = np.column_stack([
        dv12,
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
        ir_core,
        ir_trend,
        rhhi,
        pw_up,
        epos,
        sst_anom,
        shgc,
        twxc,
        z850,
        u200,
        # SHIPS-RII style threshold indicators; their count is a crude RII index.
        (shdc < 10).astype(np.float64)
        + (pot > 60).astype(np.float64)
        + (rhlo > 70).astype(np.float64)
        + (dv12 >= 10).astype(np.float64)
        + (ohc > 50).astype(np.float64)
        + (ircold > 50).astype(np.float64)
        + (irsd < 15).astype(np.float64),
        np.clip(pot, 0, None) * np.clip(rhmd, 0, 100) / 100.0,
        np.clip(dv12, -30, 40) * np.exp(-np.clip(shdc, 0, None) / 20.0),
        ((v0 >= 30) & (v0 <= 90)).astype(np.float64),
        eye_contrast,
        core_cold_trend,
        core_sd,
        ir_deep,
        ir_deep * np.exp(-np.clip(shdc, 0, None) / 20.0),
    ])
    out = np.hstack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _key(x, feature_names):
    """Compact SHIPS-RII predictor set for the additive spline model."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)

    def ir(p, scale=1.0):
        a = _col(x, names, "IRM1_" + p)
        b = _col(x, names, "IRM3_" + p)
        return np.where(np.isfinite(a), a, b) / scale

    v0 = _col(x, names, "init_intensity_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    dv12 = np.where(np.isfinite(v12), v0 - v12, 2.0 * (v0 - v6))
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    out = np.column_stack([
        v0,
        dv12,
        _col(x, names, "VMPI_h+000") - v0,
        shdc,
        _col(x, names, "SHRS_h+000") / 10.0,
        _col(x, names, "RHLO_h+000"),
        _col(x, names, "RHMD_h+000"),
        np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)),
        _col(x, names, "D200_h+000"),
        _col(x, names, "PENC_h+000") / 10.0,
        _col(x, names, "TWAC_h+000") / 10.0,
        _col(x, names, "EPOS_h+000") / 10.0,
        _col(x, names, "PW21_h+000") / 10.0,
        ir("p05", 10.0),
        ir("p09"),
        ir("p03", 10.0),
        ir("p12", 10.0) - ir("p15", 10.0),
        np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
        _col(x, names, "init_lat"),
    ])
    out[~np.isfinite(out)] = np.nan
    return out


def _make_spl(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_lr(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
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


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).ravel()
    f = _features(fit_x, feature_names)
    k = _key(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2 or np.min(np.bincount(y.astype(int))) < 10:
        return {"base": base, "lr": None, "gb": None, "w": 0.0}

    # Out-of-fold predictions averaged over two shuffles, so the choice of penalties and
    # blend weights is less sensitive to one particular fold split.
    c_grid = [0.01, 0.03, 0.1]
    s_grid = [0.01, 0.03, 0.1]
    p_lr = np.zeros((len(c_grid), len(y)))
    p_sp = np.zeros((len(s_grid), len(y)))
    p_gb = np.zeros(len(y))
    n_rep = 2
    for rep in range(n_rep):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)
        for tr, te in skf.split(f, y):
            for i, c in enumerate(c_grid):
                m = _make_lr(c).fit(f[tr], y[tr])
                p_lr[i, te] += m.predict_proba(f[te])[:, 1] / n_rep
            for i, c in enumerate(s_grid):
                m = _make_spl(c).fit(k[tr], y[tr])
                p_sp[i, te] += m.predict_proba(k[te])[:, 1] / n_rep
            g = _make_gb(rep).fit(f[tr], y[tr])
            p_gb[te] += g.predict_proba(f[te])[:, 1] / n_rep
    ci = int(np.argmin([_brier(p, y) for p in p_lr]))
    si = int(np.argmin([_brier(p, y) for p in p_sp]))
    p_lr, p_sp = p_lr[ci], p_sp[si]

    # Simplex search over (logistic, spline logistic, boosting) weights in steps of 0.05.
    best_w, best_s = (1.0, 0.0, 0.0), np.inf
    steps = np.linspace(0, 1, 21)
    for a in steps:
        for b in steps:
            g = 1.0 - a - b
            if g < -1e-9:
                continue
            w = (float(a), float(b), max(0.0, float(g)))
            s = _brier(w[0] * p_lr + w[1] * p_sp + w[2] * p_gb, y)
            if s < best_s - 1e-12:
                best_w, best_s = w, s

    # Platt recalibration of the out-of-fold blend, kept only if it lowers the CV Brier.
    z = _logit(best_w[0] * p_lr + best_w[1] * p_sp + best_w[2] * p_gb).reshape(-1, 1)
    cal = LogisticRegression(C=1.0, max_iter=1000).fit(z, y)
    if _brier(cal.predict_proba(z)[:, 1], y) >= best_s:
        cal = None

    lr = _make_lr(c_grid[ci]).fit(f, y)
    sp = _make_spl(s_grid[si]).fit(k, y) if best_w[1] > 0 else None
    gbs = [_make_gb(seed).fit(f, y) for seed in range(5)] if best_w[2] > 0 else []
    return {"base": base, "lr": lr, "sp": sp, "gb": gbs, "w": best_w, "cal": cal}


def predict(model, x, feature_names):
    if model["lr"] is None:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    wl, ws, wg = model["w"]
    p = wl * model["lr"].predict_proba(f)[:, 1]
    if ws > 0 and model["sp"] is not None:
        p = p + ws * model["sp"].predict_proba(_key(x, feature_names))[:, 1]
    if wg > 0 and model["gb"]:
        p = p + wg * np.mean([g.predict_proba(f)[:, 1] for g in model["gb"]], axis=0)
    if model.get("cal") is not None:
        p = model["cal"].predict_proba(_logit(p).reshape(-1, 1))[:, 1]
    return np.clip(p, 0.0, 1.0)
