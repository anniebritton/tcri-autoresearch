"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated derived features (intensification potential, recent intensity
trend, shear components, ocean heat, SST and heat-content anomalies, upper divergence,
IR convective trends and eye signal, SHIPS-RII style environment interactions) are
added to the raw predictors. A regularised
logistic regression and a shallow histogram gradient-boosting model are fitted; the
logistic penalty, boosting configuration, blend weight and a Platt recalibration are
chosen by storm-blocked (basin x 10-day window) cross-validated Brier score.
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
    enss = _col(x, names, "ENSS_h+000") / 10.0
    sst_anom = sst - _col(x, names, "XNST_h+000") / 10.0
    ohc_anom = ohc - _col(x, names, "XOHC_h+000")
    twxc = _col(x, names, "TWXC_h+000") / 10.0
    # Convective trend between the 3 h and 1.5 h GOES images (positive = deepening).
    ir_cold_trend = ir_cold - _col(x, names, "IRM3_p08")
    ir_vcold = _col(x, names, "IRM1_p10")
    ir_vcold_trend = ir_vcold - _col(x, names, "IRM3_p10")
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    ir_core_trend = ir_core - _col(x, names, "IRM3_p13") / 10.0
    ir_sd_trend = ir_sd - _col(x, names, "IRM3_p03") / 10.0
    # Eye signal: warmest pixel near the centre minus the coldest ring pixel.
    eye = (_col(x, names, "IRM1_p12") - _col(x, names, "IRM1_p15")) / 10.0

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
        d200,
        enss,
        sst_anom,
        ohc_anom,
        twxc * 1.944 - v0,
        ir_cold_trend,
        ir_vcold_trend,
        ir_core_trend,
        ir_sd_trend,
        eye,
        # SHIPS-RII style favourable-environment interactions.
        pot * (rhlo + rhmd) / 200.0 * np.exp(-shdc / 10.0),
        ir_vcold * np.exp(-shdc / 10.0),
        np.exp(-((v0 - 60.0) / 30.0) ** 2),
    ])
    return np.column_stack([x, extra])


_LR_CS = (0.01, 0.03, 0.1)
_GB_CONFIGS = (
    {"learning_rate": 0.03, "max_iter": 300, "max_depth": 3, "min_samples_leaf": 40},
    {"learning_rate": 0.03, "max_iter": 200, "max_depth": 2, "min_samples_leaf": 80},
    {"learning_rate": 0.02, "max_iter": 250, "max_depth": 3, "min_samples_leaf": 120},
)


def _make_lr(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_gb(cfg, seed=0):
    return HistGradientBoostingClassifier(
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
        **cfg,
    )


def _clean(z):
    z = np.where(np.isfinite(z), z, np.nan)
    return np.clip(z, -1e6, 1e6)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _groups(x, feature_names):
    """Pseudo-storm blocks: basin x 10-day window, so fixes of one storm share a fold."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return (np.floor(doy / 10.0) * 2 + (basin > 0.5)).astype(int)


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    z = _clean(_features(fit_x, feature_names))
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"const": base}

    # Storm-blocked CV: random folds leak between neighbouring 6-hourly fixes of the
    # same storm and so favour over-fitted models.
    groups = _groups(np.asarray(fit_x, dtype=np.float64), feature_names)
    n_splits = 5
    if len(np.unique(groups)) < n_splits:
        splits = list(StratifiedKFold(n_splits, shuffle=True, random_state=0).split(z, y))
    else:
        splits = list(GroupKFold(n_splits).split(z, y, groups))
    splits = [(tr, te) for tr, te in splits if y[tr].min() != y[tr].max()]

    oof_lr = np.zeros((len(_LR_CS), len(y)))
    oof_gb = np.zeros((len(_GB_CONFIGS), len(y)))
    for tr, te in splits:
        for i, c in enumerate(_LR_CS):
            oof_lr[i, te] = _make_lr(c).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        for j, cfg in enumerate(_GB_CONFIGS):
            oof_gb[j, te] = _make_gb(cfg).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
    covered = np.zeros(len(y), dtype=bool)
    for _, te in splits:
        covered[te] = True
    yc = y[covered]

    best = (np.inf, 0, 0, 0.5)
    for i in range(len(_LR_CS)):
        for j in range(len(_GB_CONFIGS)):
            for w in np.linspace(0, 1, 21):
                p = w * oof_gb[j, covered] + (1 - w) * oof_lr[i, covered]
                score = np.mean((p - yc) ** 2)
                if score < best[0] - 1e-12:
                    best = (score, i, j, float(w))
    _, i, j, w = best

    # Platt recalibration of the blended out-of-fold probability.
    blend = w * oof_gb[j, covered] + (1 - w) * oof_lr[i, covered]
    calib = LogisticRegression(C=1.0, max_iter=1000)
    calib.fit(_logit(blend)[:, None], yc)
    p_cal = calib.predict_proba(_logit(blend)[:, None])[:, 1]
    use_calib = np.mean((p_cal - yc) ** 2) < np.mean((blend - yc) ** 2) - 1e-5

    lr = _make_lr(_LR_CS[i]).fit(z, y)
    gbs = [_make_gb(_GB_CONFIGS[j], seed).fit(z, y) for seed in range(5)] if w > 0 else []
    return {"const": None, "lr": lr, "gbs": gbs, "w": w,
            "calib": calib if use_calib else None}


def predict(model, x, feature_names):
    if model.get("const") is not None:
        return np.full(len(x), model["const"])
    z = _clean(_features(x, feature_names))
    w = model["w"]
    p = model["lr"].predict_proba(z)[:, 1]
    if model["gbs"]:
        p_gb = np.mean([g.predict_proba(z)[:, 1] for g in model["gbs"]], axis=0)
        p = w * p_gb + (1 - w) * p
    if model["calib"] is not None:
        p = model["calib"].predict_proba(_logit(p)[:, None])[:, 1]
    return np.clip(p, 0.001, 0.999)
