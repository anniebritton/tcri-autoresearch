"""Rapid-intensification probability: blend of gradient boosting and a SHIPS-RII-style logistic model.

Both members see physically motivated derived predictors (recent intensity change,
potential intensity minus current intensity, vortex-removed shear, mid-level humidity,
inner-core IR structure, ocean heat content). The boosted trees use all raw columns
plus these; the logistic member uses only the compact derived set, giving a stable,
well-calibrated anchor. The boosted member is a five-seed bag of slower,
more regularized models to cut variance. Predictions depend only on each row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _derived(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = _col(x, names, "VMPI_h+000") - v0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    sst = _col(x, names, "NSST_h+000") / 10.0
    sst = np.where(np.isnan(sst), _col(x, names, "DSST_h+000") / 10.0, sst)
    ir_sd = _col(x, names, "IRM1_p05") / 10.0
    ir_sd = np.where(np.isnan(ir_sd), _col(x, names, "IRM3_p05") / 10.0, ir_sd)
    ir_cold = _col(x, names, "IRM1_p08")
    ir_cold = np.where(np.isnan(ir_cold), _col(x, names, "IRM3_p08"), ir_cold)
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    ir_core = np.where(np.isnan(ir_core), _col(x, names, "IRM3_p13") / 10.0, ir_core)
    d200 = _col(x, names, "D200_h+000") / 10.0
    pw = _col(x, names, "PW21_h+000") / 10.0
    pw = np.where(np.isnan(pw), _col(x, names, "PW13_h+000") / 10.0, pw)
    pw_up = _col(x, names, "PW19_h+000")
    epos = _col(x, names, "EPOS_h+000") / 10.0
    tgrd = _col(x, names, "TGRD_h+000")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    doy = _col(x, names, "day_of_year")
    sddc = np.deg2rad(_col(x, names, "SDDC_h+000"))
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.5)
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    ir_ring = _col(x, names, "IRM1_p16") / 10.0
    ir_ring = np.where(np.isnan(ir_ring), _col(x, names, "IRM3_p16") / 10.0, ir_ring)
    ir_contrast = ir_core - ir_ring
    twac = _col(x, names, "TWAC_h+000") / 10.0
    z850 = _col(x, names, "Z850_h+000")
    return np.column_stack([
        v0, dv12, dv6, pot, pot * np.clip(pot, 0, None) / 100.0, shdc, shrd,
        shdc * np.clip(pot, 0, None) / 100.0, rhlo, rhmd, ohc, sst, ir_sd, ir_cold,
        ir_core, d200, pw, pw_up, epos, tgrd, np.log1p(np.clip(land, 0, None)),
        np.abs(lat), np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
        np.sin(sddc), np.cos(sddc), (v0 - 65.0) ** 2 / 100.0,
        basin, basin * shdc, basin * rhmd, basin * dv12, shgc, ir_ring, ir_contrast,
        twac, z850,
    ])


class Model:
    def __init__(self, hgbs, lr, weight):
        self.hgbs = hgbs
        self.lr = lr
        self.weight = weight


def _full(x, names):
    return np.column_stack([np.asarray(x, dtype=np.float64), _derived(x, names)])


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    d = _derived(fit_x, names)
    lr = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )
    lr.fit(d, y)
    f = _full(fit_x, names)
    hgbs = [
        HistGradientBoostingClassifier(
            learning_rate=0.02,
            max_iter=600,
            max_leaf_nodes=12,
            min_samples_leaf=40,
            l2_regularization=2.0,
            max_features=0.4,
            early_stopping=False,
            random_state=seed,
        ).fit(f, y)
        for seed in range(5)
    ]
    return Model(hgbs, lr, 0.6)


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    f = _full(x, names)
    p_h = np.mean([m.predict_proba(f)[:, 1] for m in model.hgbs], axis=0)
    p_l = model.lr.predict_proba(_derived(x, names))[:, 1]
    p = model.weight * p_h + (1.0 - model.weight) * p_l
    return np.clip(p, 0.0, 1.0)
