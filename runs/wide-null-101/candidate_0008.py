"""Rapid-intensification probability: blend of a regularized logistic model on
SHIPS-RII-style predictors and a shallow, heavily regularized gradient-boosted tree
model restricted to a curated set of physically relevant predictors plus derived
features, so that the trees spend their splits on signal rather than on the many
redundant or climatological SHIPS columns.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_CURATED = [
    "init_intensity_kt", "intensity_6h_before_kt", "intensity_12h_before_kt",
    "VMPI_h+000", "SHDC_h+000", "SHGC_h+000", "SHRD_h+000", "SHRS_h+000",
    "RHLO_h+000", "RHMD_h+000", "RHHI_h+000", "NOHC_h+000", "COHC_h+000",
    "NSST_h+000", "DSST_h+000", "D200_h+000", "DIVC_h+000", "Z850_h+000",
    "IRM1_p02", "IRM1_p03", "IRM1_p05", "IRM1_p08", "IRM1_p09", "IRM1_p10",
    "IRM1_p13", "IRM1_p15", "IRM1_p16", "IRM3_p03", "IRM3_p08", "IRM3_p16",
    "PW01_h+000", "PW08_h+000", "PW19_h+000", "PW20_h+000", "ENEG_h+000",
    "EPOS_h+000", "T200_h+000", "TWAC_h+000", "TWXC_h+000", "VVAC_h+000",
    "U200_h+000", "TADV_h+000", "PENC_h+000", "init_lat", "init_lon",
    "basin_is_al", "distance_to_land_km", "day_of_year",
]


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _derived(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    pot = vmpi - v0
    shear = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    irsd = _col(x, names, "IRM1_p05")
    irsd = np.where(np.isnan(irsd), _col(x, names, "IRM3_p05"), irsd) / 10.0
    cold = _col(x, names, "IRM1_p09")
    cold = np.where(np.isnan(cold), _col(x, names, "IRM3_p09"), cold)
    d200 = _col(x, names, "D200_h+000")
    sst = _col(x, names, "NSST_h+000")
    sst = np.where(np.isnan(sst), _col(x, names, "DSST_h+000"), sst) / 10.0
    land = _col(x, names, "distance_to_land_km")
    pw = _col(x, names, "PW08_h+000")
    eneg = _col(x, names, "ENEG_h+000")
    return np.column_stack([
        dv12, dv6, pot, pot * (pot > 0), shear, shear * np.nan_to_num(v0, nan=50.0),
        rhlo, ohc, irsd, cold, d200, sst, np.log1p(np.clip(land, 0, None)),
        v0, v0 ** 2, pw, eneg,
    ])


def _tree_input(x, names, d):
    cols = [_col(x, names, n) for n in _CURATED]
    return np.column_stack(cols + [d])


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y, dtype=float)
    d = _derived(fit_x, names)

    lin = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )
    lin.fit(np.clip(d, -1e6, 1e6), y)

    full = _tree_input(fit_x, names, d)
    n = len(y)
    gbms = []
    for seed in range(5):
        gbm = lgb.LGBMClassifier(
            n_estimators=700 if n > 3000 else 500,
            learning_rate=0.015,
            num_leaves=8,
            max_depth=3,
            min_child_samples=max(30, n // 150),
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_lambda=10.0,
            path_smooth=10.0,
            verbose=-1,
            n_jobs=1,
            random_state=seed,
        )
        gbm.fit(full, y)
        gbms.append(gbm)
    return {"names": names, "lin": lin, "gbms": gbms}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    names = model["names"]
    d = _derived(x, names)
    p_lin = model["lin"].predict_proba(np.clip(d, -1e6, 1e6))[:, 1]
    full = _tree_input(x, names, d)
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    p = 0.35 * p_lin + 0.65 * p_gbm
    return np.clip(p, 0.0, 1.0)
