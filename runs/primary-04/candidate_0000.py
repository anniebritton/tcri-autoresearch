"""Rapid-intensification probability: blend of a regularized logistic regression on
SHIPS-RII-style engineered predictors and a shallow gradient-boosted tree model.

Each row's prediction depends only on that row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
    land = _col(x, names, "distance_to_land_km")
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    d200 = _col(x, names, "D200_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isfinite(ohc), ohc, _col(x, names, "COHC_h+000"))
    sst = _col(x, names, "DSST_h+000") / 10.0
    sst = np.where(np.isfinite(sst), sst, _col(x, names, "NSST_h+000") / 10.0)
    irsd = _col(x, names, "IRM1_p03") / 10.0
    irsd = np.where(np.isfinite(irsd), irsd, _col(x, names, "IRM3_p03") / 10.0)
    ircold = _col(x, names, "IRM1_p09")
    ircold = np.where(np.isfinite(ircold), ircold, _col(x, names, "IRM3_p09"))
    pw = _col(x, names, "PW21_h+000") / 10.0
    pw19 = _col(x, names, "PW19_h+000")
    epos = _col(x, names, "EPOS_h+000") / 10.0
    twxc = _col(x, names, "TWXC_h+000") / 10.0
    z850 = _col(x, names, "Z850_h+000")
    lat = _col(x, names, "init_lat")

    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isfinite(dv12), dv12, 2.0 * dv6)
    pot = vmpi - v0
    with np.errstate(invalid="ignore", divide="ignore"):
        logland = np.log1p(np.clip(land, 0, None))
    eng = np.column_stack([
        v0, v0 ** 2 / 100.0, dv12, dv6, pot, logland,
        (land < 100).astype(float), shrd, shdc, rhlo, rhmd, d200, ohc, sst,
        irsd, ircold, pw, pw19, epos, twxc, z850, np.abs(lat),
        np.isnan(v12).astype(float), np.isnan(v6).astype(float),
    ])
    return eng, np.column_stack([x, eng])


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y).astype(int)
    eng, full = _features(fit_x, feature_names)

    logit = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 12), cv=5, scoring="neg_brier_score",
                             max_iter=5000),
    )
    lin_x = np.column_stack([eng, full[:, : np.asarray(fit_x).shape[1]]])
    logit.fit(lin_x, y)

    gbm = HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=400, max_leaf_nodes=8, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=40, scoring="loss", random_state=0,
    )
    gbm.fit(full, y)
    return {"logit": logit, "gbm": gbm, "n_raw": np.asarray(fit_x).shape[1]}


def predict(model, x, feature_names):
    eng, full = _features(x, feature_names)
    lin_x = np.column_stack([eng, full[:, : model["n_raw"]]])
    p_lin = model["logit"].predict_proba(lin_x)[:, 1]
    p_gbm = model["gbm"].predict_proba(full)[:, 1]
    p = 0.5 * p_lin + 0.5 * p_gbm
    return np.clip(p, 0.0, 1.0)
