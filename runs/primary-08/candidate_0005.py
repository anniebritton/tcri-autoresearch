"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated derived features (recent intensity trend, potential-intensity
gap, unit-scaled shear and SST) are added to the raw predictors. A regularised
logistic regression on a compact SHIPS-RII-style predictor set and a shallow
gradient-boosting model on all predictors are averaged, with the boosting length
and blend weight chosen by storm-grouped cross-validation on the Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LINEAR_RAW = [
    "SHDC_h+000", "SHRD_h+000", "SHRG_h+000", "RHLO_h+000", "RHMD_h+000",
    "D200_h+000", "Z850_h+000", "NOHC_h+000", "DSST_h+000", "VMPI_h+000",
    "IRM1_p03", "IRM1_p09", "IRM1_p11", "IRM1_p16", "EPOS_h+000", "TWXC_h+000",
    "PW01_h+000", "PW19_h+000", "init_intensity_kt", "init_lat",
    "distance_to_land_km", "basin_is_al", "U200_h+000", "G200_h+000",
]
DERIVED = ["dv6", "dv12", "pot", "pot2", "v2", "pot_frac", "log_land", "doy_sin", "doy_cos"]


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)]
    return np.full(len(x), np.nan)


def _derived(x, names):
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    mpi = _col(x, names, "VMPI_h+000")
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    pot = mpi - v0
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = v0 / np.where(mpi > 1, mpi, np.nan)
    ang = 2 * np.pi * doy / 365.25
    return np.column_stack([
        v0 - v6, v0 - v12, pot, pot ** 2 / 100.0, v0 ** 2 / 100.0, frac,
        np.log1p(np.clip(land, 0, None)), np.sin(ang), np.cos(ang),
    ])


def _full(x, names):
    x = np.asarray(x, dtype=np.float64)
    return np.hstack([x, _derived(x, names)])


def _linear(x, names):
    x = np.asarray(x, dtype=np.float64)
    raw = np.column_stack([_col(x, names, n) for n in LINEAR_RAW])
    return np.hstack([raw, _derived(x, names)])


def _groups(x, names):
    # Rows of one storm share basin and fall within a few days, so week-of-year blocks
    # per basin keep each storm (and its 6-hourly near-duplicates) inside one fold.
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return (basin * 100 + np.floor(doy / 7.0)).astype(int)


def _make_lin():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def _make_gbm(n_iter):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=0,
    )


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    if len(np.unique(y)) < 2:
        return {"const": float(np.mean(y)) if len(y) else 0.1}

    xl = _linear(fit_x, names)
    keep = ~np.all(np.isnan(xl), axis=0)
    xl = xl[:, keep]
    xf = _full(fit_x, names)

    # Storm-grouped cross-validation picks the boosting length and blend weight;
    # random splits leak near-duplicate rows of a storm and favour overfitting.
    max_iter, step = 800, 10
    n_iter, w = 250, 0.6
    groups = _groups(fit_x, names)
    n_splits = int(min(5, len(np.unique(groups))))
    if n_splits >= 3:
        stages = np.arange(step, max_iter + 1, step)
        oof_gbm = np.full((len(stages), len(y)), np.nan)
        oof_lin = np.full(len(y), np.nan)
        for tr, te in GroupKFold(n_splits=n_splits).split(xl, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            oof_lin[te] = _make_lin().fit(xl[tr], y[tr]).predict_proba(xl[te])[:, 1]
            gbm = _make_gbm(max_iter).fit(xf[tr], y[tr])
            for i, p in enumerate(gbm.staged_predict_proba(xf[te])):
                if (i + 1) % step == 0:
                    oof_gbm[(i + 1) // step - 1, te] = p[:, 1]
        ok = ~np.isnan(oof_lin)
        if ok.sum() > 0 and not np.isnan(oof_gbm[:, ok]).any():
            weights = np.linspace(0.0, 1.0, 11)
            best = np.inf
            for k, n in enumerate(stages):
                for wk in weights:
                    p = wk * oof_gbm[k, ok] + (1 - wk) * oof_lin[ok]
                    score = np.mean((p - y[ok]) ** 2)
                    if score < best:
                        best, n_iter, w = score, int(n), float(wk)

    lin = _make_lin().fit(xl, y)
    gbm = _make_gbm(n_iter).fit(xf, y)
    return {"lin": lin, "keep": keep, "gbm": gbm, "w": w, "n_iter": n_iter}


def predict(model, x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    if "const" in model:
        return np.full(len(x), model["const"])
    p_lin = model["lin"].predict_proba(_linear(x, names)[:, model["keep"]])[:, 1]
    p_gbm = model["gbm"].predict_proba(_full(x, names))[:, 1]
    p = model["w"] * p_gbm + (1 - model["w"]) * p_lin
    return np.clip(p, 0.0, 1.0)
