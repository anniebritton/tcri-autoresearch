"""Rapid-intensification probability: gradient boosting blended with logistic regression.

Physically motivated derived predictors (intensification potential, recent intensity
trend, shear, moisture, inner-core convection, ocean heat) are appended to the raw
columns. A small bag of shallow, strongly regularised histogram gradient-boosting
models is blended with a leafy random forest and an L2 logistic regression on the
derived predictors, which steadies the probabilities when the fitting sample is small
and RI is rare. The boosting length, blend weights and a Platt recalibration are chosen
from out-of-fold predictions, so the final boosted trees are fitted on every case.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, key):
    if key in names:
        return x[:, names.index(key)].astype(np.float64)
    return np.full(len(x), np.nan)


def _derived(x, feature_names):
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    sst = _col(x, names, "NSST_h+000") / 10.0
    sst = np.where(np.isnan(sst), _col(x, names, "DSST_h+000") / 10.0, sst)
    d200 = _col(x, names, "D200_h+000")
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_sd = np.where(np.isnan(ir_sd), _col(x, names, "IRM3_p03") / 10.0, ir_sd)
    ir_cold = _col(x, names, "IRM1_p08")
    ir_cold = np.where(np.isnan(ir_cold), _col(x, names, "IRM3_p08"), ir_cold)
    pw = _col(x, names, "PW01_h+000") / 10.0
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean3 = _col(x, names, "IRM3_p02") / 10.0
    ir_mean = np.where(np.isnan(ir_mean), ir_mean3, ir_mean)
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    ir_core = np.where(np.isnan(ir_core), _col(x, names, "IRM3_p13") / 10.0, ir_core)
    ir_cold3 = _col(x, names, "IRM3_p08")
    epos = _col(x, names, "EPOS_h+000") / 10.0
    u200 = _col(x, names, "U200_h+000") / 10.0

    pot = vmpi - v0
    dv12 = v0 - v12
    dv6 = v0 - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    feats = [
        pot,
        pot / np.maximum(vmpi, 1.0),
        dv12,
        dv6,
        v0,
        shdc,
        shrd,
        rhlo,
        rhmd,
        ohc,
        sst,
        d200,
        ir_sd,
        ir_cold,
        pw,
        np.log1p(np.clip(land, 0.0, None)),
        np.abs(lat),
        shdc * pot / 100.0,
        v0 * v0 / 100.0,
        ir_mean,
        ir_core,
        ir_mean - ir_mean3,
        ir_cold - ir_cold3,
        epos,
        u200,
        rhmd * np.clip(pot, 0.0, None) / 100.0,
    ]
    return np.column_stack(feats)


# Physically expected sign of each predictor's effect on RI odds (SHIPS-RII), used as
# monotonic constraints so the boosted trees cannot learn noisy reversals.
_RAW_SIGNS = {"SHDC_h+000": -1, "SHRD_h+000": -1, "RHLO_h+000": 1, "RHMD_h+000": 1}
_DERIVED_SIGNS = {0: 1, 1: 1, 2: 1, 3: 1, 5: -1, 6: -1, 7: 1, 8: 1, 11: 1}


def _monotonic(feature_names, n_derived):
    raw = [_RAW_SIGNS.get(str(n), 0) for n in feature_names]
    return raw + [_DERIVED_SIGNS.get(i, 0) for i in range(n_derived)]


def _make_gbm(seed, cst, n_iter=600):
    return HistGradientBoostingClassifier(
        monotonic_cst=cst,
        learning_rate=0.04,
        max_iter=n_iter,
        max_leaf_nodes=12,
        max_depth=4,
        min_samples_leaf=40,
        l2_regularization=2.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _make_forest(seed):
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=15,
        max_features=0.3,
        n_jobs=-1,
        random_state=seed,
    )


def _make_logit():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.3, max_iter=2000),
    )


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _fit_parts(full, d, y, n_gbm, cst, n_iter):
    gbms = [_make_gbm(seed, cst, n_iter).fit(full, y) for seed in range(n_gbm)]
    forest = _make_forest(0).fit(np.clip(full, -1e6, 1e6), y)
    logit = _make_logit().fit(np.clip(d, -1e6, 1e6), y)
    return gbms, forest, logit


def _predict_parts(parts, full, d):
    gbms, forest, logit = parts
    pg = np.mean([m.predict_proba(full)[:, 1] for m in gbms], axis=0)
    pf = forest.predict_proba(np.clip(full, -1e6, 1e6))[:, 1]
    pl = logit.predict_proba(np.clip(d, -1e6, 1e6))[:, 1]
    return np.column_stack([pg, pf, pl])


def _weight_grid(step=0.05):
    ticks = np.arange(0.0, 1.0 + 1e-9, step)
    return np.array([[g, f, 1.0 - g - f] for g in ticks for f in ticks if g + f <= 1.0 + 1e-9])


def fit(fit_x, fit_y, feature_names):
    x = np.asarray(fit_x, dtype=np.float64)
    y = np.asarray(fit_y).astype(int)
    d = _derived(x, feature_names)
    full = np.hstack([x, d])
    cst = _monotonic(feature_names, d.shape[1])

    # Out-of-fold predictions choose the boosting length (so the final trees use every
    # case instead of holding out rare positives for early stopping), the blend weights
    # and a Platt recalibration.
    w, a, b, n_iter = np.array([0.6, 0.1, 0.3]), 1.0, 0.0, 200
    n_pos = int(y.sum())
    if n_pos >= 20 and len(y) - n_pos >= 20:
        max_iter = 600
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(full, y))
        curve = np.zeros(max_iter)
        staged = []
        for tr, te in folds:
            ms = [_make_gbm(seed, cst, max_iter).fit(full[tr], y[tr]) for seed in range(3)]
            stages = np.mean(
                [np.array([p[:, 1] for p in m.staged_predict_proba(full[te])]) for m in ms],
                axis=0,
            )
            curve += np.sum((stages - y[te]) ** 2, axis=1)
            staged.append(stages)
        n_iter = int(np.argmin(curve)) + 1
        n_iter = max(20, int(round(n_iter * 1.1)))

        oof = np.zeros((len(y), 3))
        for (tr, te), stages in zip(folds, staged):
            oof[te, 0] = stages[min(n_iter, max_iter) - 1]
            forest = _make_forest(0).fit(np.clip(full[tr], -1e6, 1e6), y[tr])
            oof[te, 1] = forest.predict_proba(np.clip(full[te], -1e6, 1e6))[:, 1]
            logit = _make_logit().fit(np.clip(d[tr], -1e6, 1e6), y[tr])
            oof[te, 2] = logit.predict_proba(np.clip(d[te], -1e6, 1e6))[:, 1]
        grid = _weight_grid()
        briers = [np.mean((oof @ g - y) ** 2) for g in grid]
        w = grid[int(np.argmin(briers))]
        blend = oof @ w
        platt = LogisticRegression(C=1.0, max_iter=1000)
        platt.fit(_logit(blend).reshape(-1, 1), y)
        a2, b2 = float(platt.coef_[0, 0]), float(platt.intercept_[0])
        recal = 1.0 / (1.0 + np.exp(-(a2 * _logit(blend) + b2)))
        if np.mean((recal - y) ** 2) < np.mean((blend - y) ** 2):
            a, b = a2, b2

    parts = _fit_parts(full, d, y, 5, cst, n_iter)
    return {"parts": parts, "w": np.asarray(w, dtype=np.float64), "a": a, "b": b}


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    d = _derived(x, feature_names)
    full = np.hstack([x, d])
    p = _predict_parts(model["parts"], full, d) @ model["w"]
    p = 1.0 / (1.0 + np.exp(-(model["a"] * _logit(p) + model["b"])))
    return np.clip(p, 0.0, 1.0)
