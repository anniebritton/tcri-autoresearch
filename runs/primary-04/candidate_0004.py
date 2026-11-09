"""Rapid-intensification probability: regularized logistic regression on SHIPS-RII-style
engineered predictors and a seed-bagged shallow gradient-boosted tree model, combined by a
logistic stacker fit on out-of-fold predictions. The tree shape is chosen by out-of-fold
Brier score, the boosting length by cross-validated early stopping, and the final trees
are refit on all rows.

Each row's prediction depends only on that row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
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
    shtd = np.deg2rad(_col(x, names, "SHTD_h+000"))
    doy = _col(x, names, "day_of_year")
    basin = _col(x, names, "basin_is_al")
    irmean = _col(x, names, "IRM1_p02") / 10.0
    irmean = np.where(np.isfinite(irmean), irmean, _col(x, names, "IRM3_p02") / 10.0)
    rhhi = _col(x, names, "RHHI_h+000")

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
        np.sin(shtd), np.cos(shtd), np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25), irmean, rhhi,
        shrd * basin, pot * basin, shrd * pot / 100.0, rhmd * pot / 100.0,
    ])
    return eng, np.column_stack([x, eng])


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# Candidate tree shapes (max_leaf_nodes, min_samples_leaf, l2_regularization); the one
# with the lowest out-of-fold Brier score is used for the final model.
_GBM_CONFIGS = ((8, 40, 1.0), (4, 60, 1.0), (16, 60, 3.0))


def _make_gbm(seed, cfg, n_iter=None):
    """Early-stopped on an internal split when n_iter is None, else fixed-length on all rows."""
    leaves, min_leaf, l2 = cfg
    if n_iter is None:
        return HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=600, max_leaf_nodes=leaves, min_samples_leaf=min_leaf,
            l2_regularization=l2, max_features=0.5, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=40, scoring="loss",
            random_state=seed,
        )
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=n_iter, max_leaf_nodes=leaves, min_samples_leaf=min_leaf,
        l2_regularization=l2, max_features=0.5, early_stopping=False, random_state=seed,
    )


def _make_logit(c):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=5000),
    )


_SEEDS = (0, 1, 2, 3, 4)


def fit(fit_x, fit_y, feature_names):
    """Logistic + seed-bagged GBM, blended by a stacker fit on out-of-fold logits."""
    y = np.asarray(fit_y).astype(int)
    n_raw = np.asarray(fit_x).shape[1]
    eng, full = _features(fit_x, feature_names)
    lin_x = np.column_stack([eng, full[:, :n_raw]])

    cv_logit = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 12), cv=5, scoring="neg_brier_score",
                             max_iter=5000),
    )
    cv_logit.fit(lin_x, y)
    c_best = float(np.ravel(cv_logit[-1].C_)[0])
    logit = _make_logit(c_best).fit(lin_x, y)
    oof_lin = np.zeros(len(y))
    oof_gbm = np.zeros((len(_GBM_CONFIGS), len(y)))
    n_iters = [[] for _ in _GBM_CONFIGS]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in folds.split(full, y):
        lm = _make_logit(c_best).fit(lin_x[tr], y[tr])
        oof_lin[te] = lm.predict_proba(lin_x[te])[:, 1]
        for k, cfg in enumerate(_GBM_CONFIGS):
            gp = []
            for s in _SEEDS[:3]:
                g = _make_gbm(s, cfg).fit(full[tr], y[tr])
                # sklearn keeps the patience iterations, so the best length is 40 fewer.
                n_iters[k].append(g.n_iter_ if g.n_iter_ >= 600 else max(g.n_iter_ - 40, 1))
                gp.append(g.predict_proba(full[te])[:, 1])
            oof_gbm[k, te] = np.mean(gp, axis=0)
    best = int(np.argmin(np.mean((oof_gbm - y) ** 2, axis=1)))
    cfg = _GBM_CONFIGS[best]
    oof = np.column_stack([oof_lin, oof_gbm[best]])
    stacker = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof), y)
    # Refit on every row (no held-out early-stopping split) for the CV-chosen length,
    # scaled up slightly because the full set is larger than each training fold.
    n_full = max(20, int(round(1.15 * float(np.median(n_iters[best])))))
    gbms = [_make_gbm(s, cfg, n_full).fit(full, y) for s in _SEEDS]
    return {"logit": logit, "gbms": gbms, "stacker": stacker, "n_raw": n_raw}


def predict(model, x, feature_names):
    eng, full = _features(x, feature_names)
    lin_x = np.column_stack([eng, full[:, : model["n_raw"]]])
    p_lin = model["logit"].predict_proba(lin_x)[:, 1]
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    z = _logit(np.column_stack([p_lin, p_gbm]))
    p_stack = model["stacker"].predict_proba(z)[:, 1]
    p = 0.5 * p_stack + 0.25 * p_lin + 0.25 * p_gbm
    return np.clip(p, 0.0, 1.0)
