"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated features (potential-intensity headroom, recent intensity trend,
shear, moisture) are added to the raw SHIPS-style predictors. A regularized
histogram gradient-boosting model and an L2 logistic regression are fitted, and the
blend weight and boosting length are chosen by repeated stratified cross-validation on
the fitting data to minimise the Brier score. A logistic recalibration of the two
members' log-odds replaces the linear blend when it lowers held-out Brier score.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ITER_GRID = (100, 200, 400)
WEIGHT_GRID = np.linspace(0.0, 1.0, 21)
N_SEEDS = 5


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
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhmd = _col(x, names, "RHMD_h+000")
    rhlo = _col(x, names, "RHLO_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "DSST_h+000") / 10.0
    with np.errstate(invalid="ignore", divide="ignore"):
        extra = np.column_stack([
            vmpi - v0,
            (vmpi - v0) / np.maximum(vmpi, 1.0),
            v0 - v6,
            v0 - v12,
            np.where(np.isnan(v6), (v0 - v12) / 2.0, v0 - v6),
            np.log1p(np.maximum(shdc, 0.0)),
            np.log1p(np.maximum(shrd, 0.0)),
            (rhmd + rhlo) / 2.0,
            np.log1p(np.maximum(ohc, 0.0)),
            sst,
            (vmpi - v0) / (1.0 + shdc),
            v0 * (vmpi - v0),
        ])
    return np.hstack([x, extra])


def _hgb(n_iter, seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


def _logit():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def _clean(z):
    z = np.where(np.isfinite(z), z, np.nan)
    return z


def _logodds(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _stack_inputs(ph, pl):
    return np.column_stack([_logodds(ph), _logodds(pl)])


def fit(fit_x, fit_y, feature_names):
    z = _clean(_features(fit_x, feature_names))
    y = np.asarray(fit_y, dtype=int)
    n_splits = 5 if min(np.bincount(y, minlength=2)) >= 10 else 2
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=2, random_state=0)

    oof_h = {k: [] for k in ITER_GRID}
    oof_l, ys = [], []
    for tr, te in cv.split(z, y):
        ys.append(y[te])
        m = _hgb(max(ITER_GRID)).fit(z[tr], y[tr])
        stages = list(m.staged_predict_proba(z[te]))
        for k in ITER_GRID:
            oof_h[k].append(stages[k - 1][:, 1])
        oof_l.append(_logit().fit(z[tr], y[tr]).predict_proba(z[te])[:, 1])
    yy = np.concatenate(ys)
    pl = np.concatenate(oof_l)

    best = (np.inf, ITER_GRID[0], 0.5)
    for k in ITER_GRID:
        ph = np.concatenate(oof_h[k])
        for w in WEIGHT_GRID:
            s = np.mean((w * ph + (1.0 - w) * pl - yy) ** 2)
            if s < best[0]:
                best = (s, k, w)
    blend_score, n_iter, w = best

    # Logistic recalibration of the two members on held-out log-odds; kept only if it
    # beats the linear blend under a second, independent split of the out-of-fold rows.
    ph = np.concatenate(oof_h[n_iter])
    s_in = _stack_inputs(ph, pl)
    half = np.arange(len(yy)) % 2 == 0
    gain = 0.0
    for a, b in ((half, ~half), (~half, half)):
        st = LogisticRegression(C=1.0, max_iter=1000).fit(s_in[a], yy[a])
        ps = st.predict_proba(s_in[b])[:, 1]
        pb = w * ph[b] + (1.0 - w) * pl[b]
        gain += np.mean((pb - yy[b]) ** 2) - np.mean((ps - yy[b]) ** 2)
    stacker = LogisticRegression(C=1.0, max_iter=1000).fit(s_in, yy) if gain > 0 else None

    hgbs = [_hgb(n_iter, seed).fit(z, y) for seed in range(N_SEEDS)]
    logit = _logit().fit(z, y)
    return {"hgb": hgbs, "logit": logit, "w": float(w), "stacker": stacker}


def predict(model, x, feature_names):
    z = _clean(_features(x, feature_names))
    ph = np.mean([m.predict_proba(z)[:, 1] for m in model["hgb"]], axis=0)
    pl = model["logit"].predict_proba(z)[:, 1]
    if model["stacker"] is not None:
        p = model["stacker"].predict_proba(_stack_inputs(ph, pl))[:, 1]
    else:
        p = model["w"] * ph + (1.0 - model["w"]) * pl
    return np.clip(p, 0.0, 1.0)
