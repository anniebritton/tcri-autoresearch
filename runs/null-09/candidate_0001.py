"""Rapid-intensification probability: SHIPS-RII-style engineered predictors fed to an
L2 logistic regression and a shallow gradient-boosted tree model (boosting length chosen
by cross-validation), combined by a logistic stack on out-of-fold logits that both
blends and recalibrates, falling back to a linear blend if that scores better.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    """Raw columns plus physically motivated derived predictors."""
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    vmax = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    sst = _col(x, names, "NSST_h+000") / 10.0
    irsd = _col(x, names, "IRM1_p05") / 10.0
    cold = _col(x, names, "IRM1_p08")
    land = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")
    pot = vmpi - vmax
    d200 = _col(x, names, "D200_h+000") / 10.0
    epos = _col(x, names, "EPOS_h+000") / 10.0
    pw01 = _col(x, names, "PW01_h+000") / 10.0
    ir_core = _col(x, names, "IRM1_p13") / 10.0
    ir_ring = _col(x, names, "IRM1_p16") / 10.0
    ir_min = _col(x, names, "IRM1_p15") / 10.0
    ir_sd0 = _col(x, names, "IRM1_p03") / 10.0
    cold50 = _col(x, names, "IRM1_p10")
    xohc = _col(x, names, "XOHC_h+000")
    basin = _col(x, names, "basin_is_al")
    shdc_c = np.clip(shdc, 0, None)
    extra = np.column_stack([
        vmax - v12,
        vmax - v6,
        pot,
        np.clip(pot, 0, None) * np.exp(-np.clip(shdc, 0, None) / 15.0),
        shdc * vmax,
        np.log1p(np.clip(shdc, 0, None)),
        np.log1p(np.clip(shrd, 0, None)),
        rhlo * np.exp(-np.clip(shdc, 0, None) / 20.0),
        (rhlo + rhmd) / 2.0,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        irsd,
        cold,
        np.log1p(np.clip(land, 0, None)),
        vmax,
        vmax ** 2 / 100.0,
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        d200,
        epos,
        pw01,
        ir_core - ir_ring,
        ir_min,
        ir_sd0,
        cold50,
        ohc - xohc,
        (vmax - v12) * np.clip(pot, 0, None) / 100.0,
        shdc_c * basin,
        np.clip(pot, 0, None) * basin,
        cold * np.exp(-shdc_c / 20.0),
    ])
    out = np.hstack([x, extra])
    out[~np.isfinite(out)] = np.nan
    return out


def _make_lr(c):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def _make_gb(seed=0, n_iter=400):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=n_iter,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        random_state=seed,
    )


def _clip(p):
    return np.clip(p, 1e-4, 1 - 1e-4)


def _logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int).ravel()
    base = float(np.mean(y))
    if y.min() == y.max():
        return {"base": base}

    cs = [0.003, 0.01, 0.03, 0.1]
    max_iter = 400
    n_pos = int(y.sum())
    n_splits = max(2, min(5, n_pos, len(y) - n_pos))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    oof_lr = {c: np.zeros(len(y)) for c in cs}
    oof_gb = np.zeros((max_iter, len(y)))
    for tr, te in skf.split(f, y):
        for c in cs:
            oof_lr[c][te] = _make_lr(c).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        gb = _make_gb(0, max_iter).fit(f[tr], y[tr])
        for k, pk in enumerate(gb.staged_predict_proba(f[te])):
            oof_gb[k, te] = pk[:, 1]
        oof_gb[k + 1:, te] = oof_gb[k, te]

    best_c = min(cs, key=lambda c: np.mean((oof_lr[c] - y) ** 2))
    gb_brier = np.mean((oof_gb - y) ** 2, axis=1)
    n_iter = int(max(50, np.argmin(gb_brier) + 1))
    p_lr, p_gb = oof_lr[best_c], oof_gb[n_iter - 1]

    # Blend and recalibrate in one step: logistic regression on the two OOF logits.
    z = np.column_stack([_logit(p_lr), _logit(p_gb)])
    stack = LogisticRegression(C=1.0, max_iter=1000).fit(z, y)
    stack_brier = np.mean((stack.predict_proba(z)[:, 1] - y) ** 2)
    weights = np.linspace(0, 1, 11)
    briers = [np.mean((w * p_lr + (1 - w) * p_gb - y) ** 2) for w in weights]
    w = float(weights[int(np.argmin(briers))])
    use_stack = stack_brier < min(briers)

    lr = _make_lr(best_c).fit(f, y)
    gbs = [_make_gb(seed, n_iter).fit(f, y) for seed in range(5)]
    return {"base": base, "w": w, "lr": lr, "gbs": gbs,
            "stack": stack if use_stack else None}


def predict(model, x, feature_names):
    if "lr" not in model:
        return np.full(len(x), model["base"])
    f = _features(x, feature_names)
    pl = model["lr"].predict_proba(f)[:, 1]
    pg = np.mean([g.predict_proba(f)[:, 1] for g in model["gbs"]], axis=0)
    if model["stack"] is not None:
        z = np.column_stack([_logit(pl), _logit(pg)])
        return _clip(model["stack"].predict_proba(z)[:, 1])
    return _clip(model["w"] * pl + (1 - model["w"]) * pg)
