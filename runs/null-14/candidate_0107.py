"""Rapid-intensification probability: blend of logistic regression and gradient boosting.

Physically motivated derived features (intensification potential, recent intensity
trend, shear components, ocean heat) are added to the raw predictors. A regularised
logistic regression and a shallow histogram gradient-boosting model are fitted; the
logistic penalty, boosting configuration, blend weight and a Platt recalibration are
chosen by storm-blocked (basin x 10-day window) cross-validated Brier score.
Interaction terms (potential x shear, moisture, ocean heat, trend) are also derived.
The boosting member averages the top few configurations, how many chosen by CV.
A third member, an additive spline logistic model (GAM-like) on a small set of key
physical predictors, joins the blend with its weight chosen the same way.
CV also chooses whether members are pooled as probabilities or as log-odds.
IR trend features (1.5 h minus 3 h image) capture deepening convection and eye clearing.
Some boosting configs see only a curated physical subset, and CV may pick them.
The logistic member may likewise be fitted on that subset, if CV prefers it.
Some curated-subset boosting configs carry physical monotonic constraints (RI odds rise
with potential, moisture, ocean heat and recent trend; fall with shear), if CV picks them.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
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
        # Interactions: RI needs favourable conditions together, so the logit is
        # closer to multiplicative in potential, shear, moisture, ocean heat and trend.
        pot * (rhlo + rhmd) / 200.0,
        pot * np.log1p(np.clip(ohc, 0, None)),
        pot * np.log1p(np.clip(shdc, 0, None)),
        np.clip(v0 - v12, -30, 30) * np.exp(-shdc / 10.0),
        np.clip(v0 - v12, -30, 30) * pot / 100.0,
        (rhlo + rhmd) / 2.0 * np.exp(-shdc / 10.0),
        ir_sd * np.exp(-shdc / 10.0),
        # IR trend between the 3 h and 1.5 h images: deepening convection (cooling
        # cloud tops, growing cold-cloud cover) and eye clearing precede RI.
        (_col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02")) / 10.0,
        (_col(x, names, "IRM1_p16") - _col(x, names, "IRM3_p16")) / 10.0,
        (_col(x, names, "IRM1_p13") - _col(x, names, "IRM3_p13")) / 10.0,
        (_col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03")) / 10.0,
        _col(x, names, "IRM1_p08") - _col(x, names, "IRM3_p08"),
        _col(x, names, "IRM1_p10") - _col(x, names, "IRM3_p10"),
        (_col(x, names, "IRM1_p13") - _col(x, names, "IRM1_p15")) / 10.0,
    ])
    return np.column_stack([x, extra])


# Logistic settings: (C, key). key=True fits only the curated physical subset
# (see _key_cols), which drops ~100 noisy raw columns and lowers variance.
_LR_CS = ((0.01, False), (0.03, False), (0.1, False),
          (0.03, True), (0.1, True), (0.3, True))
_GB_CONFIGS = (
    {"learning_rate": 0.03, "max_iter": 300, "max_depth": 3, "min_samples_leaf": 40},
    {"learning_rate": 0.03, "max_iter": 200, "max_depth": 2, "min_samples_leaf": 80},
    {"learning_rate": 0.02, "max_iter": 250, "max_depth": 3, "min_samples_leaf": 120},
    {"learning_rate": 0.015, "max_iter": 600, "max_depth": 4, "min_samples_leaf": 60},
    {"learning_rate": 0.01, "max_iter": 800, "max_depth": 2, "min_samples_leaf": 100},
    # Configs trained on the curated physical subset only (see _key_cols): fewer noisy
    # columns to split on, which lowers variance on a small sample.
    {"learning_rate": 0.03, "max_iter": 300, "max_depth": 3, "min_samples_leaf": 40, "key": True},
    {"learning_rate": 0.02, "max_iter": 400, "max_depth": 2, "min_samples_leaf": 80, "key": True},
    # Monotone-constrained configs on the curated subset (see _mono_cst): physical sign
    # constraints rule out noisy, non-physical splits and so reduce variance.
    {"learning_rate": 0.03, "max_iter": 300, "max_depth": 3, "min_samples_leaf": 40, "key": True,
     "mono": True},
    {"learning_rate": 0.02, "max_iter": 500, "max_depth": 2, "min_samples_leaf": 60, "key": True,
     "mono": True},
)


# Key physical predictors for the additive spline model: raw names, or indices into
# the derived block appended by _features (offset from the number of raw columns).
_GAM_RAW = ("init_intensity_kt", "VMPI_h+000", "SHDC_h+000", "SHRD_h+000", "RHLO_h+000",
            "RHMD_h+000", "NOHC_h+000", "NSST_h+000", "D200_h+000", "IRM1_p03",
            "IRM1_p08", "IRM1_p10", "distance_to_land_km", "init_lat")
_GAM_EXTRA = (0, 2, 3, 4, 10, 20, 21, 28)
_GAM_CS = (0.003, 0.01, 0.03)
_N_EXTRA = 34


def _gam_cols(feature_names):
    names = list(feature_names)
    cols = [names.index(n) for n in _GAM_RAW if n in names]
    return cols + [len(names) + k for k in _GAM_EXTRA]


_KEY_RAW = _GAM_RAW + ("SHGC_h+000", "RHHI_h+000", "PENV_h+000", "T200_h+000", "Z850_h+000",
                       "IRM1_p02", "IRM1_p13", "IRM1_p16", "CFLX_h+000", "intensity_6h_before_kt",
                       "intensity_12h_before_kt", "basin_is_al", "day_of_year")


def _key_cols(feature_names):
    """Curated subset: key raw predictors plus every derived feature."""
    names = list(feature_names)
    cols = [names.index(n) for n in dict.fromkeys(_KEY_RAW) if n in names]
    return cols + [len(names) + k for k in range(_N_EXTRA)]


# Physical signs of the RI response: +1 favours RI, -1 opposes it. Raw names map to
# signs; derived-block indices (see _features) likewise.
_MONO_RAW = {"VMPI_h+000": 1, "SHDC_h+000": -1, "SHRD_h+000": -1, "RHLO_h+000": 1,
             "RHMD_h+000": 1, "NOHC_h+000": 1, "NSST_h+000": 1, "D200_h+000": 1}
_MONO_EXTRA = {0: 1, 1: 1, 3: 1, 4: 1, 8: -1, 9: -1, 10: 1, 11: 1, 12: 1, 13: 1, 20: 1, 21: 1}


def _mono_cst(feature_names):
    """Monotonic constraint vector aligned with _key_cols."""
    names = list(feature_names)
    cst = [_MONO_RAW.get(n, 0) for n in dict.fromkeys(_KEY_RAW) if n in names]
    return cst + [_MONO_EXTRA.get(k, 0) for k in range(_N_EXTRA)]


def _make_gam(c=0.01):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="linear"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _make_lr(c=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


def _gb_cols(cfg, feature_names, n_cols):
    return _key_cols(feature_names) if cfg.get("key") else list(range(n_cols))


def _lr_cols(key, feature_names, n_cols):
    return _key_cols(feature_names) if key else list(range(n_cols))


def _make_gb(cfg, feature_names, seed=0):
    mono = _mono_cst(feature_names) if cfg.get("mono") else None
    cfg = {k: v for k, v in cfg.items() if k not in ("key", "mono")}
    return HistGradientBoostingClassifier(
        monotonic_cst=mono,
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


def _pool(s, log_pool):
    """Map a weighted member sum back to a probability (sigmoid if log-odds pooled)."""
    return 1.0 / (1.0 + np.exp(-s)) if log_pool else s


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
    oof_gam = np.zeros((len(_GAM_CS), len(y)))
    gcols = _gam_cols(feature_names)
    zg = z[:, gcols]
    for tr, te in splits:
        for k, c in enumerate(_GAM_CS):
            oof_gam[k, te] = _make_gam(c).fit(zg[tr], y[tr]).predict_proba(zg[te])[:, 1]
        for i, (c, key) in enumerate(_LR_CS):
            zl = z[:, _lr_cols(key, feature_names, z.shape[1])]
            oof_lr[i, te] = _make_lr(c).fit(zl[tr], y[tr]).predict_proba(zl[te])[:, 1]
        for j, cfg in enumerate(_GB_CONFIGS):
            zc = z[:, _gb_cols(cfg, feature_names, z.shape[1])]
            gb = _make_gb(cfg, feature_names).fit(zc[tr], y[tr])
            oof_gb[j, te] = gb.predict_proba(zc[te])[:, 1]
    covered = np.zeros(len(y), dtype=bool)
    for _, te in splits:
        covered[te] = True
    yc = y[covered]

    # Pick each member's setting by its own CV Brier, then blend weights on a simplex grid.
    def _brier(p):
        return np.mean((p[covered] - yc) ** 2)

    i = int(np.argmin([_brier(p) for p in oof_lr]))
    k = int(np.argmin([_brier(p) for p in oof_gam]))
    # Boosting member: average of the top-m configurations by CV Brier, m chosen by CV,
    # which trades a little bias for lower variance than a single selected config.
    gb_order = np.argsort([_brier(p) for p in oof_gb])
    gb_scores = [_brier(oof_gb[gb_order[:m]].mean(axis=0)) for m in range(1, 4)]
    gb_sel = [int(c) for c in gb_order[:int(np.argmin(gb_scores)) + 1]]
    oof_gb_avg = oof_gb[gb_sel].mean(axis=0)
    members = np.stack([oof_lr[i, covered], oof_gb_avg[covered], oof_gam[k, covered]])
    # Pool either probabilities (linear) or log-odds (logarithmic), chosen by CV Brier:
    # log-odds pooling is sharper where members agree, which can suit rare events.
    pooled = {False: members, True: _logit(members)}
    best = (np.inf, np.array([1.0, 0.0, 0.0]), False)
    steps = np.linspace(0, 1, 21)
    for log_pool in (False, True):
        for a in steps:
            for b in steps:
                if a + b > 1 + 1e-9:
                    continue
                wv = np.array([a, b, max(0.0, 1 - a - b)])
                score = np.mean((_pool(wv @ pooled[log_pool], log_pool) - yc) ** 2)
                if score < best[0] - 1e-12:
                    best = (score, wv, log_pool)
    _, wv, log_pool = best

    # Platt recalibration of the blended out-of-fold probability.
    blend = _pool(wv @ pooled[log_pool], log_pool)
    calib = LogisticRegression(C=1.0, max_iter=1000)
    calib.fit(_logit(blend)[:, None], yc)
    p_cal = calib.predict_proba(_logit(blend)[:, None])[:, 1]
    use_calib = np.mean((p_cal - yc) ** 2) < np.mean((blend - yc) ** 2) - 1e-5

    lr_cols = _lr_cols(_LR_CS[i][1], feature_names, z.shape[1])
    lr = _make_lr(_LR_CS[i][0]).fit(z[:, lr_cols], y) if wv[0] > 0 else None
    n_seeds = max(2, 6 // len(gb_sel))
    gbs = []
    if wv[1] > 0:
        for c in gb_sel:
            cols = _gb_cols(_GB_CONFIGS[c], feature_names, z.shape[1])
            gbs += [(cols, _make_gb(_GB_CONFIGS[c], feature_names, seed).fit(z[:, cols], y))
                    for seed in range(n_seeds)]
    gam = _make_gam(_GAM_CS[k]).fit(zg, y) if wv[2] > 0 else None
    return {"const": None, "lr": lr, "lr_cols": lr_cols, "gbs": gbs, "gam": gam, "gcols": gcols,
            "wv": [float(v) for v in wv], "log_pool": bool(log_pool),
            "calib": calib if use_calib else None}


def predict(model, x, feature_names):
    if model.get("const") is not None:
        return np.full(len(x), model["const"])
    z = _clean(_features(x, feature_names))
    wv = model["wv"]
    log_pool = model.get("log_pool", False)
    tr = _logit if log_pool else (lambda q: q)
    p = np.zeros(len(z))
    if model["lr"] is not None:
        p += wv[0] * tr(model["lr"].predict_proba(z[:, model["lr_cols"]])[:, 1])
    if model["gbs"]:
        p += wv[1] * tr(np.mean([g.predict_proba(z[:, cols])[:, 1]
                                 for cols, g in model["gbs"]], axis=0))
    if model["gam"] is not None:
        p += wv[2] * tr(model["gam"].predict_proba(z[:, model["gcols"]])[:, 1])
    p = _pool(p, log_pool)
    if model["calib"] is not None:
        p = model["calib"].predict_proba(_logit(p)[:, None])[:, 1]
    return np.clip(p, 0.001, 0.999)
