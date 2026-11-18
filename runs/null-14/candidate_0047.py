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
IR trend features (1.5 h minus 3 h image) capture deepening convection and eye clearing.
The combiner is either the weighted blend with Platt recalibration or a logistic stack
on member logits, whichever wins a nested storm-blocked cross-validation.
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


_LR_CS = (0.01, 0.03, 0.1)
_GB_CONFIGS = (
    {"learning_rate": 0.03, "max_iter": 300, "max_depth": 3, "min_samples_leaf": 40},
    {"learning_rate": 0.03, "max_iter": 200, "max_depth": 2, "min_samples_leaf": 80},
    {"learning_rate": 0.02, "max_iter": 250, "max_depth": 3, "min_samples_leaf": 120},
    {"learning_rate": 0.015, "max_iter": 600, "max_depth": 4, "min_samples_leaf": 60},
    {"learning_rate": 0.01, "max_iter": 800, "max_depth": 2, "min_samples_leaf": 100},
)


# Key physical predictors for the additive spline model: raw names, or indices into
# the derived block appended by _features (offset from the number of raw columns).
_GAM_RAW = ("init_intensity_kt", "VMPI_h+000", "SHDC_h+000", "SHRD_h+000", "RHLO_h+000",
            "RHMD_h+000", "NOHC_h+000", "NSST_h+000", "D200_h+000", "IRM1_p03",
            "IRM1_p08", "IRM1_p10", "distance_to_land_km", "init_lat")
_GAM_EXTRA = (0, 2, 3, 4, 10, 20, 21, 28)
_GAM_CS = (0.003, 0.01, 0.03)


def _gam_cols(feature_names):
    names = list(feature_names)
    cols = [names.index(n) for n in _GAM_RAW if n in names]
    return cols + [len(names) + k for k in _GAM_EXTRA]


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


def _fit_blend(members, y):
    """Simplex-grid blend weights by Brier, then an optional Platt recalibration."""
    best = (np.inf, np.array([1.0, 0.0, 0.0]))
    steps = np.linspace(0, 1, 21)
    for a in steps:
        for b in steps:
            if a + b > 1 + 1e-9:
                continue
            wv = np.array([a, b, max(0.0, 1 - a - b)])
            score = np.mean((wv @ members - y) ** 2)
            if score < best[0] - 1e-12:
                best = (score, wv)
    wv = best[1]
    blend = wv @ members
    calib = LogisticRegression(C=1.0, max_iter=1000)
    calib.fit(_logit(blend)[:, None], y)
    p_cal = calib.predict_proba(_logit(blend)[:, None])[:, 1]
    use_calib = np.mean((p_cal - y) ** 2) < np.mean((blend - y) ** 2) - 1e-5
    return wv, (calib if use_calib else None)


def _apply_blend(members, wv, calib):
    p = wv @ members
    if calib is not None:
        p = calib.predict_proba(_logit(p)[:, None])[:, 1]
    return p


def _fit_stack(members, y):
    """Logistic regression on the member logits (mildly regularised)."""
    return LogisticRegression(C=1.0, max_iter=1000).fit(_logit(members).T, y)


def _apply_stack(members, stack):
    return stack.predict_proba(_logit(members).T)[:, 1]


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
        for i, c in enumerate(_LR_CS):
            oof_lr[i, te] = _make_lr(c).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        for j, cfg in enumerate(_GB_CONFIGS):
            oof_gb[j, te] = _make_gb(cfg).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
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

    # Combiner: the simplex blend + Platt, or a logistic stack on member logits (which
    # can sharpen rare-event probabilities); chosen by storm-blocked CV on the
    # out-of-fold member predictions so neither is judged on its own fitting data.
    gc = groups[covered]
    if len(np.unique(gc)) >= n_splits:
        inner = list(GroupKFold(n_splits).split(members.T, yc, gc))
    else:
        inner = list(StratifiedKFold(n_splits, shuffle=True, random_state=1).split(members.T, yc))
    inner = [(tr, te) for tr, te in inner if yc[tr].min() != yc[tr].max()]
    err_blend, err_stack = 0.0, 0.0
    for tr, te in inner:
        wv_t, cal_t = _fit_blend(members[:, tr], yc[tr])
        err_blend += np.sum((_apply_blend(members[:, te], wv_t, cal_t) - yc[te]) ** 2)
        st = _fit_stack(members[:, tr], yc[tr])
        err_stack += np.sum((_apply_stack(members[:, te], st) - yc[te]) ** 2)
    stack = _fit_stack(members, yc) if inner and err_stack < err_blend else None
    wv, calib = _fit_blend(members, yc)
    use_calib = calib is not None
    if stack is not None:
        wv = np.ones(3)

    lr = _make_lr(_LR_CS[i]).fit(z, y) if wv[0] > 0 else None
    n_seeds = max(2, 6 // len(gb_sel))
    gbs = ([_make_gb(_GB_CONFIGS[c], seed).fit(z, y) for c in gb_sel for seed in range(n_seeds)]
           if wv[1] > 0 else [])
    gam = _make_gam(_GAM_CS[k]).fit(zg, y) if wv[2] > 0 else None
    return {"const": None, "lr": lr, "gbs": gbs, "gam": gam, "gcols": gcols,
            "wv": [float(v) for v in wv], "calib": calib if use_calib else None,
            "stack": stack}


def predict(model, x, feature_names):
    if model.get("const") is not None:
        return np.full(len(x), model["const"])
    z = _clean(_features(x, feature_names))
    wv = model["wv"]
    cols = []
    if model["lr"] is not None:
        cols.append(model["lr"].predict_proba(z)[:, 1])
    else:
        cols.append(np.zeros(len(z)))
    if model["gbs"]:
        cols.append(np.mean([g.predict_proba(z)[:, 1] for g in model["gbs"]], axis=0))
    else:
        cols.append(np.zeros(len(z)))
    if model["gam"] is not None:
        cols.append(model["gam"].predict_proba(z[:, model["gcols"]])[:, 1])
    else:
        cols.append(np.zeros(len(z)))
    m = np.stack(cols)
    if model.get("stack") is not None:
        p = _apply_stack(m, model["stack"])
    else:
        p = _apply_blend(m, np.asarray(wv), model["calib"])
    return np.clip(p, 0.001, 0.999)
