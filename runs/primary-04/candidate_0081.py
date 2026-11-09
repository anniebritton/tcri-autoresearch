"""Rapid-intensification probability: regularized logistic regression on SHIPS-RII-style
engineered predictors, a spline-additive logistic model on the core RII predictors, and a
seed-bagged shallow gradient-boosted tree model, combined by a
logistic stacker fit on out-of-fold predictions. The two GOES IR blocks are merged into one
gap-filled set of inner-core predictors. The boosting length is chosen by
cross-validated early stopping and the final trees are refit on all rows.

Each row's prediction depends only on that row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler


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
    # One consistent IR block: the 1.5 h image where present, else the 3 h image.
    ir = []
    for k in range(2, 18):
        a = _col(x, names, "IRM1_p%02d" % k)
        ir.append(np.where(np.isfinite(a), a, _col(x, names, "IRM3_p%02d" % k)))
    ir = np.column_stack(ir)
    ir_missing = np.isnan(ir[:, 0]).astype(float)
    # IR trend over the ~1.5 h between the two images (NaN unless both exist):
    # inner-core mean, cold-cloud cover, and eye-eyewall contrast.
    def _ir_trend(k):
        return _col(x, names, "IRM1_p%02d" % k) - _col(x, names, "IRM3_p%02d" % k)
    ir_trend = np.column_stack([
        _ir_trend(2) / 10.0, _ir_trend(13) / 10.0, _ir_trend(16) / 10.0,
        _ir_trend(9), _ir_trend(11), (_ir_trend(12) - _ir_trend(15)) / 10.0,
    ])
    shgc = _col(x, names, "SHGC_h+000") / 10.0
    divc = _col(x, names, "DIVC_h+000")
    vvav = _col(x, names, "VVAV_h+000")
    penc = _col(x, names, "PENC_h+000")
    e000 = _col(x, names, "E000_h+000") / 10.0
    nd26 = _col(x, names, "ND26_h+000")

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
        ir, ir_missing, shgc, divc, vvav, penc, e000, nd26,
        (ir[:, 10] - ir[:, 13]) / 10.0, ohc * (sst > 26).astype(float),
        ir_trend, dv6 - (dv12 - dv6),
    ])
    return eng, np.column_stack([x, eng])


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _make_gbm(seed, n_iter=None):
    """Early-stopped on an internal split when n_iter is None, else fixed-length on all rows."""
    if n_iter is None:
        return HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=600, max_leaf_nodes=8, min_samples_leaf=40,
            l2_regularization=1.0, max_features=0.5, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=40, scoring="loss",
            random_state=seed,
        )
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=n_iter, max_leaf_nodes=8, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.5, early_stopping=False, random_state=seed,
    )


def _make_logit(c):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c[0], solver="saga", l1_ratio=c[1],
                           max_iter=3000, tol=1e-3),
    )


# Core SHIPS-RII-style predictors (indices into the engineered block) given smooth
# per-predictor spline effects, and binary flags entered linearly.
_GAM_CONT = (0, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 28, 29)
_GAM_BIN = (6, 22, 23, 50)


def _make_gam(c):
    """Additive logistic model: quantile-scaled cubic splines per core predictor."""
    splines = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileTransformer(n_quantiles=200, output_distribution="uniform"),
        SplineTransformer(n_knots=5, degree=3, knots="uniform"),
    )
    return make_pipeline(
        ColumnTransformer([
            ("spl", splines, list(_GAM_CONT)),
            ("bin", SimpleImputer(strategy="constant", fill_value=0.0,
                                  keep_empty_features=True), list(_GAM_BIN)),
        ]),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


_SEEDS = tuple(range(10))


def fit(fit_x, fit_y, feature_names):
    """Logistic + spline GAM + seed-bagged GBM, blended by a stacker fit on out-of-fold logits."""
    y = np.asarray(fit_y).astype(int)
    n_raw = np.asarray(fit_x).shape[1]
    eng, full = _features(fit_x, feature_names)
    lin_x = np.column_stack([eng, full[:, :n_raw]])

    cv_logit = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_brier_score",
                             solver="saga", l1_ratios=[0.0, 0.5, 1.0],
                             max_iter=3000, tol=1e-3),
    )
    cv_logit.fit(lin_x, y)
    c_best = (float(np.ravel(cv_logit[-1].C_)[0]), float(np.ravel(cv_logit[-1].l1_ratio_)[0]))
    logit = _make_logit(c_best).fit(lin_x, y)
    gam_scores = []
    gam_cs = np.logspace(-3, 0, 7)
    for c in gam_cs:
        pr = np.zeros(len(y))
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=2).split(eng, y):
            pr[te] = _make_gam(c).fit(eng[tr], y[tr]).predict_proba(eng[te])[:, 1]
        gam_scores.append(np.mean((pr - y) ** 2))
    c_gam = float(gam_cs[int(np.argmin(gam_scores))])
    gam = _make_gam(c_gam).fit(eng, y)
    oof = np.zeros((len(y), 3))
    n_iters = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in folds.split(full, y):
        lm = _make_logit(c_best).fit(lin_x[tr], y[tr])
        oof[te, 0] = lm.predict_proba(lin_x[te])[:, 1]
        gp = []
        for s in _SEEDS[:3]:
            g = _make_gbm(s).fit(full[tr], y[tr])
            # sklearn keeps the patience iterations, so the best length is 40 fewer.
            n_iters.append(g.n_iter_ if g.n_iter_ >= 600 else max(g.n_iter_ - 40, 1))
            gp.append(g.predict_proba(full[te])[:, 1])
        oof[te, 1] = np.mean(gp, axis=0)
        oof[te, 2] = _make_gam(c_gam).fit(eng[tr], y[tr]).predict_proba(eng[te])[:, 1]
    stacker = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof), y)
    # Final blend weights chosen on out-of-fold Brier, using a cross-fitted stacker so
    # its out-of-fold predictions are honest.
    oof_stack = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=1).split(oof, y):
        st = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof[tr]), y[tr])
        oof_stack[te] = st.predict_proba(_logit(oof[te]))[:, 1]
    cands = np.column_stack([oof_stack, oof])
    weights, best = (0.4, 0.2, 0.2, 0.2), np.inf
    grid = np.linspace(0.0, 1.0, 21)
    for a in grid:
        for b in grid[grid <= 1.0 - a + 1e-9]:
            for c in grid[grid <= 1.0 - a - b + 1e-9]:
                w = (a, b, c, max(1.0 - a - b - c, 0.0))
                score = np.mean((cands @ np.array(w) - y) ** 2)
                if score < best - 1e-12:
                    weights, best = w, score
    # Refit on every row (no held-out early-stopping split) for the CV-chosen length,
    # scaled up slightly because the full set is larger than each training fold.
    n_full = max(20, int(round(1.15 * float(np.median(n_iters)))))
    gbms = [_make_gbm(s, n_full).fit(full, y) for s in _SEEDS]
    return {"logit": logit, "gbms": gbms, "gam": gam, "stacker": stacker, "n_raw": n_raw,
            "weights": weights}


def predict(model, x, feature_names):
    eng, full = _features(x, feature_names)
    lin_x = np.column_stack([eng, full[:, : model["n_raw"]]])
    p_lin = model["logit"].predict_proba(lin_x)[:, 1]
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    p_gam = model["gam"].predict_proba(eng)[:, 1]
    z = _logit(np.column_stack([p_lin, p_gbm, p_gam]))
    p_stack = model["stacker"].predict_proba(z)[:, 1]
    w = model["weights"]
    p = w[0] * p_stack + w[1] * p_lin + w[2] * p_gbm + w[3] * p_gam
    return np.clip(p, 0.0, 1.0)
