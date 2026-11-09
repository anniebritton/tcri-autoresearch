"""Rapid-intensification probability: regularized logistic regression on SHIPS-RII-style
engineered predictors and a seed-bagged shallow gradient-boosted tree model, combined by a
logistic stacker fit on out-of-fold predictions. The two GOES IR blocks are merged into one
gap-filled set of inner-core predictors. Cross-validation is grouped by pseudo-storm
(rows near in time and position), the boosting length is chosen on held-out storm
folds, and the final trees are refit on all rows.

Each row's prediction depends only on that row and the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold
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


_SEEDS = tuple(range(10))
_MAX_ITER = 600


def _storm_groups(x, feature_names):
    """Pseudo-storm ids for grouped cross-validation.

    Two rows are linked when they are within a day and ~3 degrees of each other and
    one's 6 h or 12 h prior intensity equals the other's initial intensity, as for
    consecutive fixes of one cyclone. Those near-duplicates leak when split across
    folds and favour over-fitted settings. Falls back to one group per row if the
    linking chains into implausibly large groups.
    """
    names = list(feature_names)
    doy = _col(x, names, "day_of_year")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    n = len(doy)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    idx = np.where(np.isfinite(doy) & np.isfinite(lat) & np.isfinite(lon))[0]
    idx = idx[np.argsort(doy[idx], kind="stable")]
    for a in range(len(idx)):
        i = idx[a]
        b = a + 1
        while b < len(idx) and doy[idx[b]] - doy[i] <= 1.0:
            j = idx[b]
            b += 1
            dlon = (lon[j] - lon[i]) * np.cos(np.deg2rad(0.5 * (lat[i] + lat[j])))
            if (lat[j] - lat[i]) ** 2 + dlon ** 2 > 9.0:
                continue
            if not (v6[j] == v0[i] or v12[j] == v0[i] or v6[i] == v0[j] or v12[i] == v0[j]):
                continue
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    groups = np.array([find(i) for i in range(n)])
    if np.bincount(groups).max() > max(60, 0.05 * n):
        return np.arange(n)
    return groups


def fit(fit_x, fit_y, feature_names):
    """Logistic + seed-bagged GBM, blended by a stacker fit on out-of-fold logits.

    All cross-validation is grouped by pseudo-storm so that tuning is honest.
    """
    y = np.asarray(fit_y).astype(int)
    n_raw = np.asarray(fit_x).shape[1]
    eng, full = _features(fit_x, feature_names)
    lin_x = np.column_stack([eng, full[:, :n_raw]])
    groups = _storm_groups(np.asarray(fit_x, dtype=np.float64), feature_names)

    def splits(seed):
        return list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                    .split(lin_x, y, groups))

    folds = splits(0)
    cv_logit = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=folds, scoring="neg_brier_score",
                             solver="saga", l1_ratios=[0.0, 0.5, 1.0],
                             max_iter=3000, tol=1e-3),
    )
    cv_logit.fit(lin_x, y)
    c_best = (float(np.ravel(cv_logit[-1].C_)[0]), float(np.ravel(cv_logit[-1].l1_ratio_)[0]))
    logit = _make_logit(c_best).fit(lin_x, y)
    oof = np.zeros((len(y), 2))
    # Boosting length chosen on the held-out storm folds: staged predictions of the
    # seed-bagged model give the out-of-fold Brier score at every length.
    staged = []
    curve = np.zeros(_MAX_ITER)
    for tr, te in folds:
        lm = _make_logit(c_best).fit(lin_x[tr], y[tr])
        oof[te, 0] = lm.predict_proba(lin_x[te])[:, 1]
        stage = np.zeros((_MAX_ITER, len(te)))
        for s in _SEEDS[:3]:
            g = _make_gbm(s, _MAX_ITER).fit(full[tr], y[tr])
            for k, pr in enumerate(g.staged_predict_proba(full[te])):
                stage[k] += pr[:, 1] / 3.0
        curve += ((stage - y[te][None, :]) ** 2).sum(axis=1)
        staged.append(stage)
    n_best = int(np.argmin(curve)) + 1
    for (tr, te), stage in zip(folds, staged):
        oof[te, 1] = stage[n_best - 1]
    del staged
    stacker = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof), y)
    # Final blend weights chosen on out-of-fold Brier, using a cross-fitted stacker so
    # its out-of-fold predictions are honest.
    oof_stack = np.zeros(len(y))
    for tr, te in splits(1):
        st = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(oof[tr]), y[tr])
        oof_stack[te] = st.predict_proba(_logit(oof[te]))[:, 1]
    cands = np.column_stack([oof_stack, oof[:, 0], oof[:, 1]])
    weights, best = (0.5, 0.25, 0.25), np.inf
    grid = np.linspace(0.0, 1.0, 21)
    for a in grid:
        for b in grid[grid <= 1.0 - a + 1e-9]:
            w = (a, b, max(1.0 - a - b, 0.0))
            score = np.mean((cands @ np.array(w) - y) ** 2)
            if score < best - 1e-12:
                weights, best = w, score
    # Refit on every row for the CV-chosen length, scaled up slightly because the full
    # set is larger than each training fold.
    n_full = max(20, int(round(1.15 * n_best)))
    gbms = [_make_gbm(s, n_full).fit(full, y) for s in _SEEDS]
    return {"logit": logit, "gbms": gbms, "stacker": stacker, "n_raw": n_raw,
            "weights": weights}


def predict(model, x, feature_names):
    eng, full = _features(x, feature_names)
    lin_x = np.column_stack([eng, full[:, : model["n_raw"]]])
    p_lin = model["logit"].predict_proba(lin_x)[:, 1]
    p_gbm = np.mean([g.predict_proba(full)[:, 1] for g in model["gbms"]], axis=0)
    z = _logit(np.column_stack([p_lin, p_gbm]))
    p_stack = model["stacker"].predict_proba(z)[:, 1]
    w = model.get("weights", (0.5, 0.25, 0.25))
    p = w[0] * p_stack + w[1] * p_lin + w[2] * p_gbm
    return np.clip(p, 0.0, 1.0)
