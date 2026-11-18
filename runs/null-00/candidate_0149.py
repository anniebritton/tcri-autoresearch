"""Rapid-intensification probability: blend of a regularised logistic regression on
SHIPS-RII-style engineered predictors, a gradient-boosted tree model, an
extra-trees model and a random-forest model on all columns, plus a small
weight-decayed neural network and a spline additive logistic model on the
engineered predictors.

The blend weights, the boosted-tree iteration count, the logistic regularisation
strength, the extra-trees and random-forest leaf sizes and whether
the boosted trees obey physical
monotone constraints are chosen by minimising
out-of-fold Brier score under storm-blocked cross-validation (folds split by basin and
date block, so consecutive fixes of one storm never straddle a fold). The blended
probability is then recalibrated with a Platt slope and intercept fitted on the same
storm-held-out predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
from scipy.optimize import minimize


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineered(x, feature_names):
    names = list(feature_names)

    def c(n):
        return _col(x, names, n)

    vmax = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    dv12 = vmax - v12
    dv6 = vmax - v6
    dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
    vmpi = c("VMPI_h+000")
    pot = vmpi - vmax
    shdc = c("SHDC_h+000") / 10.0
    shrd = c("SHRD_h+000") / 10.0
    shear = np.where(np.isnan(shdc), shrd, shdc)
    feats = [
        vmax,
        vmax ** 2 / 100.0,
        dv12,
        dv6,
        pot,
        vmpi,
        shear,
        np.log1p(np.clip(shear, 0, None)),
        c("SHRS_h+000") / 10.0,
        c("SHGC_h+000") / 10.0,
        c("RHLO_h+000"),
        c("RHMD_h+000"),
        c("RHHI_h+000"),
        c("D200_h+000"),
        c("Z850_h+000"),
        c("TWAC_h+000") / 10.0,
        c("TWXC_h+000") / 10.0,
        c("NOHC_h+000"),
        c("COHC_h+000"),
        c("NSST_h+000") / 10.0,
        c("DSST_h+000") / 10.0,
        c("EPOS_h+000") / 10.0,
        c("ENEG_h+000") / 10.0,
        c("T200_h+000") / 10.0,
        c("U200_h+000") / 10.0,
        c("VVAV_h+000") / 100.0,
        c("PW01_h+000") / 10.0,
        c("PW08_h+000") / 10.0,
        c("PW19_h+000"),
        c("IRM1_p03") / 10.0,
        c("IRM1_p04") / 10.0,
        c("IRM1_p02") / 10.0,
        c("IRM1_p09"),
        c("IRM1_p11"),
        c("IRM1_p13") / 10.0,
        c("IRM1_p15") / 10.0,
        c("IRM1_p16") / 10.0,
        c("IRM1_p13") / 10.0 - c("IRM1_p16") / 10.0,
        c("IRM1_p02") / 10.0 - c("IRM3_p02") / 10.0,
        c("IRM1_p09") - c("IRM3_p09"),
        c("init_lat"),
        np.abs(c("init_lat")),
        c("basin_is_al"),
        np.log1p(np.clip(c("distance_to_land_km"), 0, None)),
        np.cos(2 * np.pi * (c("day_of_year") - 250.0) / 365.25),
        pot * (vmax < 60),
        shear * c("basin_is_al"),
        # additional RII-style predictors: inner-core cold-cloud coverage,
        # moisture, upper-level outflow, land proximity and shear direction
        c("IRM1_p08"),
        c("IRM1_p10"),
        c("IRM1_p05") / 10.0,
        c("PW02_h+000") / 10.0,
        c("CFLX_h+000"),
        c("O500_h+000"),
        c("REFC_h+000"),
        c("G200_h+000") / 10.0,
        c("PENV_h+000") / 10.0,
        c("XOHC_h+000"),
        c("NOHC_h+000") - c("XOHC_h+000"),
        np.sin(np.deg2rad(c("SDDC_h+000"))),
        np.cos(np.deg2rad(c("SDDC_h+000"))),
        np.clip(c("distance_to_land_km"), None, 500.0) / 100.0,
        shear * pot / 100.0,
        dv12 * (vmax < 90),
        # intensity relative to potential, storm-scale moisture and ocean
        # structure, and a low-shear/moist-core interaction
        vmax / np.where(vmpi > 0, vmpi, np.nan),
        c("PW21_h+000") / 10.0,
        c("PW20_h+000") / 10.0,
        c("IRM1_p06"),
        c("IRM1_p07"),
        c("IRM1_p11") - c("IRM3_p11"),
        c("NDML_h+000"),
        c("ND26_h+000"),
        c("HE07_h+000") / 10.0,
        c("T150_h+000") / 10.0,
        c("TGRD_h+000") / 10.0,
        c("RHMD_h+000") * (shear < 10),
        # inner-core structure and its recent evolution: eye warmth, contrast
        # between the eye and the coldest surrounding ring, 1.5-3 h trends in
        # cold-cloud coverage and core symmetry, and vortex-scale organisation
        c("IRM1_p12") / 10.0,
        c("IRM1_p12") / 10.0 - c("IRM1_p15") / 10.0,
        c("IRM1_p13") / 10.0 - c("IRM3_p13") / 10.0,
        c("IRM1_p10") - c("IRM3_p10"),
        c("IRM1_p03") / 10.0 - c("IRM3_p03") / 10.0,
        c("IRM1_p17"),
        c("SHRG_h+000") / 10.0,
        c("V850_h+000") / 10.0 - c("V500_h+000") / 10.0,
        c("DIVC_h+000"),
        c("NTMX_h+000") / 10.0 - c("NSST_h+000") / 10.0,
        c("PW11_h+000") / 10.0,
        pot * c("RHMD_h+000") / 100.0,
        dv12 * (shear < 15),
        # storm position and analysed vortex misalignment, deep-layer shear
        # heading, saturated instability, low-level moisture and SST anomaly
        c("init_lon"),
        np.hypot(
            c("TLAT_h+000") / 10.0 - c("init_lat"),
            (c("init_lon") + c("TLON_h+000") / 10.0) * np.cos(np.deg2rad(c("init_lat"))),
        ),
        np.sin(np.deg2rad(c("SHTD_h+000"))),
        np.cos(np.deg2rad(c("SHTD_h+000"))),
        c("EPSS_h+000") / 10.0,
        c("ENSS_h+000") / 10.0,
        c("E000_h+000") / 10.0,
        c("R000_h+000"),
        c("O700_h+000"),
        c("VMFX_h+000") / 100.0,
        c("NSST_h+000") / 10.0 - c("CSST_h+000") / 10.0,
        c("IRM1_p14"),
        c("IRM1_p14") - c("IRM3_p14"),
    ]
    out = np.column_stack(feats)
    out[~np.isfinite(out)] = np.nan
    return out


def _tree_input(x, feature_names):
    e = _engineered(x, feature_names)
    raw = np.asarray(x, dtype=np.float64).copy()
    raw[~np.isfinite(raw)] = np.nan
    return np.hstack([raw, e])


def _make_lr(C=0.05):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=5000),
    )


def _clip4(z):
    return np.clip(z, -4.0, 4.0)


def _make_gam(C=0.01):
    """Additive logistic model: cubic splines on each standardised predictor."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        FunctionTransformer(_clip4),
        SplineTransformer(n_knots=5, degree=3, extrapolation="linear"),
        LogisticRegression(C=C, max_iter=5000),
    )


# physically signed predictors for the boosted trees: rapid intensification
# becomes more likely with recent intensification, intensification potential
# and mid-level moisture, and less likely with vertical shear
_MONO_RAW = {"SHDC_h+000": -1, "SHRD_h+000": -1, "RHMD_h+000": 1, "RHLO_h+000": 1}
_MONO_ENG = {2: 1, 3: 1, 4: 1, 6: -1, 7: -1, 11: 1}


def _monotone(names):
    names = list(names)
    raw = [_MONO_RAW.get(n, 0) for n in names]
    n_eng = _engineered(np.zeros((1, len(names))), names).shape[1]
    eng = [_MONO_ENG.get(i, 0) for i in range(n_eng)]
    return np.array(raw + eng, dtype=int)


def _make_gb(seed=0, n_iter=None, mono=None):
    if n_iter is not None:
        return HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=int(n_iter),
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            monotonic_cst=mono,
            early_stopping=False,
            random_state=seed,
        )
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        monotonic_cst=mono,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
    )


def _make_et(seed=0, leaf=15, n_trees=1000):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=n_trees,
            min_samples_leaf=leaf,
            max_features=0.3,
            n_jobs=-1,
            random_state=seed,
        ),
    )


def _make_rf(seed=0, leaf=10, n_trees=1000):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=n_trees,
            min_samples_leaf=leaf,
            max_features=0.2,
            max_samples=0.7,
            n_jobs=-1,
            random_state=seed,
        ),
    )


def _make_mlp(seed=0, alpha=1.0):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32,),
            alpha=alpha,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=seed,
        ),
    )


class _MLPBag:
    """Seed-averaged small neural networks on the engineered predictors."""

    def __init__(self, alpha, n_seeds):
        self.alpha = alpha
        self.n_seeds = n_seeds

    def fit(self, xe, y):
        self.ms = [_make_mlp(s, self.alpha).fit(xe, y) for s in range(self.n_seeds)]
        return self

    def predict_proba1(self, xe):
        return np.mean([m.predict_proba(xe)[:, 1] for m in self.ms], axis=0)


def _blend_weights(oof, y):
    """Simplex weights minimising out-of-fold Brier."""
    k = oof.shape[0]

    def loss(w):
        return np.mean((w @ oof - y) ** 2)

    res = minimize(
        loss,
        np.full(k, 1.0 / k),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w = np.clip(res.x, 0.0, None) if res.success else np.full(k, 1.0 / k)
    return w / w.sum()


class Model:
    def __init__(self, lr, gbs, et, rf, mlp, w, names, cal=(1.0, 0.0), gam=None):
        self.gam = gam
        self.cal = tuple(float(v) for v in cal)
        self.lr = lr
        self.gbs = gbs
        self.et = et
        self.rf = rf
        self.mlp = mlp
        self.w = np.asarray(w, dtype=np.float64)
        self.names = list(names)

    def predict(self, x):
        xe = _engineered(x, self.names)
        p_lr = self.lr.predict_proba(xe)[:, 1]
        t = _tree_input(x, self.names)
        p_gb = np.mean([g.predict_proba(t)[:, 1] for g in self.gbs], axis=0)
        p_et = self.et.predict_proba(t)[:, 1]
        p_rf = self.rf.predict_proba(t)[:, 1]
        p_mlp = self.mlp.predict_proba1(xe) if self.mlp is not None else p_lr
        p_gam = self.gam.predict_proba(xe)[:, 1] if self.gam is not None else p_lr
        p = self.w @ np.vstack([p_lr, p_gb, p_et, p_rf, p_mlp, p_gam])
        return _recalibrate(p, self.cal)


def _logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _recalibrate(p, cal):
    a, b = cal
    return 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))


def _fit_calibration(p, y):
    """Platt slope and intercept on the logit of out-of-fold blended probabilities."""
    m = LogisticRegression(C=100.0, max_iter=1000).fit(_logit(p)[:, None], y)
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0.0:
        return (1.0, 0.0)
    if np.mean((_recalibrate(p, (a, b)) - y) ** 2) >= np.mean((p - y) ** 2):
        return (1.0, 0.0)
    return (a, b)


def _storm_groups(x, names):
    """Approximate storm blocks: fixes of one storm share basin and nearby dates."""
    doy = _col(x, names, "day_of_year")
    al = _col(x, names, "basin_is_al")
    doy = np.where(np.isnan(doy), -1.0, doy)
    al = np.where(np.isnan(al), -1.0, al)
    return (al + 1.0) * 1000.0 + np.floor(doy / 8.0)


def _track_groups(x, names):
    """Storms recovered by chaining fixes along their tracks.

    A fix is linked to an earlier fix in the same basin, on the same or the
    previous day of year, whose intensity equals this fix's intensity 6 h (or
    12 h) earlier and whose centre lies within 3 (or 5) degrees. Connected
    components of these links are storms, so consecutive fixes of one storm
    never straddle a fold. Returns None if the links look unreliable.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(x)
    doy = _col(x, names, "day_of_year")
    al = _col(x, names, "basin_is_al")
    lat = _col(x, names, "init_lat")
    lon = _col(x, names, "init_lon")
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    ok = np.isfinite(doy) & np.isfinite(al) & np.isfinite(lat) & np.isfinite(lon)
    if ok.sum() < 0.9 * n:
        return None
    day = np.where(ok, np.round(doy), -10.0)
    rows, cols = [], []
    for basin in np.unique(al[ok]):
        for d in np.unique(day[ok & (al == basin)]):
            later = np.flatnonzero(ok & (al == basin) & (day == d))
            earlier = np.flatnonzero(ok & (al == basin) & ((day == d) | (day == d - 1)))
            dlat = lat[later][:, None] - lat[earlier][None, :]
            dlon = (lon[later][:, None] - lon[earlier][None, :]) * np.cos(
                np.deg2rad(lat[later][:, None])
            )
            dist = np.hypot(dlat, dlon)
            ve = v0[earlier][None, :]
            link = ((v6[later][:, None] == ve) & (dist < 3.0)) | (
                (v12[later][:, None] == ve) & (dist < 5.0)
            )
            link &= later[:, None] != earlier[None, :]
            i, j = np.nonzero(link)
            rows.append(later[i])
            cols.append(earlier[j])
    if not rows:
        return None
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, lab = connected_components(adj, directed=False)
    sizes = np.bincount(lab)
    # too few links means the chaining failed; chained cross-year links can
    # merge too much: either way keep the date blocks
    if len(sizes) > 0.8 * n or len(sizes) < 10 or sizes.max() > 0.05 * n:
        return None
    return lab


def _folds(x, y, names):
    groups = _track_groups(x, names)
    if groups is None:
        groups = _storm_groups(x, names)
    if len(np.unique(groups)) >= 10:
        return list(GroupKFold(n_splits=5).split(x, y, groups))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return list(skf.split(x, y))


_GB_MAX_ITER = 600
_CV_GB_SEEDS = 4
_LR_CS = (0.01, 0.03, 0.1, 0.3)
_ET_LEAVES = (5, 10, 20, 40)
_RF_LEAVES = (5, 15, 40)
_MLP_ALPHAS = (1.0, 10.0)
_CV_MLP_SEEDS = 3
_GAM_CS = (0.003, 0.01, 0.03)


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    xe = _engineered(fit_x, names)
    xt = _tree_input(fit_x, names)

    # the network and the additive model enter only through their fitted
    # weights: the prior blend that the fitted weights are shrunk toward
    # leaves them out
    w = np.array([0.25, 0.25, 0.25, 0.25, 0.0, 0.0])
    gam_c = None
    mlp_alpha = None
    n_iter = None
    lr_c, et_leaf, rf_leaf = 0.05, 15, 15
    mono_cst = _monotone(names)
    gb_mono = None
    cal = (1.0, 0.0)
    if y.sum() >= 20 and (len(y) - y.sum()) >= 20:
        oof_lr = np.zeros((len(_LR_CS), len(y)))
        oof_et = np.zeros((len(_ET_LEAVES), len(y)))
        oof_rf = np.zeros((len(_RF_LEAVES), len(y)))
        oof_mlp = np.zeros((len(_MLP_ALPHAS), len(y)))
        oof_gam = np.zeros((len(_GAM_CS), len(y)))
        monos = (None, mono_cst)
        staged = np.zeros((len(monos), _GB_MAX_ITER, len(y)))
        for tr, te in _folds(fit_x, y, names):
            for i, C in enumerate(_LR_CS):
                m = _make_lr(C).fit(xe[tr], y[tr])
                oof_lr[i, te] = m.predict_proba(xe[te])[:, 1]
            # average several seeds, as the final model does, so the blend
            # weights and calibration see predictions of the same variance
            for j, mono in enumerate(monos):
                for seed in range(_CV_GB_SEEDS):
                    gb = _make_gb(seed, _GB_MAX_ITER, mono).fit(xt[tr], y[tr])
                    last = None
                    for k, p in enumerate(gb.staged_predict_proba(xt[te])):
                        staged[j][k, te] += p[:, 1] / _CV_GB_SEEDS
                        last = p[:, 1]
                    staged[j][k + 1:, te] += last / _CV_GB_SEEDS
            for i, leaf in enumerate(_ET_LEAVES):
                m = _make_et(leaf=leaf, n_trees=300).fit(xt[tr], y[tr])
                oof_et[i, te] = m.predict_proba(xt[te])[:, 1]
            for i, leaf in enumerate(_RF_LEAVES):
                m = _make_rf(leaf=leaf, n_trees=300).fit(xt[tr], y[tr])
                oof_rf[i, te] = m.predict_proba(xt[te])[:, 1]
            for i, alpha in enumerate(_MLP_ALPHAS):
                m = _MLPBag(alpha, _CV_MLP_SEEDS).fit(xe[tr], y[tr])
                oof_mlp[i, te] = m.predict_proba1(xe[te])
            for i, C in enumerate(_GAM_CS):
                m = _make_gam(C).fit(xe[tr], y[tr])
                oof_gam[i, te] = m.predict_proba(xe[te])[:, 1]
        # boosting length, logistic regularisation and extra-trees leaf size are
        # all chosen on storm-held-out folds rather than fixed by hand
        # monotone constraints on the boosted trees are kept only if they
        # lower the storm-held-out Brier score at the best boosting length
        scores = np.mean((staged - y) ** 2, axis=2)
        j_gb, best = np.unravel_index(int(np.argmin(scores)), scores.shape)
        j_gb, best = int(j_gb), int(best)
        gb_mono = monos[j_gb]
        # the final model trains on all folds (about 5/4 of each CV training
        # set), so it supports proportionally more boosting iterations
        n_iter = max(int(round((best + 1) * 1.2)), 20)
        i_lr = int(np.argmin(np.mean((oof_lr - y) ** 2, axis=1)))
        i_et = int(np.argmin(np.mean((oof_et - y) ** 2, axis=1)))
        i_rf = int(np.argmin(np.mean((oof_rf - y) ** 2, axis=1)))
        lr_c, et_leaf = _LR_CS[i_lr], _ET_LEAVES[i_et]
        i_mlp = int(np.argmin(np.mean((oof_mlp - y) ** 2, axis=1)))
        rf_leaf = _RF_LEAVES[i_rf]
        mlp_alpha = _MLP_ALPHAS[i_mlp]
        i_gam = int(np.argmin(np.mean((oof_gam - y) ** 2, axis=1)))
        gam_c = _GAM_CS[i_gam]
        oof = np.vstack(
            [
                oof_lr[i_lr],
                staged[j_gb, best],
                oof_et[i_et],
                oof_rf[i_rf],
                oof_mlp[i_mlp],
                oof_gam[i_gam],
            ]
        )
        # shrink toward an even blend for robustness
        w = 0.5 * _blend_weights(oof, y) + 0.5 * w
        # recalibrate the blend on storm-held-out predictions: averaging the
        # three components pulls probabilities toward the base rate
        cal = _fit_calibration(w @ oof, y)

    lr = _make_lr(lr_c).fit(xe, y)
    gbs = [_make_gb(seed, n_iter, gb_mono).fit(xt, y) for seed in range(10)]
    et = _make_et(leaf=et_leaf).fit(xt, y)
    rf = _make_rf(leaf=rf_leaf).fit(xt, y)
    mlp = _MLPBag(mlp_alpha, 5).fit(xe, y) if mlp_alpha is not None else None
    gam = _make_gam(gam_c).fit(xe, y) if gam_c is not None else None
    return Model(lr, gbs, et, rf, mlp, w, names, cal, gam)


def predict(model, x, feature_names):
    p = model.predict(np.asarray(x, dtype=np.float64))
    return np.clip(p, 0.001, 0.999)
