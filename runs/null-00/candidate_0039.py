"""Rapid-intensification probability: blend of a regularised logistic regression on
SHIPS-RII-style engineered predictors, a gradient-boosted tree model and an
extra-trees model on all columns.

The blend weights, the boosted-tree iteration count, the logistic regularisation
strength, the extra-trees leaf size and whether the boosted trees obey physical
monotone constraints are chosen by minimising
out-of-fold Brier score under storm-blocked cross-validation (folds split by basin and
date block, so consecutive fixes of one storm never straddle a fold). The blended
probability is then recalibrated with a Platt slope and intercept fitted on the same
storm-held-out predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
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


def _simplex(k, steps=20):
    if k == 1:
        return [[steps]]
    return [[i] + r for i in range(steps + 1) for r in _simplex(k - 1, steps - i)]


def _blend_weights(oof, y):
    """Simplex weights minimising out-of-fold Brier, via a coarse grid."""
    ws = np.array(_simplex(len(oof)), dtype=np.float64) / 20.0
    s = np.mean((ws @ oof - y) ** 2, axis=1)
    return ws[int(np.argmin(s))]


class Model:
    def __init__(self, lr, gbs, et, w, names, cal=(1.0, 0.0), gbes=()):
        self.cal = tuple(float(v) for v in cal)
        self.lr = lr
        self.gbs = gbs
        self.et = et
        self.gbes = list(gbes)
        self.w = np.asarray(w, dtype=np.float64)
        self.names = list(names)

    def predict(self, x):
        p_lr = self.lr.predict_proba(_engineered(x, self.names))[:, 1]
        t = _tree_input(x, self.names)
        p_gb = np.mean([g.predict_proba(t)[:, 1] for g in self.gbs], axis=0)
        p_et = self.et.predict_proba(t)[:, 1]
        ps = [p_lr, p_gb, p_et]
        if self.gbes:
            e = _engineered(x, self.names)
            ps.append(np.mean([g.predict_proba(e)[:, 1] for g in self.gbes], axis=0))
        return _recalibrate(self.w @ np.vstack(ps), self.cal)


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


def _folds(x, y, names):
    groups = _storm_groups(x, names)
    if len(np.unique(groups)) >= 10:
        return list(GroupKFold(n_splits=5).split(x, y, groups))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return list(skf.split(x, y))


_GB_MAX_ITER = 600
_CV_GB_SEEDS = 4
_CV_GBE_SEEDS = 2


def _monotone_eng(names):
    n_eng = _engineered(np.zeros((1, len(names))), names).shape[1]
    return np.array([_MONO_ENG.get(i, 0) for i in range(n_eng)], dtype=int)


def _stage(staged, gb, x, te, n_seeds):
    last = None
    k = -1
    for k, p in enumerate(gb.staged_predict_proba(x)):
        staged[k, te] += p[:, 1] / n_seeds
        last = p[:, 1]
    staged[k + 1:, te] += last / n_seeds
_LR_CS = (0.01, 0.03, 0.1, 0.3)
_ET_LEAVES = (5, 10, 20, 40)


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    xe = _engineered(fit_x, names)
    xt = _tree_input(fit_x, names)

    w = np.full(3, 1.0 / 3.0)
    n_iter = None
    lr_c, et_leaf = 0.05, 15
    mono_cst = _monotone(names)
    gb_mono = None
    cal = (1.0, 0.0)
    use_gbe, gbe_mono, gbe_iter = False, None, None
    if y.sum() >= 20 and (len(y) - y.sum()) >= 20:
        oof_lr = np.zeros((len(_LR_CS), len(y)))
        oof_et = np.zeros((len(_ET_LEAVES), len(y)))
        monos = (None, mono_cst)
        staged = np.zeros((len(monos), _GB_MAX_ITER, len(y)))
        monos_e = (None, _monotone_eng(names))
        staged_e = np.zeros((len(monos_e), _GB_MAX_ITER, len(y)))
        for tr, te in _folds(fit_x, y, names):
            for i, C in enumerate(_LR_CS):
                m = _make_lr(C).fit(xe[tr], y[tr])
                oof_lr[i, te] = m.predict_proba(xe[te])[:, 1]
            # average several seeds, as the final model does, so the blend
            # weights and calibration see predictions of the same variance
            for j, mono in enumerate(monos):
                for seed in range(_CV_GB_SEEDS):
                    gb = _make_gb(seed, _GB_MAX_ITER, mono).fit(xt[tr], y[tr])
                    _stage(staged[j], gb, xt[te], te, _CV_GB_SEEDS)
            # a boosted member on the engineered predictors alone: a different,
            # lower-noise view that may decorrelate from the all-column trees
            for j, mono in enumerate(monos_e):
                for seed in range(_CV_GBE_SEEDS):
                    gb = _make_gb(100 + seed, _GB_MAX_ITER, mono).fit(xe[tr], y[tr])
                    _stage(staged_e[j], gb, xe[te], te, _CV_GBE_SEEDS)
            for i, leaf in enumerate(_ET_LEAVES):
                m = _make_et(leaf=leaf, n_trees=300).fit(xt[tr], y[tr])
                oof_et[i, te] = m.predict_proba(xt[te])[:, 1]
        # boosting length, logistic regularisation and extra-trees leaf size are
        # all chosen on storm-held-out folds rather than fixed by hand
        # monotone constraints on the boosted trees are kept only if they
        # lower the storm-held-out Brier score at the best boosting length
        scores = np.mean((staged - y) ** 2, axis=2)
        j_gb, best = np.unravel_index(int(np.argmin(scores)), scores.shape)
        j_gb, best = int(j_gb), int(best)
        gb_mono = monos[j_gb]
        n_iter = max(best + 1, 20)
        i_lr = int(np.argmin(np.mean((oof_lr - y) ** 2, axis=1)))
        i_et = int(np.argmin(np.mean((oof_et - y) ** 2, axis=1)))
        lr_c, et_leaf = _LR_CS[i_lr], _ET_LEAVES[i_et]
        oof = np.vstack([oof_lr[i_lr], staged[j_gb, best], oof_et[i_et]])
        # shrink toward an even blend for robustness
        w = 0.5 * _blend_weights(oof, y) + 0.5 * w
        # recalibrate the blend on storm-held-out predictions: averaging the
        # three components pulls probabilities toward the base rate
        cal = _fit_calibration(w @ oof, y)
        # the engineered-only boosted member joins the blend only if the
        # recalibrated four-way blend beats the three-way one out of fold
        scores_e = np.mean((staged_e - y) ** 2, axis=2)
        j_e, best_e = np.unravel_index(int(np.argmin(scores_e)), scores_e.shape)
        oof4 = np.vstack([oof, staged_e[int(j_e), int(best_e)]])
        w4 = 0.5 * _blend_weights(oof4, y) + 0.5 * np.full(4, 0.25)
        cal4 = _fit_calibration(w4 @ oof4, y)
        s3 = np.mean((_recalibrate(w @ oof, cal) - y) ** 2)
        s4 = np.mean((_recalibrate(w4 @ oof4, cal4) - y) ** 2)
        if s4 < s3:
            use_gbe, w, cal = True, w4, cal4
            gbe_mono, gbe_iter = monos_e[int(j_e)], max(int(best_e) + 1, 20)

    lr = _make_lr(lr_c).fit(xe, y)
    gbs = [_make_gb(seed, n_iter, gb_mono).fit(xt, y) for seed in range(10)]
    et = _make_et(leaf=et_leaf).fit(xt, y)
    gbes = []
    if use_gbe:
        gbes = [_make_gb(100 + s, gbe_iter, gbe_mono).fit(xe, y) for s in range(5)]
    return Model(lr, gbs, et, w, names, cal, gbes)


def predict(model, x, feature_names):
    p = model.predict(np.asarray(x, dtype=np.float64))
    return np.clip(p, 0.001, 0.999)
