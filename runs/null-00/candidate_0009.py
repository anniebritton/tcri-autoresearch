"""Rapid-intensification probability: blend of a regularised logistic regression on
SHIPS-RII-style engineered predictors, a gradient-boosted tree model and an
extra-trees model on all columns.

The three component probabilities are combined by a logistic-regression stacker fitted on
their out-of-fold logits, which both weights and recalibrates the blend.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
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


def _make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=5000),
    )


def _make_gb(seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
    )


def _make_et(seed=0):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=1000,
            min_samples_leaf=15,
            max_features=0.3,
            n_jobs=-1,
            random_state=seed,
        ),
    )


def _blend_weights(oof, y):
    """Simplex weights minimising out-of-fold Brier, via a coarse grid."""
    best, best_s = None, np.inf
    grid = np.linspace(0.0, 1.0, 21)
    for a in grid:
        for b in grid:
            if a + b > 1.0 + 1e-9:
                continue
            w = np.array([a, b, 1.0 - a - b])
            s = np.mean((w @ oof - y) ** 2)
            if s < best_s:
                best, best_s = w, s
    return best


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


class Model:
    def __init__(self, lr, gbs, et, w, names, stacker=None):
        self.lr = lr
        self.gbs = gbs
        self.et = et
        self.w = np.asarray(w, dtype=np.float64)
        self.names = list(names)
        self.stacker = stacker

    def predict(self, x):
        p_lr = self.lr.predict_proba(_engineered(x, self.names))[:, 1]
        t = _tree_input(x, self.names)
        p_gb = np.mean([g.predict_proba(t)[:, 1] for g in self.gbs], axis=0)
        p_et = self.et.predict_proba(t)[:, 1]
        comp = np.vstack([p_lr, p_gb, p_et])
        if self.stacker is None:
            return self.w @ comp
        return self.stacker.predict_proba(_logit(comp).T)[:, 1]


def fit(fit_x, fit_y, feature_names):
    names = list(feature_names)
    y = np.asarray(fit_y).astype(int)
    xe = _engineered(fit_x, names)
    xt = _tree_input(fit_x, names)

    w = np.full(3, 1.0 / 3.0)
    stacker = None
    if y.sum() >= 20 and (len(y) - y.sum()) >= 20:
        oof = np.zeros((3, len(y)))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in skf.split(xe, y):
            oof[0, te] = _make_lr().fit(xe[tr], y[tr]).predict_proba(xe[te])[:, 1]
            oof[1, te] = _make_gb().fit(xt[tr], y[tr]).predict_proba(xt[te])[:, 1]
            oof[2, te] = _make_et().fit(xt[tr], y[tr]).predict_proba(xt[te])[:, 1]
        # shrink toward an even blend for robustness
        w = 0.5 * _blend_weights(oof, y) + 0.5 * w
        # logistic stacker on out-of-fold logits: learns the blend weights and
        # recalibrates the combined probability (tree ensembles with large leaves
        # are typically under-confident at the extremes)
        stacker = LogisticRegression(C=1.0, max_iter=5000).fit(_logit(oof).T, y)

    lr = _make_lr().fit(xe, y)
    gbs = [_make_gb(seed).fit(xt, y) for seed in range(10)]
    et = _make_et().fit(xt, y)
    return Model(lr, gbs, et, w, names, stacker)


def predict(model, x, feature_names):
    p = model.predict(np.asarray(x, dtype=np.float64))
    return np.clip(p, 0.001, 0.999)
