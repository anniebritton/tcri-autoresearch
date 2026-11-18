"""Rapid-intensification probability: averaged logistic regression and gradient boosting.

Physically motivated SHIPS-RII style predictors (recent intensity change, potential
intensity deficit, shear, inner-core convection, ocean heat, moisture) are added to the
raw columns. A regularised logistic regression on standardised engineered features and
a seed-bagged ensemble of shallow, slowly learning gradient-boosting models on all
columns are blended with a weight chosen from out-of-fold Brier scores.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineered(x, names):
    names = list(names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    d12 = v0 - v12
    d6 = v0 - v6
    d12 = np.where(np.isnan(d12), 2.0 * d6, d12)
    pot = vmpi - v0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shrs = _col(x, names, "SHRS_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    d200 = _col(x, names, "D200_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    ohc = np.where(np.isnan(ohc), _col(x, names, "COHC_h+000"), ohc)
    sst = _col(x, names, "NSST_h+000") / 10.0
    sst = np.where(np.isnan(sst), _col(x, names, "DSST_h+000") / 10.0, sst)
    ir_sd = _col(x, names, "IRM1_p03") / 10.0
    ir_sd = np.where(np.isnan(ir_sd), _col(x, names, "IRM3_p03") / 10.0, ir_sd)
    ir_cold = _col(x, names, "IRM1_p08")
    ir_cold = np.where(np.isnan(ir_cold), _col(x, names, "IRM3_p08"), ir_cold)
    ir_mean = _col(x, names, "IRM1_p02") / 10.0
    ir_mean = np.where(np.isnan(ir_mean), _col(x, names, "IRM3_p02") / 10.0, ir_mean)
    pw = _col(x, names, "PW21_h+000") / 10.0
    pw19 = _col(x, names, "PW19_h+000")
    land = _col(x, names, "distance_to_land_km")
    lat = _col(x, names, "init_lat")
    basin = _col(x, names, "basin_is_al")
    doy = _col(x, names, "day_of_year")
    e = _col(x, names, "EPOS_h+000") / 10.0
    tw = _col(x, names, "TWXC_h+000") / 10.0
    z850 = _col(x, names, "Z850_h+000")
    t200 = _col(x, names, "T200_h+000") / 10.0
    feats = [
        d12, d6, v0, np.log1p(np.clip(v0, 0, None)), pot,
        np.clip(pot, 0, None) * (1.0 - np.clip(v0 / 140.0, 0, 1)),
        shdc, shrd, shrs, np.log1p(np.clip(shdc, 0, None)),
        rhlo, rhmd, d200, np.log1p(np.clip(ohc, 0, None)), sst,
        ir_sd, ir_cold, ir_mean, pw, pw19,
        np.log1p(np.clip(land, 0, None)), lat, basin,
        np.cos(2 * np.pi * doy / 365.25), np.sin(2 * np.pi * doy / 365.25),
        e, tw, z850, t200,
        np.clip(pot, 0, None) / (1.0 + np.clip(shdc, 0, None)),
        (v0 >= 30) & (v0 <= 110),
    ]
    return np.column_stack([np.asarray(f, dtype=np.float64) for f in feats])


def _make_gb(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=400, max_leaf_nodes=8,
        min_samples_leaf=40, l2_regularization=1.0,
        max_features=0.5, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=40,
        random_state=seed,
    )


class Model:
    n_seeds = 5

    def __init__(self, fit_x, fit_y, names):
        y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
        x = np.asarray(fit_x, dtype=np.float64)
        self.names = list(names)
        self.base = float(np.clip(np.mean(y), 1e-3, 1 - 1e-3))

        e = _engineered(x, self.names)
        e[~np.isfinite(e)] = np.nan
        full = np.column_stack([x, e])
        full[~np.isfinite(full)] = np.nan

        # Out-of-fold predictions choose the blend weight between the two models.
        self.w = 0.5
        try:
            oof_lr = np.zeros(len(y))
            oof_gb = np.zeros(len(y))
            folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            for k, (tr, te) in enumerate(folds.split(full, y)):
                self._fit_lr(e[tr], y[tr])
                oof_lr[te] = self._p_lr(e[te])
                gbs = [_make_gb(100 + 10 * k + s).fit(full[tr], y[tr]) for s in range(2)]
                oof_gb[te] = np.mean([g.predict_proba(full[te])[:, 1] for g in gbs], axis=0)
            grid = np.linspace(0.0, 1.0, 21)
            briers = [np.mean((w * oof_lr + (1 - w) * oof_gb - y) ** 2) for w in grid]
            # Shrink toward the equal-weight blend to limit selection noise.
            self.w = float(0.5 * grid[int(np.argmin(briers))] + 0.25)
        except ValueError:
            self.w = 0.5

        self._fit_lr(e, y)
        self.gbs = [_make_gb(s).fit(full, y) for s in range(self.n_seeds)]

    def _fit_lr(self, e, y):
        med = np.nanmedian(e, axis=0)
        self.med = np.where(np.isnan(med), 0.0, med)
        lo = np.nanpercentile(e, 1, axis=0)
        hi = np.nanpercentile(e, 99, axis=0)
        self.lo = np.where(np.isnan(lo), -np.inf, lo)
        self.hi = np.where(np.isnan(hi), np.inf, hi)
        z = self._lin_prep(e, fit=True)
        self.lr = LogisticRegression(C=0.1, max_iter=2000)
        self.lr.fit(z, y)

    def _p_lr(self, e):
        return self.lr.predict_proba(self._lin_prep(e))[:, 1]

    def _lin_prep(self, e, fit=False):
        e = np.where(np.isnan(e), self.med, e)
        e = np.clip(e, self.lo, self.hi)
        if fit:
            self.mu = e.mean(axis=0)
            sd = e.std(axis=0)
            self.sd = np.where(sd > 1e-9, sd, 1.0)
        return (e - self.mu) / self.sd

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        e = _engineered(x, self.names)
        e[~np.isfinite(e)] = np.nan
        p_lr = self._p_lr(e)
        full = np.column_stack([x, e])
        full[~np.isfinite(full)] = np.nan
        p_gb = np.mean([g.predict_proba(full)[:, 1] for g in self.gbs], axis=0)
        p = self.w * p_lr + (1.0 - self.w) * p_gb
        p = np.where(np.isfinite(p), p, self.base)
        return np.clip(p, 0.0, 1.0)


def fit(fit_x, fit_y, feature_names):
    return Model(fit_x, fit_y, feature_names)


def predict(model, x, feature_names):
    return model.predict(x)
