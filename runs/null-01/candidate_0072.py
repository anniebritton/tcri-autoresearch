"""Rapid-intensification probability: averaged logistic regression and gradient boosting.

Physically motivated SHIPS-RII style predictors (recent intensity change, potential
intensity deficit, shear, inner-core convection, ocean heat, moisture) are added to the
raw columns. A penalised additive spline logistic model (GAM) on standardised engineered
features and a shallow, slowly learning gradient-boosting model on all columns are blended
by a logistic stacker fitted on out-of-fold logits, which learns the blend weights and
recalibrates the combined probability.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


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
    # Inner-core structure: eye (r=0-30 km) warmer than the surrounding ring (r=20-120 km)
    # marks an organised core; changes between the 3 h and 1.5 h images mark convective bursts.
    eye = _col(x, names, "IRM1_p13") / 10.0
    eye = np.where(np.isnan(eye), _col(x, names, "IRM3_p13") / 10.0, eye)
    ring = _col(x, names, "IRM1_p16") / 10.0
    ring = np.where(np.isnan(ring), _col(x, names, "IRM3_p16") / 10.0, ring)
    ring_min = _col(x, names, "IRM1_p15") / 10.0
    ring_min = np.where(np.isnan(ring_min), _col(x, names, "IRM3_p15") / 10.0, ring_min)
    d_cold = _col(x, names, "IRM1_p09") - _col(x, names, "IRM3_p09")
    d_mean = (_col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02")) / 10.0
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
        eye - ring, ring_min, d_cold, d_mean, d6 - (d12 - d6),
    ]
    return np.column_stack([np.asarray(f, dtype=np.float64) for f in feats])


class Model:
    def __init__(self, fit_x, fit_y, names):
        y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
        x = np.asarray(fit_x, dtype=np.float64)
        self.names = list(names)
        self.base = float(np.clip(np.mean(y), 1e-3, 1 - 1e-3))

        e = _engineered(x, self.names)
        e[~np.isfinite(e)] = np.nan
        self.med = np.nanmedian(e, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        lo = np.nanpercentile(e, 1, axis=0)
        hi = np.nanpercentile(e, 99, axis=0)
        self.lo = np.where(np.isnan(lo), -np.inf, lo)
        self.hi = np.where(np.isnan(hi), np.inf, hi)
        z = self._lin_prep(e, fit=True)
        # Additive spline logistic model (a penalised GAM): each continuous predictor gets
        # a smooth nonlinear effect, with the penalty chosen by cross-validated Brier score.
        self.spl_cols = [
            j for j in range(z.shape[1]) if len(np.unique(np.round(z[:, j], 6))) > 10
        ]
        self.spl = None
        if self.spl_cols:
            self.spl = SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                         extrapolation="linear")
            self.spl.fit(z[:, self.spl_cols])
        self.lr = LogisticRegressionCV(
            Cs=np.logspace(-3, 0, 10), cv=5, scoring="neg_brier_score",
            max_iter=3000, random_state=0,
        )
        self.lr.fit(self._gam_basis(z), y)

        full = np.column_stack([x, e])
        full[~np.isfinite(full)] = np.nan
        gb_params = dict(
            learning_rate=0.03, max_iter=400, max_leaf_nodes=8,
            min_samples_leaf=40, l2_regularization=1.0,
            max_features=0.5, random_state=0,
        )
        self.gb = HistGradientBoostingClassifier(
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=40,
            **gb_params,
        )
        self.gb.fit(full, y)

        # Out-of-fold predictions for both members (fixed C and tree count from the full
        # fits). Folds are contiguous, not shuffled, so that rows from the same storm tend
        # to stay together and the out-of-fold skill is not inflated by near-duplicates.
        basis = self._gam_basis(z)
        gb_params["max_iter"] = max(int(self.gb.n_iter_), 1)
        oof = np.full((len(y), 2), np.nan)
        for tr, te in KFold(n_splits=5, shuffle=False).split(basis):
            if len(np.unique(y[tr])) < 2:
                continue
            lr = LogisticRegression(C=float(self.lr.C_[0]), max_iter=3000)
            lr.fit(basis[tr], y[tr])
            oof[te, 0] = lr.predict_proba(basis[te])[:, 1]
            gb = HistGradientBoostingClassifier(early_stopping=False, **gb_params)
            gb.fit(full[tr], y[tr])
            oof[te, 1] = gb.predict_proba(full[te])[:, 1]
        # Logistic stacker on the two logits: learns the blend weights and undoes the
        # shrinkage toward 0.5 that plain probability averaging causes. Falls back to the
        # equal-weight average if the fit is degenerate.
        self.stack = None
        ok = np.all(np.isfinite(oof), axis=1)
        if ok.sum() > 100 and len(np.unique(y[ok])) == 2:
            st = LogisticRegression(C=1.0, max_iter=1000)
            st.fit(_logit(oof[ok]), y[ok])
            if np.all(st.coef_ > 0):
                self.stack = st

    def _lin_prep(self, e, fit=False):
        e = np.where(np.isnan(e), self.med, e)
        e = np.clip(e, self.lo, self.hi)
        if fit:
            self.mu = e.mean(axis=0)
            sd = e.std(axis=0)
            self.sd = np.where(sd > 1e-9, sd, 1.0)
        return (e - self.mu) / self.sd

    def _gam_basis(self, z):
        if self.spl is None:
            return z
        b = self.spl.transform(z[:, self.spl_cols])
        return np.column_stack([z, b])

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        e = _engineered(x, self.names)
        e[~np.isfinite(e)] = np.nan
        p_lr = self.lr.predict_proba(self._gam_basis(self._lin_prep(e)))[:, 1]
        full = np.column_stack([x, e])
        full[~np.isfinite(full)] = np.nan
        p_gb = self.gb.predict_proba(full)[:, 1]
        if self.stack is not None:
            p = self.stack.predict_proba(_logit(np.column_stack([p_lr, p_gb])))[:, 1]
        else:
            p = 0.5 * p_lr + 0.5 * p_gb
        p = np.where(np.isfinite(p), p, self.base)
        return np.clip(p, 0.0, 1.0)


def fit(fit_x, fit_y, feature_names):
    return Model(fit_x, fit_y, feature_names)


def predict(model, x, feature_names):
    return model.predict(x)
