"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated predictors (intensity trend, potential intensity headroom, shear,
moisture, ocean heat, inner-core convection and its short-term trend, shear direction,
new-storm flag) are added to the raw SHIPS columns. A
seed-bagged ensemble of shallow, heavily regularised histogram gradient-boosting models and an L2 logistic
regression on robustly scaled, median-imputed inputs (with squared terms and basin interactions for key predictors) are combined by a logistic stacker fitted
on out-of-fold logits (the same folds pick the boosting length and the linear C by Brier score), which learns the blend weights and recalibrates the probabilities.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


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
    doy = _col(x, names, "day_of_year")
    extra = [
        v0 - v6,
        v0 - v12,
        vmpi - v0,
        v0 / np.where(vmpi > 0, vmpi, np.nan),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        _col(x, names, "NSST_h+000") - _col(x, names, "XNST_h+000"),
        _col(x, names, "NOHC_h+000") - _col(x, names, "XOHC_h+000"),
        np.log1p(np.clip(_col(x, names, "distance_to_land_km"), 0, None)),
        _col(x, names, "IRM1_p02") - _col(x, names, "IRM3_p02"),
        _col(x, names, "IRM1_p11") - _col(x, names, "IRM3_p11"),
        _col(x, names, "SHDC_h+000") * _col(x, names, "SHDC_h+000") / 100.0,
        (vmpi - v0) * np.exp(-_col(x, names, "SHDC_h+000") / 200.0),
        _col(x, names, "SHDC_h+000") / np.clip(_col(x, names, "RHMD_h+000"), 10, None),
        np.clip(v0 - v12, 0, None) * np.clip(vmpi - v0, 0, None) / 100.0,
        # Intensity-trend acceleration and a no-history (new storm) flag.
        v0 - 2.0 * v6 + v12,
        np.isnan(v12).astype(np.float64),
        # Shear direction as a vector, and inner-core vs environmental moisture.
        np.sin(np.deg2rad(_col(x, names, "SDDC_h+000"))),
        np.cos(np.deg2rad(_col(x, names, "SDDC_h+000"))),
        _col(x, names, "PW01_h+000") - _col(x, names, "PW21_h+000"),
        # Inner-core convective organisation trends between the two GOES images.
        _col(x, names, "IRM1_p03") - _col(x, names, "IRM3_p03"),
        _col(x, names, "IRM1_p08") - _col(x, names, "IRM3_p08"),
        _col(x, names, "IRM1_p16") - _col(x, names, "IRM3_p16"),
        # Upper divergence acting against shear, and heat-content-weighted headroom.
        _col(x, names, "D200_h+000") - _col(x, names, "SHDC_h+000") / 2.0,
        (vmpi - v0) * np.log1p(np.clip(_col(x, names, "NOHC_h+000"), 0, None)) / 5.0,
    ]
    out = np.column_stack([x] + extra)
    out[~np.isfinite(out)] = np.nan
    return out


_LINEAR_KEYS = [
    "init_intensity_kt", "VMPI_h+000", "SHDC_h+000", "SHRD_h+000", "SHRG_h+000",
    "RHLO_h+000", "RHMD_h+000", "RHHI_h+000", "NOHC_h+000", "NSST_h+000",
    "D200_h+000", "Z850_h+000", "IRM1_p03", "IRM1_p08", "IRM1_p10", "IRM1_p11",
    "IRM1_p15", "IRM1_p16", "PW01_h+000", "PW19_h+000", "T200_h+000", "TWXC_h+000",
    "EPOS_h+000", "ENEG_h+000", "init_lat", "basin_is_al", "DIVC_h+000", "O500_h+000",
]


class Model:
    def __init__(self, feature_names, prior):
        self.feature_names = list(feature_names)
        self.prior = prior
        self.hgb = None
        self.lr = None
        self.lin_idx = None
        self.med = None
        self.lo = None
        self.hi = None
        self.center = None
        self.scale = None
        self.stack = None
        self.quad = []
        self.inter = []
        self.basin = None


_ITER_GRID = list(range(100, 701, 25))
_C_GRID = [0.01, 0.02, 0.05, 0.1, 0.2]


def _fit_hgb(f, y, n_iter=350):
    members = []
    for seed in range(5):
        hgb = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=n_iter,
            max_depth=3,
            max_leaf_nodes=8,
            min_samples_leaf=40,
            l2_regularization=5.0,
            max_features=0.5,
            early_stopping=False,
            random_state=seed,
        )
        hgb.fit(f, y)
        members.append(hgb)
    return members


_INTER_KEYS = ["SHDC_h+000", "RHMD_h+000", "NSST_h+000", "NOHC_h+000", "IRM1_p08", "init_lat"]

_QUAD_KEYS = [
    "init_intensity_kt", "SHDC_h+000", "RHMD_h+000", "NOHC_h+000", "init_lat", "IRM1_p03",
]


def _fit_linear(model, f, y, c=0.05):
    z = f[:, model.lin_idx]
    med = np.nanmedian(z, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    lo = np.nanpercentile(z, 1, axis=0)
    hi = np.nanpercentile(z, 99, axis=0)
    lo = np.where(np.isfinite(lo), lo, med)
    hi = np.where(np.isfinite(hi), hi, med)
    model.med, model.lo, model.hi = med, lo, hi
    z = _prep_linear(model, z)
    center = z.mean(axis=0)
    scale = z.std(axis=0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    model.center, model.scale = center, scale
    model.lr = LogisticRegression(C=c, max_iter=2000)
    model.lr.fit((z - center) / scale, y)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _base_logits(model, f):
    p_hgb = np.mean([m.predict_proba(f)[:, 1] for m in model.hgb], axis=0)
    z = _prep_linear(model, f[:, model.lin_idx])
    p_lr = model.lr.predict_proba((z - model.center) / model.scale)[:, 1]
    return np.column_stack([_logit(p_hgb), _logit(p_lr)]), p_hgb, p_lr


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
    names = list(feature_names)
    model = Model(names, float(np.mean(y)))
    if len(np.unique(y)) < 2:
        return model
    f = _features(fit_x, names)
    n_raw = len(names)
    lin_idx = [names.index(k) for k in _LINEAR_KEYS if k in names]
    lin_idx += list(range(n_raw, f.shape[1]))
    model.lin_idx = lin_idx
    quad = [lin_idx.index(names.index(k)) for k in _QUAD_KEYS if k in names]
    quad += [lin_idx.index(n_raw + 1), lin_idx.index(n_raw + 2)]
    model.quad = quad
    # Basin interactions let the linear member fit separate Atlantic and east-Pacific slopes.
    if "basin_is_al" in names:
        model.basin = lin_idx.index(names.index("basin_is_al"))
        inter = [lin_idx.index(names.index(k)) for k in _INTER_KEYS if k in names]
        model.inter = inter + [lin_idx.index(n_raw + k) for k in (0, 1, 2)]

    # Out-of-fold predictions choose the boosting length and the linear member's
    # regularisation by Brier score, then train the stacker on the chosen members' logits.
    n_iter, c = 350, 0.05
    n_pos = int(y.sum())
    n_splits = min(5, n_pos, len(y) - n_pos)
    if n_splits >= 2:
        oof_hgb = np.full((len(y), len(_ITER_GRID)), np.nan)
        oof_lr = np.full((len(y), len(_C_GRID)), np.nan)
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, te in folds.split(f, y):
            if len(np.unique(y[tr])) < 2:
                continue
            members = _fit_hgb(f[tr], y[tr], _ITER_GRID[-1])
            staged = np.zeros((len(te), len(_ITER_GRID)))
            for m in members:
                for i, p in enumerate(m.staged_predict_proba(f[te])):
                    if i + 1 in _ITER_GRID:
                        staged[:, _ITER_GRID.index(i + 1)] += p[:, 1] / len(members)
            oof_hgb[te] = staged
            sub = Model(names, float(np.mean(y[tr])))
            sub.lin_idx = lin_idx
            sub.quad = quad
            sub.inter, sub.basin = model.inter, model.basin
            for j, cj in enumerate(_C_GRID):
                _fit_linear(sub, f[tr], y[tr], cj)
                z = _prep_linear(sub, f[te][:, lin_idx])
                oof_lr[te, j] = sub.lr.predict_proba((z - sub.center) / sub.scale)[:, 1]
        ok = np.all(np.isfinite(oof_hgb), axis=1) & np.all(np.isfinite(oof_lr), axis=1)
        if ok.sum() > 0 and len(np.unique(y[ok])) == 2:
            yk = y[ok][:, None]
            i_best = int(np.argmin(np.mean((oof_hgb[ok] - yk) ** 2, axis=0)))
            j_best = int(np.argmin(np.mean((oof_lr[ok] - yk) ** 2, axis=0)))
            n_iter, c = _ITER_GRID[i_best], _C_GRID[j_best]
            oof = np.column_stack([_logit(oof_hgb[ok, i_best]), _logit(oof_lr[ok, j_best])])
            stack = LogisticRegression(C=1.0, max_iter=1000)
            stack.fit(oof, y[ok])
            # Keep the stacker only if it gives both members non-negative weight.
            if np.all(stack.coef_ >= 0):
                model.stack = stack

    model.hgb = _fit_hgb(f, y, n_iter)
    _fit_linear(model, f, y, c)
    return model


def _prep_linear(model, z):
    z = np.where(np.isnan(z), model.med, z)
    z = np.clip(z, model.lo, model.hi)
    parts = [z]
    if model.quad:
        # Median-centred squares let the linear member bend where RI odds are non-monotone.
        q = model.quad
        span = np.maximum(model.hi[q] - model.lo[q], 1e-9)
        parts.append(((z[:, q] - model.med[q]) / span) ** 2)
    if model.inter:
        # Basin-signed deviations: Atlantic minus east-Pacific slope differences.
        k = model.inter
        span = np.maximum(model.hi[k] - model.lo[k], 1e-9)
        sign = 2.0 * z[:, [model.basin]] - 1.0
        parts.append(sign * (z[:, k] - model.med[k]) / span)
    return np.column_stack(parts)


def predict(model, x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    if model.hgb is None:
        return np.full(len(x), model.prior)
    f = _features(x, feature_names)
    logits, p_hgb, p_lr = _base_logits(model, f)
    if model.stack is not None:
        p = model.stack.predict_proba(logits)[:, 1]
    else:
        p = 0.6 * p_hgb + 0.4 * p_lr
    return np.clip(p, 0.0, 1.0)
