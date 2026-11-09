"""Rapid-intensification probability: blend of gradient boosting and logistic regression.

Physically motivated predictors (intensity trend, potential intensity headroom, shear,
moisture, ocean heat, inner-core convection and its short-term trend, shear direction,
new-storm flag) are added to the raw SHIPS columns. A
seed-bagged ensemble of shallow, heavily regularised histogram gradient-boosting models and an L2 logistic
regression (L2 strength chosen by cross-validated Brier score, with SHIPS-RII style dry-air, shear and inner-core predictors) on robustly scaled, median-imputed inputs (with squared terms and basin interactions for key predictors) are combined by a logistic stacker fitted
on storm-grouped out-of-fold logits, which learns the blend weights and recalibrates the probabilities.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def _storm_groups(x, names):
    """Link 6-hourly cases into pseudo-storm tracks so CV folds hold out whole storms.

    Case j continues case i when the basin matches, j's 6 h-earlier intensity equals i's
    initial intensity, j is at most a day later, and the centres are within a few degrees.
    """
    n = len(x)
    need = ["init_intensity_kt", "intensity_6h_before_kt", "init_lat", "init_lon", "day_of_year"]
    if any(k not in names for k in need):
        return np.arange(n)
    v0, v6, lat, lon, doy = (x[:, names.index(k)] for k in need)
    basin = x[:, names.index("basin_is_al")] if "basin_is_al" in names else np.zeros(n)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    index = {}
    for i in range(n):
        if np.isfinite(v0[i]) and np.isfinite(doy[i]):
            index.setdefault((basin[i], round(v0[i]), int(doy[i])), []).append(i)
    for j in range(n):
        if not (np.isfinite(v6[j]) and np.isfinite(doy[j])):
            continue
        for d in (0, -1):
            for i in index.get((basin[j], round(v6[j]), int(doy[j]) + d), ()):
                if i != j and abs(lat[i] - lat[j]) < 2.5 and abs(lon[i] - lon[j]) < 3.5:
                    a, b = find(i), find(j)
                    if a != b:
                        parent[a] = b
    return np.array([find(i) for i in range(n)])


def _folds(f, y, groups, n_splits, seed):
    if len(np.unique(groups)) >= 2 * n_splits:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(cv.split(f, y, groups))
        if all(0 < y[te].sum() < len(te) for _, te in folds):
            return folds
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(f, y))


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
    # SHIPS-RII style predictors: inner-core dry air, mid-level and vortex-removed shear,
    # inner-core vertical motion, warm advection, eye temperature and eddy flux.
    "CFLX_h+000", "SHRS_h+000", "SHGC_h+000", "VVAC_h+000", "TADV_h+000",
    "IRM1_p13", "REFC_h+000", "PW08_h+000",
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
        self.lr_c = 0.05


def _fit_hgb(f, y):
    members = []
    for seed in range(5):
        hgb = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=350,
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


def _fit_linear(model, f, y):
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
    model.lr = LogisticRegression(C=model.lr_c, max_iter=2000)
    model.lr.fit((z - center) / scale, y)


def _choose_c(model, f, y, n_splits, groups):
    """Pick the linear member's L2 strength by cross-validated Brier score."""
    if n_splits < 2:
        return 0.05
    folds = _folds(f, y, groups, n_splits, 1)
    best_c, best_score = 0.05, np.inf
    for c in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
        model.lr_c = c
        err = 0.0
        for tr, te in folds:
            _fit_linear(model, f[tr], y[tr])
            z = _prep_linear(model, f[te][:, model.lin_idx])
            p = model.lr.predict_proba((z - model.center) / model.scale)[:, 1]
            err += np.sum((p - y[te]) ** 2)
        if err < best_score - 1e-9:
            best_c, best_score = c, err
    return best_c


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

    # Out-of-fold logits of both base models train the stacker; folds hold out whole
    # reconstructed storms so autocorrelated cases do not leak into the held-out logits.
    n_pos = int(y.sum())
    n_splits = min(5, n_pos, len(y) - n_pos)
    groups = _storm_groups(np.asarray(fit_x, dtype=np.float64), names)
    model.lr_c = _choose_c(model, f, y, n_splits, groups)
    if n_splits >= 2:
        oof = np.zeros((len(y), 2))
        for tr, te in _folds(f, y, groups, n_splits, 0):
            if len(np.unique(y[tr])) < 2:
                continue
            sub = Model(names, float(np.mean(y[tr])))
            sub.lin_idx = lin_idx
            sub.quad = quad
            sub.inter, sub.basin = model.inter, model.basin
            sub.lr_c = model.lr_c
            sub.hgb = _fit_hgb(f[tr], y[tr])
            _fit_linear(sub, f[tr], y[tr])
            oof[te] = _base_logits(sub, f[te])[0]
        stack = LogisticRegression(C=1.0, max_iter=1000)
        stack.fit(oof, y)
        # Keep the stacker only if it gives both members non-negative weight.
        if np.all(stack.coef_ >= 0):
            model.stack = stack

    model.hgb = _fit_hgb(f, y)
    _fit_linear(model, f, y)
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
