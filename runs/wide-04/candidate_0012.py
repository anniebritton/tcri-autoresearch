"""Rapid-intensification probability: blend of gradient boosting and a SHIPS-RII-style logistic model.

Both models see physically motivated derived predictors (intensity trend, potential
intensity deficit, shear components) alongside the raw columns. The boosted model uses
all columns with native NaN handling; the logistic model uses a compact, imputed and
standardized predictor set that is known to carry most of the RI signal. The boosted
component is a bag of five seeds (different early-stopping splits and feature subsamples)
to reduce variance. The two components are combined by a logistic stacker fit on
five-fold out-of-fold logits (repeated over three shuffles and averaged), which learns
the blend weights and recalibrates jointly; the stacker also gets basin terms so the
blend weights and calibration can differ between the Atlantic and eastern Pacific.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LINEAR_COLS = [
    "init_intensity_kt", "dv12", "dv6", "pot", "pot_sq", "SHDC_h+000", "SHRD_h+000",
    "SHRS_h+000", "RHLO_h+000", "RHMD_h+000", "NOHC_h+000", "DSST_h+000", "VMPI_h+000",
    "D200_h+000", "Z850_h+000", "IRM1_p03", "IRM1_p09", "IRM1_p11", "IRM1_p02",
    "IRM1_p16", "EPOS_h+000", "TWXC_h+000", "PW01_h+000", "PW19_h+000", "G200_h+000",
    "init_lat", "basin_is_al", "land_log", "vmax_sq",
]


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _features(x, feature_names):
    x = np.asarray(x, dtype=np.float64)
    names = list(feature_names)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    u = _col(x, names, "U20C_h+000")
    v = _col(x, names, "V20C_h+000")
    land = _col(x, names, "distance_to_land_km")
    ir_mean = _col(x, names, "IRM1_p02")
    ir_mean3 = _col(x, names, "IRM3_p02")
    extra = {
        "dv12": v0 - v12,
        "dv6": v0 - v6,
        "pot": vmpi - v0,
        "pot_sq": (vmpi - v0) ** 2 / 100.0,
        "vmax_sq": v0 ** 2 / 100.0,
        "land_log": np.log1p(np.clip(land, 0, None)),
        "shear_uv": np.hypot(u, v),
        "ir_trend": ir_mean - ir_mean3,
        "shear_x_pot": _col(x, names, "SHDC_h+000") * (vmpi - v0) / 1000.0,
    }
    full_names = names + list(extra)
    full = np.column_stack([x] + [extra[k] for k in extra])
    return full, full_names


class Model:
    def __init__(self, gbm, lin, lin_idx, base, stack=None, basin_idx=None):
        self.basin_idx = basin_idx
        self.gbm = gbm
        self.lin = lin
        self.lin_idx = lin_idx
        self.base = base
        self.stack = stack


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _make_gbm(seed):
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=600,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=40,
        scoring="neg_brier_score",
        random_state=seed,
    )


def _make_lin():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def _stack_inputs(z, full, basin_idx):
    """Component logits, plus basin-specific offsets and slopes when the basin flag exists."""
    if basin_idx is None:
        return z
    b = np.nan_to_num(full[:, basin_idx], nan=0.5)[:, None]
    return np.column_stack([z, b, z * b])


def _fit_stack(full, y, lin_idx, basin_idx):
    """Repeated out-of-fold logits of both components, then a regularized logistic stacker."""
    if int(y.sum()) < 10 or int(len(y) - y.sum()) < 10:
        return None
    n_rep = 3
    oof = np.zeros((len(y), 2))
    for r in range(n_rep):
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
        for k, (tr, te) in enumerate(folds.split(full, y)):
            ps = [_make_gbm(100 * (r + 1) + 10 * k + s).fit(full[tr], y[tr])
                  .predict_proba(full[te])[:, 1] for s in range(2)]
            oof[te, 0] += _logit(np.mean(ps, axis=0)) / n_rep
            oof[te, 1] += _logit(_make_lin().fit(full[tr][:, lin_idx], y[tr])
                                 .predict_proba(full[te][:, lin_idx])[:, 1]) / n_rep
    if basin_idx is not None:
        b = full[:, basin_idx]
        n_al = int(np.nansum(b > 0.5))
        n_ep = int(np.sum(b <= 0.5))
        if min(n_al, n_ep) < 200 or min(y[b > 0.5].sum(), y[b <= 0.5].sum()) < 15:
            basin_idx = None
    stack = LogisticRegression(C=0.5, max_iter=1000)
    stack.fit(_stack_inputs(oof, full, basin_idx), y)
    w = stack.coef_.ravel()
    w_main = w[:2]
    if not np.all(np.isfinite(w)) or w_main.min() < -0.2 or w_main.sum() < 0.3:
        return None
    if basin_idx is not None:
        w_al = w[:2] + w[3:5]
        if w_al.min() < -0.2 or w_al.sum() < 0.3:
            return None
    return stack, basin_idx


def fit(fit_x, fit_y, feature_names):
    y = np.asarray(fit_y, dtype=np.float64).reshape(-1)
    full, full_names = _features(fit_x, feature_names)
    base = float(np.mean(y))
    if len(np.unique(y)) < 2:
        return Model(None, None, [], base)

    gbm = []
    for seed in range(5):
        member = _make_gbm(seed)
        member.fit(full, y)
        gbm.append(member)

    lin_idx = [full_names.index(c) for c in LINEAR_COLS if c in full_names]
    lin = None
    if lin_idx:
        xl = full[:, lin_idx]
        keep = [i for i, j in enumerate(lin_idx) if np.isfinite(xl[:, i]).any()]
        lin_idx = [lin_idx[i] for i in keep]
        if lin_idx:
            lin = _make_lin()
            lin.fit(full[:, lin_idx], y)
    stack = None
    basin_idx = full_names.index("basin_is_al") if "basin_is_al" in full_names else None
    if lin is not None:
        try:
            res = _fit_stack(full, y, lin_idx, basin_idx)
        except ValueError:
            res = None
        if res is not None:
            stack, basin_idx = res
    return Model(gbm, lin, lin_idx, base, stack, basin_idx)


def predict(model, x, feature_names):
    full, _ = _features(x, feature_names)
    n = len(full)
    if model.gbm is None:
        return np.full(n, model.base)
    p = np.mean([m.predict_proba(full)[:, 1] for m in model.gbm], axis=0)
    if model.lin is not None:
        p_lin = model.lin.predict_proba(full[:, model.lin_idx])[:, 1]
        stack = model.stack
        if stack is not None:
            z = np.column_stack([_logit(p), _logit(p_lin)])
            p = stack.predict_proba(_stack_inputs(z, full, model.basin_idx))[:, 1]
        else:
            p = 0.6 * p + 0.4 * p_lin
    p = np.where(np.isfinite(p), p, model.base)
    return np.clip(p, 0.001, 0.999)
