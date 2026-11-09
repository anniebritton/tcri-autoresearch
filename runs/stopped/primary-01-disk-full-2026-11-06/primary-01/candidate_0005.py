"""Rapid-intensification probability: blend of a regularised logistic regression and a
gradient-boosted tree model, both on raw SHIPS-style predictors plus physically
motivated derived features (recent intensity trend, MPI headroom, shear, moisture).
The logistic regularisation strength is chosen by cross-validated Brier score, the tree
model is bagged over seeds with physically signed monotonic constraints on shear,
MPI headroom, intensity trend and moisture, and the two are combined by a logit-space stacker fitted on
out-of-fold predictions from the fitting data only.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _col(x, names, key):
    if key in names:
        return x[:, names.index(key)].astype(np.float64)
    return np.full(x.shape[0], np.nan)


def _features(x, feature_names):
    names = list(feature_names)
    x = np.asarray(x, dtype=np.float64)
    v0 = _col(x, names, "init_intensity_kt")
    v6 = _col(x, names, "intensity_6h_before_kt")
    v12 = _col(x, names, "intensity_12h_before_kt")
    vmpi = _col(x, names, "VMPI_h+000")
    shrd = _col(x, names, "SHRD_h+000") / 10.0
    shdc = _col(x, names, "SHDC_h+000") / 10.0
    rhlo = _col(x, names, "RHLO_h+000")
    rhmd = _col(x, names, "RHMD_h+000")
    ohc = _col(x, names, "NOHC_h+000")
    d200 = _col(x, names, "D200_h+000")
    irsd = _col(x, names, "IRM1_p03")
    irsd = np.where(np.isnan(irsd), _col(x, names, "IRM3_p03"), irsd)
    cold = _col(x, names, "IRM1_p10")
    cold = np.where(np.isnan(cold), _col(x, names, "IRM3_p10"), cold)
    irmean = _col(x, names, "IRM1_p02")
    irmean = np.where(np.isnan(irmean), _col(x, names, "IRM3_p02"), irmean)
    pw = _col(x, names, "PW21_h+000")
    epos = _col(x, names, "EPOS_h+000")
    dist = _col(x, names, "distance_to_land_km")
    doy = _col(x, names, "day_of_year")

    with np.errstate(invalid="ignore", divide="ignore"):
        dv12 = v0 - v12
        dv6 = v0 - v6
        dv12 = np.where(np.isnan(dv12), 2.0 * dv6, dv12)
        pot = vmpi - v0
        extra = np.column_stack([
            dv12,
            dv6,
            pot,
            np.clip(pot, 0, None) ** 2 / 100.0,
            np.log1p(np.clip(v0, 0, None)),
            (v0 - 65.0) ** 2 / 100.0,
            shrd * np.clip(pot, 0, None) / 100.0,
            shdc,
            np.log1p(np.clip(shrd, 0, None)),
            (rhlo + rhmd) / 2.0,
            np.log1p(np.clip(ohc, 0, None)),
            d200 * np.clip(pot, 0, None) / 100.0,
            irsd,
            cold,
            np.log1p(np.clip(dist, 0, None)),
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
            np.isnan(v12).astype(float),
            np.isnan(irsd).astype(float),
            irmean / 10.0,
            pw / 10.0,
            epos / 10.0,
            dv12 * (shrd < 15.0),
        ])
    return np.column_stack([x, extra])


def _linear(c):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=3000),
    )


# Physically established signs of the RI response, used as monotonic constraints on
# the trees: more shear suppresses RI; more MPI headroom, recent intensification and
# lower to mid-level moisture favour it. Indices into the derived block of _features.
_RAW_MONO = {"SHRD_h+000": -1, "SHDC_h+000": -1, "RHLO_h+000": 1, "RHMD_h+000": 1}
_EXTRA_MONO = {0: 1, 1: 1, 2: 1, 3: 1, 7: -1, 8: -1, 9: 1}


def _monotonic(feature_names, n_total):
    names = list(feature_names)
    cst = np.zeros(n_total, dtype=int)
    for key, sign in _RAW_MONO.items():
        if key in names:
            cst[names.index(key)] = sign
    for i, sign in _EXTRA_MONO.items():
        cst[len(names) + i] = sign
    return cst


def _trees(n, seed=0, cst=None):
    leaf = int(max(20, min(80, n // 60)))
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=leaf,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        monotonic_cst=cst,
        random_state=seed,
    )


_SEEDS = (0, 1, 2)


def _bag_fit(f, y, cst=None):
    return [_trees(len(y), s, cst).fit(f, y) for s in _SEEDS]


def _bag_predict(models, f):
    return np.mean([m.predict_proba(f)[:, 1] for m in models], axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(p_lin, p_tree):
    return np.column_stack([_logit(p_lin), _logit(p_tree)])


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int).ravel()
    n = len(y)
    cst = _monotonic(feature_names, f.shape[1])
    if len(np.unique(y)) < 2:
        return {"const": float(np.mean(y)) if n else 0.0}

    cs = [0.003, 0.01, 0.03, 0.1]
    n_splits = int(min(5, max(2, np.bincount(y).min())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    oof_lin = np.zeros((len(cs), n))
    oof_tree = np.zeros(n)
    for tr, te in skf.split(f, y):
        for i, c in enumerate(cs):
            oof_lin[i, te] = _linear(c).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        oof_tree[te] = _bag_predict(_bag_fit(f[tr], y[tr], cst), f[te])

    briers = [float(np.mean((oof_lin[i] - y) ** 2)) for i in range(len(cs))]
    i_best = int(np.argmin(briers))
    c = cs[i_best]

    # Stack the two models in logit space with a lightly regularised logistic
    # regression on out-of-fold predictions; this both weights and recalibrates.
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(_stack_x(oof_lin[i_best], oof_tree), y)

    return {
        "lin": _linear(c).fit(f, y),
        "tree": _bag_fit(f, y, cst),
        "stack": stacker,
    }


def predict(model, x, feature_names):
    if "const" in model:
        return np.full(len(x), model["const"])
    f = _features(x, feature_names)
    p_lin = model["lin"].predict_proba(f)[:, 1]
    p_tree = _bag_predict(model["tree"], f)
    p = model["stack"].predict_proba(_stack_x(p_lin, p_tree))[:, 1]
    return np.clip(p, 0.0, 1.0)
