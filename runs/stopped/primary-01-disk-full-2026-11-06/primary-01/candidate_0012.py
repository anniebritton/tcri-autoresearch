"""Rapid-intensification probability: blend of a regularised logistic regression and a
gradient-boosted tree model, both on raw SHIPS-style predictors plus physically
motivated derived features (recent intensity trend, MPI headroom, shear, moisture).
The logistic regularisation strength and the boosting round count are chosen by Brier
score on storm-grouped folds (basin by week-of-year blocks), the tree model is bagged
over seeds, and the two are combined by a logit-space stacker fitted on out-of-fold
predictions from the fitting data only.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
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


def _trees(n, seed=0):
    leaf = int(max(20, min(80, n // 60)))
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=400,
        max_leaf_nodes=15,
        min_samples_leaf=leaf,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=False,
        random_state=seed,
    )


_SEEDS = (0, 1, 2)


def _bag_fit(f, y, n_iter=400):
    return [_trees(len(y), s).set_params(max_iter=n_iter).fit(f, y) for s in _SEEDS]


def _bag_predict(models, f):
    return np.mean([m.predict_proba(f)[:, 1] for m in models], axis=0)


def _bag_staged(models, f, checkpoints):
    """Bagged probabilities after each checkpoint number of boosting rounds."""
    out = np.zeros((len(checkpoints), f.shape[0]))
    for m in models:
        for k, p in enumerate(m.staged_predict_proba(f), start=1):
            if k in checkpoints:
                out[checkpoints.index(k)] += p[:, 1]
    return out / len(models)


def _groups(x, feature_names):
    """Pseudo-storm groups: cases from one cyclone share basin and nearby dates, so
    week-of-year blocks per basin keep most of a storm's cases in the same fold."""
    names = list(feature_names)
    doy = np.nan_to_num(_col(x, names, "day_of_year"), nan=0.0)
    basin = np.nan_to_num(_col(x, names, "basin_is_al"), nan=0.0)
    return (basin > 0.5).astype(int) * 1000 + np.floor(doy / 7.0).astype(int)


def _folds(x, y, feature_names):
    g = _groups(x, feature_names)
    n_pos = int(np.bincount(y, minlength=2).min())
    n_splits = int(min(5, max(2, n_pos)))
    if len(np.unique(g)) >= 2 * n_splits:
        splits = list(GroupKFold(n_splits=n_splits).split(x, y, g))
        if all(len(np.unique(y[tr])) == 2 for tr, _ in splits):
            return splits
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    return list(skf.split(x, y))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _stack_x(p_lin, p_tree):
    return np.column_stack([_logit(p_lin), _logit(p_tree)])


def fit(fit_x, fit_y, feature_names):
    f = _features(fit_x, feature_names)
    y = np.asarray(fit_y).astype(int).ravel()
    n = len(y)
    if len(np.unique(y)) < 2:
        return {"const": float(np.mean(y)) if n else 0.0}

    cs = [0.001, 0.003, 0.01, 0.03, 0.1]
    checkpoints = list(range(100, 701, 50))
    oof_lin = np.zeros((len(cs), n))
    oof_tree = np.zeros((len(checkpoints), n))
    for tr, te in _folds(fit_x, y, feature_names):
        for i, c in enumerate(cs):
            oof_lin[i, te] = _linear(c).fit(f[tr], y[tr]).predict_proba(f[te])[:, 1]
        bag = _bag_fit(f[tr], y[tr], checkpoints[-1])
        oof_tree[:, te] = _bag_staged(bag, f[te], checkpoints)

    # Round count chosen on storm-grouped folds, so serial correlation between a
    # cyclone's consecutive cases does not reward overfitting.
    tree_briers = [float(np.mean((oof_tree[k] - y) ** 2)) for k in range(len(checkpoints))]
    k_best = int(np.argmin(tree_briers))
    n_iter = checkpoints[k_best]

    briers = [float(np.mean((oof_lin[i] - y) ** 2)) for i in range(len(cs))]
    i_best = int(np.argmin(briers))
    c = cs[i_best]

    # Stack the two models in logit space with a lightly regularised logistic
    # regression on out-of-fold predictions; this both weights and recalibrates.
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(_stack_x(oof_lin[i_best], oof_tree[k_best]), y)

    return {
        "lin": _linear(c).fit(f, y),
        "tree": _bag_fit(f, y, n_iter),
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
