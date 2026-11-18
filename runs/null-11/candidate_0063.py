"""Rapid-intensification probability: stack of a regularised logistic regression on
physically motivated SHIPS-RII-style predictors, a shallow gradient-boosted tree model
averaged over seeds and monotonically constrained on established RI predictors, and a
random forest, an extremely randomised forest and a seed-averaged small neural network, the trees and network using all columns plus the
engineered predictors. A logistic stacker with non-negative weights on the members'
logits, fitted out of fold, learns the member weights and the calibration together.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler
from scipy.optimize import minimize


def _col(x, names, name):
    if name in names:
        return x[:, names.index(name)].astype(np.float64)
    return np.full(len(x), np.nan)


def _engineered(x, feature_names):
    names = list(feature_names)
    c = lambda n: _col(x, names, n)  # noqa: E731
    v0 = c("init_intensity_kt")
    v6 = c("intensity_6h_before_kt")
    v12 = c("intensity_12h_before_kt")
    vmpi = c("VMPI_h+000")
    pot = vmpi - v0
    dv12 = v0 - v12
    dv6 = v0 - v6
    shear = c("SHDC_h+000") / 10.0
    shrd = c("SHRD_h+000") / 10.0
    rhlo = c("RHLO_h+000")
    rhmd = c("RHMD_h+000")
    ohc = c("NOHC_h+000")
    sst = c("NSST_h+000") / 10.0
    d200 = c("D200_h+000")
    z850 = c("Z850_h+000")
    irsd = c("IRM1_p05") / 10.0
    pct30 = c("IRM1_p08")
    pct50 = c("IRM1_p10")
    tb_core = c("IRM1_p13") / 10.0
    tb_core3 = c("IRM3_p13") / 10.0
    pw_up = c("PW20_h+000") / 10.0
    epos = c("EPOS_h+000") / 10.0
    land = c("distance_to_land_km")
    feats = [
        v0,
        v0 ** 2 / 100.0,
        pot,
        np.clip(pot, 0, None) ** 2 / 100.0,
        dv12,
        dv6,
        shear,
        shrd,
        shear * np.sqrt(np.clip(v0, 0, None)),
        rhlo,
        rhmd,
        ohc,
        np.log1p(np.clip(ohc, 0, None)),
        sst,
        d200,
        z850,
        irsd,
        pct30,
        pct50,
        tb_core,
        tb_core - tb_core3,
        pw_up,
        epos,
        np.log1p(np.clip(land, 0, None)),
        c("basin_is_al"),
        c("TWXC_h+000") / 10.0,
        c("init_lat"),
        # Inner-core convective organisation and moisture used by the SHIPS-RII: brightness
        # temperature mean and spread within 200 km, deep cold-cloud coverage, inner TPW and
        # dry upshear air, plus vortex-removed generalised shear and a seasonal cycle.
        c("IRM1_p02") / 10.0,
        c("IRM1_p03") / 10.0,
        c("IRM1_p09"),
        c("PW21_h+000") / 10.0,
        c("PW19_h+000"),
        c("SHGC_h+000") / 10.0,
        np.cos(2.0 * np.pi * (c("day_of_year") - 250.0) / 365.25),
        # Short-term convective trend between the 3 h and 1.5 h GOES images (cooling cloud
        # tops and expanding deep cold-cloud coverage precede RI), and eye-to-eyewall
        # brightness-temperature contrast as a sign of an organised, clearing inner core.
        (c("IRM1_p02") - c("IRM3_p02")) / 10.0,
        c("IRM1_p09") - c("IRM3_p09"),
        c("IRM1_p10") - c("IRM3_p10"),
        (c("IRM1_p12") - c("IRM1_p15")) / 10.0,
    ]
    return np.column_stack(feats)


def _clean(a):
    a = np.asarray(a, dtype=np.float64).copy()
    a[~np.isfinite(a)] = np.nan
    return a


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


class _NonNegStacker:
    """Logistic stacker with non-negative member weights and a light ridge penalty. The
    member logits are highly correlated, and an unconstrained stacker can trade large
    positive and negative weights that fit the out-of-fold noise rather than the signal."""

    def __init__(self, ridge=1.0):
        self.ridge = ridge
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, z, y):
        k = z.shape[1]
        n = len(y)

        def loss(w):
            s = w[0] + z @ w[1:]
            nll = np.sum(np.logaddexp(0.0, s) - y * s)
            g = 1.0 / (1.0 + np.exp(-s)) - y
            grad = np.concatenate([[g.sum()], z.T @ g])
            nll += 0.5 * self.ridge * np.sum(w[1:] ** 2)
            grad[1:] += self.ridge * w[1:]
            return nll / n, grad / n

        w0 = np.concatenate([[0.0], np.full(k, 1.0 / k)])
        bounds = [(None, None)] + [(0.0, None)] * k
        res = minimize(loss, w0, jac=True, method="L-BFGS-B", bounds=bounds)
        self.intercept_ = float(res.x[0])
        self.coef_ = np.asarray(res.x[1:], dtype=np.float64)
        return self

    def predict_proba(self, z):
        p = 1.0 / (1.0 + np.exp(-(self.intercept_ + z @ self.coef_)))
        return np.column_stack([1.0 - p, p])


class Model:
    def __init__(self, lr, gb, rf, et, nn, stacker, base):
        self.lr = lr
        self.nn = nn
        self.gb = gb
        self.rf = rf
        self.et = et
        self.stacker = stacker
        self.base = base

    def predict(self, x, feature_names):
        x = _clean(x)
        eng = _clean(_engineered(x, feature_names))
        xa = np.hstack([x, eng])
        z = _members(self.lr, self.gb, self.rf, self.et, self.nn, eng, xa)
        if self.stacker is not None:
            p = self.stacker.predict_proba(z)[:, 1]
        else:
            p = np.mean(1.0 / (1.0 + np.exp(-z)), axis=1)
        p = np.where(np.isfinite(p), p, self.base)
        return np.clip(p, 0.001, 0.999)


def _members(lr, gb, rf, et, nn, eng, xa):
    """Logits of the five member probabilities, one column per member."""
    p_lr = lr.predict_proba(eng)[:, 1]
    p_gb = np.mean([m.predict_proba(xa)[:, 1] for m in gb], axis=0)
    p_rf = rf.predict_proba(xa)[:, 1]
    p_et = et.predict_proba(xa)[:, 1]
    p_nn = np.mean([m.predict_proba(xa)[:, 1] for m in nn], axis=0)
    return np.column_stack([
        _logit(p_lr),
        _logit(p_gb),
        _logit(np.clip(p_rf, 0.005, 0.995)),
        _logit(np.clip(p_et, 0.005, 0.995)),
        _logit(p_nn),
    ])


# Engineered columns whose effect on RI odds differs between the Atlantic and eastern
# Pacific (potential intensity, recent change, shear, low-level moisture, ocean heat, deep
# convection coverage, inner-core temperature); the linear member gets per-basin slopes.
_BASIN_COLS = [2, 4, 6, 9, 11, 18, 19]
_BASIN_IDX = 24


def _lr_design(eng):
    al = np.nan_to_num(eng[:, _BASIN_IDX], nan=0.5)[:, None]
    return np.hstack([eng, eng[:, _BASIN_COLS] * al])


def _fit_lr(eng, y):
    # Columns that are entirely missing break the imputer's output width; keep_empty_features handles it.
    # Missingness indicators: absent GOES or ocean-heat data is not a typical value, and
    # median imputation alone would hide that from a linear model.
    lr = make_pipeline(
        FunctionTransformer(_lr_design),
        SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )
    return lr.fit(eng, y)


# Signs of well-established single-predictor effects on RI odds, used as monotonic
# constraints in the boosted trees: more potential, moisture, ocean heat, cold inner-core
# cloud and recent intensification help; shear and a warm inner core hurt.
_RAW_SIGNS = {
    "SHDC_h+000": -1,
    "SHRD_h+000": -1,
    "RHLO_h+000": 1,
    "RHMD_h+000": 1,
    "NOHC_h+000": 1,
    "IRM1_p08": 1,
    "IRM1_p09": 1,
    "IRM1_p10": 1,
}
_ENG_SIGNS = {2: 1, 3: 1, 4: 1, 6: -1, 7: -1, 8: -1, 9: 1, 10: 1, 11: 1, 12: 1, 17: 1, 18: 1, 19: -1}


def _monotonic(feature_names, n_eng):
    raw = [_RAW_SIGNS.get(str(n), 0) for n in feature_names]
    eng = [_ENG_SIGNS.get(i, 0) for i in range(n_eng)]
    return np.array(raw + eng, dtype=int)


def _fit_gb(xa, y, seeds, cst=None):
    # Average boosted models over seeds: each draws a different early-stopping holdout and
    # feature subsample, so the bag uses every row and smooths the single-split noise.
    gb = []
    for seed in seeds:
        m = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=300,
            max_leaf_nodes=8,
            min_samples_leaf=40,
            l2_regularization=1.0,
            max_features=0.5,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=seed,
            monotonic_cst=cst,
        )
        gb.append(m.fit(xa, y))
    return gb


def _fit_rf(xa, y):
    # Bagged deep-ish trees give probabilities whose errors differ from boosting's; the
    # stacker decides how much to trust them.
    rf = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=10,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )
    return rf.fit(xa, y)


def _fit_et(xa, y):
    # Random split thresholds average into smoother probability surfaces than the forest's
    # best splits, with errors less correlated with the other tree members.
    et = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=15,
            max_features=0.4,
            n_jobs=-1,
            random_state=0,
        ),
    )
    return et.fit(xa, y)


def _fit_nn(xa, y, seeds):
    # A small, strongly weight-decayed network on rank-normalised inputs gives a smooth
    # nonlinear surface whose errors differ from both the trees and the linear member;
    # averaging seeds removes most of its initialisation noise.
    # No early stopping: it monitors accuracy, which barely moves at a ~6% base rate and
    # stops training after a few epochs; the weight decay does the regularising instead.
    nn = []
    for seed in seeds:
        m = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0),
            MLPClassifier(
                hidden_layer_sizes=(32,),
                alpha=10.0,
                learning_rate_init=0.003,
                max_iter=300,
                random_state=seed,
            ),
        )
        nn.append(m.fit(xa, y))
    return nn


def _stack(xa, eng, y, cst):
    """Out-of-fold member logits, then a logistic stacker on them, which learns member
    weights and calibration jointly. Folds are contiguous blocks so that consecutive fixes
    of one storm (if rows are ordered) mostly stay together, limiting optimistic tree scores."""
    z = np.full((len(y), 5), np.nan)
    for tr, te in KFold(n_splits=5, shuffle=False).split(xa):
        if len(np.unique(y[tr])) < 2:
            return None
        lr = _fit_lr(eng[tr], y[tr])
        gb = _fit_gb(xa[tr], y[tr], range(3), cst)
        rf = _fit_rf(xa[tr], y[tr])
        et = _fit_et(xa[tr], y[tr])
        nn = _fit_nn(xa[tr], y[tr], range(3))
        z[te] = _members(lr, gb, rf, et, nn, eng[te], xa[te])
    stacker = _NonNegStacker(ridge=1.0).fit(z, y.astype(np.float64))
    # Fall back to a plain average if the stacker does not beat it out of fold.
    p_avg = np.mean(1.0 / (1.0 + np.exp(-z)), axis=1)
    if _brier(stacker.predict_proba(z)[:, 1], y) >= _brier(p_avg, y):
        return None
    return stacker


def fit(fit_x, fit_y, feature_names):
    x = _clean(fit_x)
    y = np.asarray(fit_y, dtype=np.float64).round().astype(int)
    base = float(np.mean(y))
    eng = _clean(_engineered(x, feature_names))
    xa = np.hstack([x, eng])
    cst = _monotonic(feature_names, eng.shape[1])
    try:
        stacker = _stack(xa, eng, y, cst)
    except ValueError:
        stacker = None
    lr = _fit_lr(eng, y)
    gb = _fit_gb(xa, y, range(7), cst)
    rf = _fit_rf(xa, y)
    et = _fit_et(xa, y)
    nn = _fit_nn(xa, y, range(5))
    return Model(lr, gb, rf, et, nn, stacker, base)


def predict(model, x, feature_names):
    return model.predict(x, feature_names)
