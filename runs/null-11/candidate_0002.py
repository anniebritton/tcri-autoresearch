"""Rapid-intensification probability: a regularised logistic regression on
physically motivated SHIPS-RII-style predictors, a shallow gradient-boosted tree
model and an extra-trees forest on all columns plus the engineered predictors,
stacked by a logistic regression on out-of-fold logits.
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
    ]
    return np.column_stack(feats)


def _clean(a):
    a = np.asarray(a, dtype=np.float64).copy()
    a[~np.isfinite(a)] = np.nan
    return a


class Model:
    def __init__(self, lr, gb, et, stack, base):
        self.lr = lr
        self.gb = gb
        self.et = et
        self.stack = stack
        self.base = base

    def predict(self, x, feature_names):
        x = _clean(x)
        eng = _clean(_engineered(x, feature_names))
        xa = np.hstack([x, eng])
        z = _logits(
            self.lr.predict_proba(eng)[:, 1],
            self.gb.predict_proba(xa)[:, 1],
            self.et.predict_proba(xa)[:, 1],
        )
        if self.stack is not None:
            p = self.stack.predict_proba(z)[:, 1]
        else:
            p = np.mean(1.0 / (1.0 + np.exp(-z)), axis=1)
        p = np.where(np.isfinite(p), p, self.base)
        return np.clip(p, 0.001, 0.999)


def _logits(*ps):
    z = [np.log(np.clip(p, 0.002, 0.998) / (1.0 - np.clip(p, 0.002, 0.998))) for p in ps]
    return np.column_stack(z)


def _make_lr():
    # Columns that are entirely missing break the imputer's output width; keep_empty_features handles it.
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def _make_gb():
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_features=0.5,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=0,
    )


def _make_et():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=10,
            max_features=0.3,
            n_jobs=-1,
            random_state=0,
        ),
    )


def fit(fit_x, fit_y, feature_names):
    x = _clean(fit_x)
    y = np.asarray(fit_y, dtype=np.float64).round().astype(int)
    base = float(np.mean(y))
    eng = _clean(_engineered(x, feature_names))
    xa = np.hstack([x, eng])

    # Stack the three base models with a logistic regression on out-of-fold logits,
    # which both weights and recalibrates them.
    stack = None
    if y.sum() >= 20 and (len(y) - y.sum()) >= 20:
        oof = np.zeros((len(y), 3))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in folds.split(xa, y):
            oof[te] = _logits(
                _make_lr().fit(eng[tr], y[tr]).predict_proba(eng[te])[:, 1],
                _make_gb().fit(xa[tr], y[tr]).predict_proba(xa[te])[:, 1],
                _make_et().fit(xa[tr], y[tr]).predict_proba(xa[te])[:, 1],
            )
        stack = LogisticRegression(C=1.0, max_iter=1000).fit(oof, y)

    lr = _make_lr().fit(eng, y)
    gb = _make_gb().fit(xa, y)
    et = _make_et().fit(xa, y)
    return Model(lr, gb, et, stack, base)


def predict(model, x, feature_names):
    return model.predict(x, feature_names)
