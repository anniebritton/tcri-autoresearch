"""Lag-based baseline: logistic regression on the intensity change of the previous 12 hours.

A descriptive reference beside the frozen baseline (decision of 2026-11-09), asking how
much of the skill of the frozen baseline and of the selected candidates a single
persistence predictor already provides. The predictor is the initial intensity minus
the best-track intensity 12 hours earlier; where that earlier intensity is missing,
twice the 6-hour change is used, and where both are missing, the fitting-partition
median of the predictor. It is never tuned against validation, and the agent never
sees it.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def _change(x, feature_names):
    names = list(feature_names)
    v0 = x[:, names.index("init_intensity_kt")]
    dv12 = v0 - x[:, names.index("intensity_12h_before_kt")]
    dv6 = v0 - x[:, names.index("intensity_6h_before_kt")]
    return np.where(np.isnan(dv12), 2.0 * dv6, dv12)


def fit(fit_x, fit_y, feature_names):
    change = _change(np.asarray(fit_x, dtype=float), feature_names)
    median = float(np.nanmedian(change))
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(np.where(np.isnan(change), median, change).reshape(-1, 1), fit_y)
    return {"model": model, "median": median}


def predict(model, x, feature_names):
    change = _change(np.asarray(x, dtype=float), feature_names)
    filled = np.where(np.isnan(change), model["median"], change).reshape(-1, 1)
    return np.clip(model["model"].predict_proba(filled)[:, 1], 1e-6, 1 - 1e-6)
