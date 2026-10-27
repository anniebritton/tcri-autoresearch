"""Baseline candidate: regularized logistic regression on standardized predictors.

This is the frozen reference in the primary estimand. It is never tuned against
validation, so its validation-to-locked-test change measures shift over time alone. It
is deliberately plain: median imputation, standardization, and an L2 logistic
regression. The agent never sees it; agent runs start from `candidates/start.py`.

The contract is two functions. `fit` sees fitting data and returns a picklable model;
`predict` sees one batch of target rows. Everything else about the study lives on the
evaluator side.
"""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(fit_x, fit_y, feature_names):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0),
    )
    model.fit(fit_x, fit_y)
    return model


def predict(model, x, feature_names):
    probabilities = model.predict_proba(x)[:, 1]
    return np.clip(probabilities, 1e-6, 1 - 1e-6)
