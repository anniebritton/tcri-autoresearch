"""Baseline candidate: regularized logistic regression on standardized predictors.

This is the starting point the agent is given to revise, and the reference the scripted
search perturbs. It is deliberately plain: median imputation, standardization, and an
L2 logistic regression.

The contract is one function. Everything else about the study lives on the evaluator
side.
"""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_predict(fit_x, fit_y, val_x, feature_names):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0),
    )
    model.fit(fit_x, fit_y)
    probabilities = model.predict_proba(val_x)[:, 1]
    return np.clip(probabilities, 1e-6, 1 - 1e-6)
