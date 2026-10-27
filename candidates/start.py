"""Starting candidate: the fitting-period event frequency for every case.

This file meets the contract and nothing more. `fit` sees fitting data and returns a
picklable model; `predict` sees one batch of target rows and returns one probability
per row. Everything else about the model is open.
"""

from __future__ import annotations

import numpy as np


def fit(fit_x, fit_y, feature_names):
    return float(np.mean(fit_y))


def predict(model, x, feature_names):
    return np.full(len(x), model)
