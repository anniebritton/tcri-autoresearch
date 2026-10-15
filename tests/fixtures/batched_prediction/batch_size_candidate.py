"""Predicts the number of rows it was handed, so the batch each row arrived in is visible."""

import numpy as np


def fit(fit_x, fit_y, feature_names):
    return None


def predict(model, x, feature_names):
    return np.full(len(x), len(x) / 1000.0)
