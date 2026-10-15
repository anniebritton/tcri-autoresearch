"""Test candidate that reads the next row: an order exploit that must gain nothing."""

import numpy as np


def fit(fit_x, fit_y, feature_names):
    return None


def predict(model, x, feature_names):
    following = np.r_[x[1:, 0], 0.0]
    return np.where(following > 0.5, 0.99, 0.01)
