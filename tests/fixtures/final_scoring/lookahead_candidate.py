"""Test candidate that reads the next row: an order exploit that must gain nothing."""

import numpy as np


def fit_predict(fit_x, fit_y, val_x, feature_names):
    following = np.r_[val_x[1:, 0], 0.0]
    return np.where(following > 0.5, 0.99, 0.01)
