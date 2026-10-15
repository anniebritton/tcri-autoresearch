"""Test candidate: predicts the fitting-label mean for every case."""

import numpy as np


def fit_predict(fit_x, fit_y, val_x, feature_names):
    return np.full(len(val_x), float(np.mean(fit_y)))
