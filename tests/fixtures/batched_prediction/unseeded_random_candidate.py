"""Draws from NumPy's and Python's global generators in fit and in predict, with no seed of its own.

Agent-written candidates do this whenever they leave `random_state` unset, for instance in
a random forest or in gradient boosting with early stopping.
"""

import random

import numpy as np


def fit(fit_x, fit_y, feature_names):
    return float(np.mean(fit_y)) + 0.01 * float(np.random.random()) + 0.001 * random.random()


def predict(model, x, feature_names):
    return np.clip(model + 0.01 * np.random.random(len(x)) + 0.001 * random.random(), 0.0, 1.0)
