"""No-link control: the fitting-label mean for every case, the linkage candidate's fallback."""

import numpy as np


def fit(fit_x, fit_y, feature_names):
    return float(np.mean(fit_y))


def predict(model, x, feature_names):
    return np.full(len(x), model)
