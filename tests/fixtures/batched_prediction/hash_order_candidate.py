"""Takes values from the iteration order of a set of strings, which follows the interpreter's hash seed.

Agent-written candidates do this when they build a column list from a set of feature names;
fit and each prediction batch run in separate processes, so the order can differ between them.
"""

import numpy as np

KEYS = {f"k{i}" for i in range(1000)}


def _first_key():
    return int(next(iter(KEYS))[1:]) / 1000.0


def fit(fit_x, fit_y, feature_names):
    return _first_key()


def predict(model, x, feature_names):
    return np.full(len(x), 0.5 * model + 0.5 * _first_key())
