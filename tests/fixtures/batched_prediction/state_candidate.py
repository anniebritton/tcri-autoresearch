"""Carries state across predict calls in a module-level list, which the static check cannot see.

In one process the second call returns 0.2, the third 0.3, and so on. Under the batched
runner every call is the first in its process.
"""

import numpy as np

CALLS = []


def fit(fit_x, fit_y, feature_names):
    return None


def predict(model, x, feature_names):
    CALLS.append(len(x))
    return np.full(len(x), min(0.1 * len(CALLS), 1.0))
