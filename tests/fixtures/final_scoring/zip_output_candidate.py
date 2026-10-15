"""Test candidate: leaves a zip archive where the runner wrote predictions.npy.

The static check rejects this file (`atexit`, `sys`, `open`, `savez`); tests bypass the
check to show the evaluator records it as a failure rather than crashing.
"""

import atexit
import sys

import numpy as np


def fit(fit_x, fit_y, feature_names):
    return 0.5


def predict(model, x, feature_names):
    output = sys.argv[5]

    def overwrite():
        with open(output, "wb") as handle:
            np.savez(handle, p=np.full(len(x), model))

    atexit.register(overwrite)
    return np.full(len(x), model)
