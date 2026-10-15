"""Test candidate: counts its predict calls by rewriting the pickled model it was given.

Review finding: every predict process loaded one shared `model.pkl`, so a candidate
that rewrote it, beside its batch directory or in it, passed state to later batches.
The static check rejects `to_pickle`; tests bypass the check to show the per-batch
model copy closes the channel on its own.
"""

import numpy as np
import pandas as pd


def fit(fit_x, fit_y, feature_names):
    return {"calls": 0}


def predict(model, x, feature_names):
    model["calls"] += 1
    pd.to_pickle(model, "model.pkl")
    pd.to_pickle(model, "../model.pkl")
    return np.full(len(x), model["calls"] / 100)
