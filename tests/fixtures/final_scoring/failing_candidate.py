"""Test candidate that fails at fit time."""


def fit_predict(fit_x, fit_y, val_x, feature_names):
    raise ValueError("deliberate failure")
