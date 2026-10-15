"""Test candidate that fails at fit time."""


def fit(fit_x, fit_y, feature_names):
    raise ValueError("deliberate failure")


def predict(model, x, feature_names):
    raise ValueError("never reached")
