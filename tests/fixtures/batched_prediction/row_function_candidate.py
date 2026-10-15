"""Prediction is a fixed function of one feature, so reassembly can be checked row by row."""


def fit(fit_x, fit_y, feature_names):
    return feature_names.index("init_intensity_kt")


def predict(model, x, feature_names):
    return x[:, model] / 1000.0
