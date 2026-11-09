"""Generated candidate for the scripted non-agent search arm. Do not edit by hand."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PARAMS = {'kind': 'random_forest', 'n_estimators': 400, 'max_depth': None, 'min_samples_leaf': 5, 'max_features': 'sqrt', 'class_weight': 'balanced_subsample'}


def fit(fit_x, fit_y, feature_names):
    kind = PARAMS["kind"]
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        model = make_pipeline(
            SimpleImputer(strategy=PARAMS["impute"]),
            StandardScaler(),
            LogisticRegression(
                C=PARAMS["C"],
                penalty=PARAMS["penalty"],
                class_weight=PARAMS["class_weight"],
                max_iter=3000,
            ),
        )
    elif kind == "gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            learning_rate=PARAMS["learning_rate"],
            max_iter=PARAMS["max_iter"],
            max_leaf_nodes=PARAMS["max_leaf_nodes"],
            min_samples_leaf=PARAMS["min_samples_leaf"],
            l2_regularization=PARAMS["l2_regularization"],
            random_state=0,
        )
    else:
        from sklearn.ensemble import RandomForestClassifier

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=PARAMS["n_estimators"],
                max_depth=PARAMS["max_depth"],
                min_samples_leaf=PARAMS["min_samples_leaf"],
                max_features=PARAMS["max_features"],
                class_weight=PARAMS["class_weight"],
                random_state=0,
                n_jobs=-1,
            ),
        )

    model.fit(fit_x, fit_y)
    return model


def predict(model, x, feature_names):
    probabilities = model.predict_proba(x)[:, 1]
    return np.clip(probabilities, 1e-6, 1 - 1e-6)
