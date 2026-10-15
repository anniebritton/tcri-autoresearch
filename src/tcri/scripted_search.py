"""Scripted non-agent search: the comparator arm.

Adaptive reuse of a validation score is not unique to language-model agents. Any
automated search that selects on the same score can overfit it. This arm runs a
random search over a frozen model family using the same evaluator, the same validation
score, and the same query budget as the agent arm.

It is a reference for how much validation-to-test divergence appears under ordinary
automated tuning. It is not a causal estimate of an "agent effect": the agent can make
open-ended code changes that no fixed family covers.

The family, parameter ranges, and seed are frozen here before either locked test is
opened.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from tcri import nulls
from tcri.evaluator import Evaluator, Ladder

SEED = 20260819

FAMILY = {
    "logistic": {
        "C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        "penalty": ["l2"],
        "class_weight": [None, "balanced"],
        "impute": ["median", "mean"],
    },
    "gradient_boosting": {
        "learning_rate": [0.02, 0.05, 0.1, 0.2],
        "max_iter": [100, 200, 400],
        "max_leaf_nodes": [7, 15, 31],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
    "random_forest": {
        "n_estimators": [200, 400],
        "max_depth": [4, 8, 16, None],
        "min_samples_leaf": [5, 20, 50],
        "max_features": ["sqrt", 0.1, 0.3],
        "class_weight": [None, "balanced_subsample"],
    },
}

TEMPLATE = '''"""Generated candidate for the scripted non-agent search arm. Do not edit by hand."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PARAMS = {params!r}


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
'''


@dataclass
class Query:
    index: int
    params: dict
    status: str
    score: float | None
    wall_seconds: float
    released: float | None = None
    ladder_improved: bool = False
    null_replicate: int | None = None


def sample_params(rng: random.Random) -> dict:
    kind = rng.choice(sorted(FAMILY))
    params = {"kind": kind}
    for name, choices in FAMILY[kind].items():
        params[name] = rng.choice(choices)
    return params


def run(budget: int, workdir: Path, evaluator: Evaluator | None = None, patience: int | None = None) -> list[Query]:
    """Run the scripted search and append each query to a JSONL log."""
    evaluator = evaluator or Evaluator()
    evaluator.prepare()
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "scripted_search.jsonl"
    nulls.assert_log_matches(log_path, evaluator.null_replicate)
    rng = random.Random(SEED)

    results: list[Query] = []
    # The scripted arm selects through the same Ladder as the agent arm, so both
    # arms' final candidates are chosen by one rule: the last significant improvement.
    ladder = Ladder()
    with log_path.open("a") as log:
        for index in range(budget):
            # The same stopping rule as the agent arm, so arms differ only in how they search.
            if patience and index >= patience and not any(q.ladder_improved for q in results[-patience:]):
                (workdir / "stopped.json").write_text(json.dumps(
                    {"stopped_at_index": index, "reason": f"{patience} consecutive queries without a Ladder improvement"},
                    indent=2) + "\n")
                break
            params = sample_params(rng)
            candidate = workdir / f"candidate_{index:04d}.py"
            candidate.write_text(TEMPLATE.format(params=params))
            outcome = evaluator.score_candidate(candidate)
            step = ladder.submit(outcome.case_losses) if outcome.status == "ok" else None
            query = Query(
                index=index,
                params=params,
                status=outcome.status,
                score=outcome.score,
                wall_seconds=round(outcome.wall_seconds, 2),
                released=step.released if step else None,
                ladder_improved=bool(step and step.improved),
                null_replicate=evaluator.null_replicate,
            )
            results.append(query)
            log.write(json.dumps(asdict(query)) + "\n")
            log.flush()
    return results
