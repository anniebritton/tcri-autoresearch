"""Split demonstration: one fixed model under three ways of splitting the fitting period.

Descriptive only (docs/protocol.md, "Split Demonstration"). It uses fitting-partition
labels, runs no agent, and does not choose the core partition rule. The fixed model is
`candidates/baseline.py`, scored out of fold with five folds under the three schemes
below. It is fitted and applied in this process rather than through the candidate
boundary: the baseline is fixed, evaluator-owned code whose prediction for a row
depends on that row alone, so the batching that guards against cross-case linkage in
arbitrary candidates changes nothing here. The schemes:

* random case splitting, which lets adjacent cases from one cyclone sit on both sides;
* random splitting grouped by physical cyclone; and
* blocked splitting by season, five contiguous runs of seasons.

Intervals resample whole cyclones, as every interval in the study does.
"""

from __future__ import annotations

import importlib.util

import numpy as np

from tcri import config
from tcri.evaluator import Evaluator

FOLDS = 5
SPLIT_SEED = 20261017
BASELINE = config.REPO_ROOT / "candidates" / "baseline.py"


def _folds(meta, scheme: str, rng: np.random.Generator) -> np.ndarray:
    if scheme == "random_case":
        return rng.permutation(len(meta)) % FOLDS
    if scheme == "grouped_cyclone":
        cyclones = meta["physical_id"].unique()
        fold_of = dict(zip(cyclones, rng.permutation(len(cyclones)) % FOLDS))
        return meta["physical_id"].map(fold_of).to_numpy()
    if scheme == "blocked_season":
        blocks = np.array_split(np.sort(meta["season"].unique()), FOLDS)
        fold_of = {season: index for index, block in enumerate(blocks) for season in block}
        return meta["season"].map(fold_of).to_numpy()
    raise ValueError(scheme)


def _cluster_interval(losses: np.ndarray, clusters: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile interval for a mean loss, resampling clusters with replacement."""
    codes, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=losses)
    counts = np.bincount(index)
    draws = rng.integers(0, len(codes), size=(config.BOOTSTRAP_RESAMPLES, len(codes)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = (1 - config.INTERVAL_LEVEL) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def run(evaluator: Evaluator | None = None) -> dict:
    evaluator = evaluator or Evaluator()
    evaluator.prepare()
    x, y, meta = evaluator.matrices("fit")
    spec = importlib.util.spec_from_file_location("baseline_candidate", BASELINE)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)

    rng = np.random.default_rng(SPLIT_SEED)
    losses = {}
    for scheme in ("random_case", "grouped_cyclone", "blocked_season"):
        fold = _folds(meta, scheme, rng)
        predictions = np.empty(len(y))
        for k in range(FOLDS):
            held = fold == k
            model = baseline.fit(x[~held], y[~held], evaluator.features)
            predictions[held] = baseline.predict(model, x[held], evaluator.features)
        losses[scheme] = (predictions - y) ** 2

    clusters = meta["physical_id"].to_numpy()
    boot = np.random.default_rng(config.BOOTSTRAP_SEED)
    result = {"cases": len(y), "cyclones": int(meta["physical_id"].nunique()), "schemes": {}}
    for scheme, loss in losses.items():
        low, high = _cluster_interval(loss, clusters, boot)
        difference = loss - losses["grouped_cyclone"]
        d_low, d_high = _cluster_interval(difference, clusters, boot)
        result["schemes"][scheme] = {
            "brier": float(loss.mean()),
            "interval": [low, high],
            "minus_grouped": float(difference.mean()),
            "minus_grouped_interval": [d_low, d_high],
        }
    return result
