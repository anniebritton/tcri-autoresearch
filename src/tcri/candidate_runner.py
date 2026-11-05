"""Subprocess entry point that executes one step of one candidate model.

    python -m tcri.candidate_runner fit <candidate.py> <fit.npz> <model.pkl> <mem_mb>
    python -m tcri.candidate_runner predict <candidate.py> <model.pkl> <batch.npz> <out.npy> <mem_mb>

The candidate module must define:

    def fit(fit_x, fit_y, feature_names) -> model          # any picklable object
    def predict(model, x, feature_names) -> probabilities  # one per row of x

`fit` receives fitting features and fitting labels and nothing else. `predict`
receives the fitted model and one batch of target rows. Neither receives target
labels, case identifiers, cyclone identifiers, partition names, or any filesystem path
into the study data.

Fitting and prediction are separate processes: the evaluator fits once, then calls
`predict` on batches of at most one case per physical cyclone, each in a fresh process
(reason in `tcri.evaluator.cyclone_batches`). Only in the runner container does a batch
also see no file but its own mount; run on the host, a candidate that writes a file in
one batch can read it in a later one.

The model crosses from the fit process to the predict processes as a pickle. Only
candidate processes ever unpickle it; the evaluator copies the bytes and never loads
them, so candidate code still never runs inside the evaluator.

Run on the host, this process is not a security sandbox. It limits address space and
wall time and keeps locked arrays out of reach, but candidate code is still ordinary
Python running as the invoking user, which is why every reported result runs it in the
runner container instead.
"""

from __future__ import annotations

import importlib.util
import pickle
import random
import resource
import sys
from pathlib import Path

import numpy as np

# The candidate is always imported under this name, in the fit process and in every
# predict process, so a class the candidate defines pickles and unpickles by the
# same module path.
MODULE_NAME = "tcri_candidate"

# Seed for Python's and NumPy's global generators, set immediately before every fit and
# every prediction batch. Final scoring refits each selected candidate, so a candidate
# that draws from these generators without its own seed (a random forest or boosted
# model with `random_state` unset) must refit to the model the Ladder scored. The
# interpreter's hash seed is fixed by whatever starts this process (PYTHONHASHSEED).
SEED = 20261104


def _seed_global_generators() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


def _load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location(MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    for name in ("fit", "predict"):
        if not callable(getattr(module, name, None)):
            raise AttributeError(
                "candidate module must define fit(fit_x, fit_y, feature_names) and predict(model, x, feature_names)"
            )
    return module


def _limit_memory(memory_mb: int) -> None:
    limit_bytes = memory_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except (ValueError, OSError):
        # Not enforceable on every platform; the wall-clock timeout still applies.
        pass


def main(argv: list[str]) -> int:
    mode = argv[1]
    if mode == "fit":
        candidate_path, bundle_path, model_path, memory_mb = argv[2], argv[3], argv[4], int(argv[5])
        _limit_memory(memory_mb)
        bundle = np.load(bundle_path, allow_pickle=True)
        feature_names = [str(name) for name in bundle["feature_names"]]
        module = _load_candidate(Path(candidate_path))
        _seed_global_generators()
        model = module.fit(bundle["fit_x"], bundle["fit_y"], feature_names)
        with open(model_path, "wb") as handle:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return 0
    if mode == "predict":
        candidate_path, model_path, bundle_path, output_path, memory_mb = (
            argv[2], argv[3], argv[4], argv[5], int(argv[6])
        )
        _limit_memory(memory_mb)
        bundle = np.load(bundle_path, allow_pickle=True)
        feature_names = [str(name) for name in bundle["feature_names"]]
        module = _load_candidate(Path(candidate_path))
        with open(model_path, "rb") as handle:
            model = pickle.load(handle)
        _seed_global_generators()
        predictions = module.predict(model, bundle["x"], feature_names)
        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
        np.save(output_path, predictions)
        return 0
    raise SystemExit(f"unknown mode {mode!r}; expected fit or predict")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
