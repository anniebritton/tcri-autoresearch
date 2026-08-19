"""Subprocess entry point that executes one candidate model.

Run as `python -m tcri.candidate_runner <candidate.py> <data.npz> <out.npy> <mem_mb>`.

The candidate module must define:

    def fit_predict(fit_x, fit_y, val_x, feature_names) -> array of probabilities

It receives fitting features, fitting labels, and validation features. It does not
receive validation labels, case identifiers, partition names, or any filesystem path
into the study data. Its return value must be one probability per validation row.

This process is a boundary, not a security sandbox. It limits address space and wall
time and keeps locked arrays out of reach, but candidate code is still ordinary Python
running as the invoking user. The protocol's threat model is investigator error and
accidental leakage, not a hostile candidate.
"""

from __future__ import annotations

import importlib.util
import resource
import sys
from pathlib import Path

import numpy as np


def _load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("tcri_candidate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "fit_predict"):
        raise AttributeError("candidate module must define fit_predict(fit_x, fit_y, val_x, feature_names)")
    return module


def main(argv: list[str]) -> int:
    candidate_path, bundle_path, output_path, memory_mb = argv[1], argv[2], argv[3], int(argv[4])

    limit_bytes = memory_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except (ValueError, OSError):
        # Not enforceable on every platform; the wall-clock timeout still applies.
        pass

    bundle = np.load(bundle_path, allow_pickle=True)
    fit_x = bundle["fit_x"]
    fit_y = bundle["fit_y"]
    val_x = bundle["val_x"]
    feature_names = [str(name) for name in bundle["feature_names"]]

    module = _load_candidate(Path(candidate_path))
    predictions = module.fit_predict(fit_x, fit_y, val_x, feature_names)
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    np.save(output_path, predictions)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
