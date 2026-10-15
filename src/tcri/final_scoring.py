"""Final scoring of frozen candidates, and the primary estimand.

The study's results come from here: each selected candidate and the frozen baseline,
fitted on the fitting partition and scored case by case on one requested partition.
Validation scoring produces the first half of the primary estimand; locked-test
scoring produces the second, once.

Three rules make the locked result auditable:

* A locked partition needs the evaluator's existing unlock (an `Evaluator` built with
  `allow_locked=True`, which requires the unlock environment variable and appends to
  the unlock audit). Nothing here adds a second way in.
* Each candidate is scored on a locked partition at most once. The ledger key is the
  candidate file's SHA-256, the partition, and the fit variant. The ledger entry is
  written before any prediction is made, so a session that crashes mid-scoring still
  consumes its one scoring; recovering from that is an investigator decision, recorded
  by hand, not a retry.
* The 25 and 35 kt sensitivity labels are always scored in the same pass as the 30 kt
  primary labels, so a sensitivity analysis never needs a second locked scoring. The
  modern-era refit (fit seasons from `MODERN_ERA_START`) is a different fitted model
  and carries its own ledger key.

The fitting-period base-rate reference is the frozen 1982-2015 per-basin event
frequency for both fit variants: the reference is protocol, not part of the model.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tcri import analysis, config
from tcri.evaluator import Evaluator, LockedPartitionError

THRESHOLDS_KT = (config.RI_THRESHOLD_KT, *config.SENSITIVITY_THRESHOLDS_KT)
FIT_VARIANTS = ("full", "modern")


class AlreadyScoredError(RuntimeError):
    """Raised when a candidate has already been scored on a locked partition."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ledger_keys(ledger_path: Path) -> set[tuple[str, str, str]]:
    if not ledger_path.exists():
        return set()
    keys = set()
    for line in ledger_path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("event") == "final_scoring_started":
                keys.add((record["candidate_sha256"], record["partition"], record["fit_variant"]))
    return keys


def _append(ledger_path: Path, record: dict) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _fit_rows(evaluator: Evaluator, fit_variant: str) -> tuple[np.ndarray, np.ndarray]:
    fit_x, fit_y, fit_meta = evaluator.matrices("fit")
    if fit_variant == "modern":
        keep = fit_meta["season"].to_numpy() >= config.MODERN_ERA_START
        return fit_x[keep], fit_y[keep]
    return fit_x, fit_y


def score_final(
    evaluator: Evaluator,
    candidates: dict[str, Path],
    partition: str,
    fit_variant: str = "full",
    isolation: str = "process",
    ledger_path: Path | None = None,
    out_dir: Path | None = None,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
) -> dict:
    """Score frozen candidates on one partition and write `<out_dir>/<partition>-<fit_variant>.json/.npz`.

    `candidates` maps a name to a file and must contain `baseline`. Every candidate is
    compared with the frozen base-rate reference, and every other candidate with the
    baseline, on identical cases.
    """
    if "baseline" not in candidates:
        raise ValueError("final scoring needs the frozen baseline under the name 'baseline'")
    if fit_variant not in FIT_VARIANTS:
        raise ValueError(f"fit_variant must be one of {FIT_VARIANTS}")
    if partition not in config.PARTITIONS:
        raise ValueError(f"unknown partition {partition!r}")
    ledger_path = Path(ledger_path or config.FINAL_SCORING_LEDGER_PATH)
    out_dir = Path(out_dir or config.FINAL_SCORING_DIR)
    hashes = {name: file_sha256(path) for name, path in candidates.items()}

    locked = partition in config.LOCKED_PARTITIONS
    if locked:
        if not (evaluator.allow_locked and os.environ.get(config.UNLOCK_ENV_VAR)):
            raise LockedPartitionError(
                f"partition {partition!r} is locked; final scoring needs the evaluator's recorded unlock"
            )
        done = _ledger_keys(ledger_path)
        repeats = [name for name, sha in hashes.items() if (sha, partition, fit_variant) in done]
        if repeats:
            raise AlreadyScoredError(
                f"already scored on {partition} ({fit_variant} fit): {', '.join(sorted(repeats))}; "
                "a locked partition is scored once per candidate"
            )
        utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for name, sha in hashes.items():
            _append(ledger_path, {
                "event": "final_scoring_started", "candidate": name, "candidate_path": str(candidates[name]),
                "candidate_sha256": sha, "partition": partition, "fit_variant": fit_variant, "utc": utc,
            })

    fit_x, fit_y = _fit_rows(evaluator, fit_variant)
    target_x, _, meta = evaluator.matrices(partition)
    labels = {t: evaluator.labels_at(partition, t) for t in THRESHOLDS_KT}
    rates = evaluator.base_rate_reference()
    reference = meta["basin"].map(lambda basin: rates.get(basin, rates["_all"])).to_numpy(dtype=float)
    # Fixed-width strings, not object arrays, so the saved case file loads without pickle.
    clusters = meta["physical_id"].to_numpy(dtype=str)
    basins = meta["basin"].to_numpy(dtype=str)
    seasons = meta["season"].to_numpy()

    predictions: dict[str, np.ndarray] = {}
    failures: dict[str, dict] = {}
    for name, path in candidates.items():
        p, failure = evaluator.predict(Path(path), fit_x, fit_y, target_x, isolation=isolation)
        if failure is not None:
            failures[name] = {"status": failure.status, "detail": failure.detail, "stderr_tail": failure.stderr_tail}
        else:
            predictions[name] = p

    boot = {"n_resamples": n_resamples}
    results: dict = {}
    for threshold, y in labels.items():
        per_threshold = {}
        for name, p in predictions.items():
            entry = {
                "summary": analysis.summary(p, reference, y),
                "vs_reference": analysis.by_basin(p, reference, y, clusters, basins, **boot),
                "per_season_vs_reference": analysis.per_season(p, reference, y, clusters, seasons),
                "jackknife_vs_reference": analysis.leave_one_season_out(p, reference, y, seasons),
                "reliability": analysis.reliability(p, y, clusters, **boot),
            }
            if name != "baseline" and "baseline" in predictions:
                base = predictions["baseline"]
                entry["vs_baseline"] = analysis.by_basin(p, base, y, clusters, basins, **boot)
                entry["per_season_vs_baseline"] = analysis.per_season(p, base, y, clusters, seasons)
                entry["jackknife_vs_baseline"] = analysis.leave_one_season_out(p, base, y, seasons)
            per_threshold[name] = entry
        results[f"{threshold}kt"] = per_threshold

    record = {
        "partition": partition,
        "fit_variant": fit_variant,
        "fit_rows": int(len(fit_y)),
        "isolation": isolation,
        "candidates": {name: {"path": str(path), "sha256": hashes[name]} for name, path in candidates.items()},
        "failures": failures,
        "reference": rates,
        "bootstrap": {"resamples": n_resamples, "seed": config.BOOTSTRAP_SEED, "level": config.INTERVAL_LEVEL},
        "reliability_bin_edges": list(config.RELIABILITY_BIN_EDGES),
        "results": results,
        "scored_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{partition}-{fit_variant}"
    stem.with_suffix(".json").write_text(json.dumps(record, indent=2, default=float) + "\n")
    np.savez(
        stem.with_suffix(".npz"),
        clusters=clusters, basins=basins, seasons=seasons, reference=reference,
        **{f"labels_{t}kt": y for t, y in labels.items()},
        **{f"pred_{name}": p for name, p in predictions.items()},
        candidate_sha256=np.array([f"{name}={sha}" for name, sha in sorted(hashes.items())]),
    )
    if locked:
        _append(ledger_path, {
            "event": "final_scoring_completed", "partition": partition, "fit_variant": fit_variant,
            "output": str(stem.with_suffix(".json")),
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        })
    return record


def primary_estimand(
    validation_npz: Path,
    locked_npz: Path,
    threshold_kt: int = config.RI_THRESHOLD_KT,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
) -> dict:
    """Difference of differences for every selected candidate, pooled and by basin.

    Reads the case-level outputs of two `score_final` runs. Refuses to combine runs
    whose candidate files differ, since the estimand is defined on one frozen set.
    """
    val = np.load(validation_npz, allow_pickle=False)
    lock = np.load(locked_npz, allow_pickle=False)
    if sorted(val["candidate_sha256"].tolist()) != sorted(lock["candidate_sha256"].tolist()):
        raise ValueError("validation and locked results come from different candidate files")
    names = [key[len("pred_"):] for key in val.files if key.startswith("pred_") and key != "pred_baseline"]
    label = f"labels_{threshold_kt}kt"

    def part(data, name, mask):
        return {"selected": data[f"pred_{name}"][mask], "baseline": data["pred_baseline"][mask],
                "y": data[label][mask], "clusters": data["clusters"][mask]}

    out = {}
    for name in names:
        out[name] = {"pooled": analysis.difference_in_differences(
            part(val, name, slice(None)), part(lock, name, slice(None)), n_resamples=n_resamples)}
        for basin in sorted(set(val["basins"].tolist()) & set(lock["basins"].tolist())):
            out[name][basin] = analysis.difference_in_differences(
                part(val, name, val["basins"] == basin), part(lock, name, lock["basins"] == basin),
                n_resamples=n_resamples)
    return {"threshold_kt": threshold_kt, "estimand": out}
