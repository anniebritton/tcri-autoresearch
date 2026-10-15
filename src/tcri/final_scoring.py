"""Final scoring of frozen candidates, and the primary estimand.

The study's results come from here: each selected candidate and the frozen baseline,
fitted on the fitting partition and scored case by case on one requested partition.
Validation scoring produces the first half of the primary estimand; locked-test
scoring produces the second, once.

Rules that make the locked result auditable:

* A locked partition needs the evaluator's existing unlock (an `Evaluator` built with
  `allow_locked=True`, which requires the unlock environment variable and appends to
  the unlock audit). Nothing here adds a second way in.
* Each candidate is scored on a locked partition at most once. The ledger sits beside
  the unlock audit, outside the repository, and its key is a hash of the candidate's
  parsed syntax tree (so whitespace and comment edits do not make a "new" candidate),
  the partition, the fit variant, and the label set. The entry is written, under a
  file lock, before any prediction is made, so a session that crashes mid-scoring
  still consumes its one scoring; recovering from that is an investigator decision,
  recorded by hand, not a retry.
* A missing ledger is refused when the unlock audit shows an earlier unlock: the
  record of past scorings cannot be reset by deleting a file.
* The frozen baseline is scored once per partition, fit variant, and label set. Its
  predictions are stored beside the ledger and reused by later invocations (the
  scripted arm, the null finals), so a second arm is not refused for sharing it.
* Locked outputs are never overwritten and never written inside the repository, and
  locked candidates run in the runner container unless the caller says otherwise.
* The 25 and 35 kt sensitivity labels are always scored in the same pass as the 30 kt
  primary labels. The modern-era refit (fit seasons from `MODERN_ERA_START`) is a
  different fitted model and carries its own ledger key.

The fitting-period base-rate reference is the frozen 1982-2015 per-basin event
frequency for both fit variants: the reference is protocol, not part of the model.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tcri import analysis, config
from tcri.evaluator import Evaluator, LockedPartitionError

THRESHOLDS_KT = (config.RI_THRESHOLD_KT, *config.SENSITIVITY_THRESHOLDS_KT)
FIT_VARIANTS = ("full", "modern")


class AlreadyScoredError(RuntimeError):
    """Raised when a candidate has already been scored on a locked partition."""


class LedgerError(RuntimeError):
    """Raised when the ledger cannot vouch for the locked partition's scoring history."""


def ledger_path() -> Path:
    return config.UNLOCK_AUDIT_PATH.parent / "final-scoring-ledger.jsonl"


def default_out_dir() -> Path:
    return config.UNLOCK_AUDIT_PATH.parent / "final-scoring"


def code_hash(path: Path) -> str:
    """SHA-256 of the parsed syntax tree: blind to whitespace and comments."""
    return hashlib.sha256(ast.dump(ast.parse(Path(path).read_text())).encode()).hexdigest()


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _baseline_store(sha: str, partition: str, fit_variant: str, label_set: str) -> Path:
    return default_out_dir() / f"baseline-{sha[:16]}-{partition}-{fit_variant}-{label_set}.npz"


@contextmanager
def _ledger_lock():
    lock = ledger_path().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def check_locked(
    candidates: dict[str, Path],
    partition: str,
    fit_variant: str,
    label_set: str,
    out_dir: Path,
    unlocks_this_session: int = 0,
) -> dict[str, str]:
    """Refuse a locked scoring the ledger forbids; otherwise return `score` or `reuse` per candidate.

    Run once before the evaluator is unlocked, so a refused repeat leaves no unlock
    record, and again under the ledger lock, counting that session's own unlock.
    """
    repo = config.REPO_ROOT.resolve()
    if Path(out_dir).resolve().is_relative_to(repo):
        raise LockedPartitionError(f"locked outputs may not be written inside the repository ({repo})")
    unlocks = [r for r in _read_jsonl(config.UNLOCK_AUDIT_PATH) if r.get("event") == "locked_partition_unlock"]
    if not ledger_path().exists() and len(unlocks) > unlocks_this_session:
        raise LedgerError(
            f"the unlock audit records {len(unlocks)} unlock(s) but the final-scoring ledger "
            f"{ledger_path()} is missing; reconcile the record before scoring"
        )
    started = {
        (r["code_hash"], r["partition"], r["fit_variant"], r["label_set"])
        for r in _read_jsonl(ledger_path()) if r.get("event") == "final_scoring_started"
    }
    plan, repeats = {}, []
    for name, path in candidates.items():
        key = (code_hash(path), partition, fit_variant, label_set)
        if key not in started:
            plan[name] = "score"
        elif name == "baseline":
            plan[name] = "reuse"
        else:
            repeats.append(name)
    if repeats:
        raise AlreadyScoredError(
            f"already scored on {partition} ({fit_variant} fit, {label_set} labels): "
            f"{', '.join(sorted(repeats))}; a locked partition is scored once per candidate"
        )
    return plan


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
    label_set: str = "real",
    isolation: str | None = None,
    out_dir: Path | None = None,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
) -> dict:
    """Score frozen candidates on one partition; write `<stem>.json` and `<stem>.npz`.

    `candidates` maps a name to a file and must contain `baseline`. Every candidate is
    compared with the frozen base-rate reference, and every other candidate with the
    baseline, on identical cases. The returned record's `output` names the files.
    """
    if "baseline" not in candidates:
        raise ValueError("final scoring needs the frozen baseline under the name 'baseline'")
    if fit_variant not in FIT_VARIANTS:
        raise ValueError(f"fit_variant must be one of {FIT_VARIANTS}")
    if partition not in config.PARTITIONS and partition not in config.REALTIME_PARTITIONS:
        raise ValueError(f"unknown partition {partition!r}")
    if label_set != "real":
        # The key reserves room for null-label replicates; their label source is not wired in.
        raise ValueError("only the real labels can be scored here")
    locked = partition in config.LOCKED_PARTITIONS
    isolation = isolation or ("docker" if locked else "process")
    out_dir = Path(out_dir or default_out_dir())
    stamp = _stamp()
    stem = out_dir / f"{partition}-{fit_variant}-{label_set}-{stamp}"
    hashes = {name: code_hash(path) for name, path in candidates.items()}
    plan = {name: "score" for name in candidates}

    if locked:
        if not (evaluator.allow_locked and os.environ.get(config.UNLOCK_ENV_VAR)):
            raise LockedPartitionError(
                f"partition {partition!r} is locked; final scoring needs the evaluator's recorded unlock"
            )
        with _ledger_lock():
            plan = check_locked(candidates, partition, fit_variant, label_set, out_dir, unlocks_this_session=1)
            if stem.with_suffix(".json").exists() or stem.with_suffix(".npz").exists():
                raise FileExistsError(f"refusing to overwrite locked output {stem}")
            ledger_path().parent.mkdir(parents=True, exist_ok=True)
            with ledger_path().open("a") as handle:
                for name, action in plan.items():
                    if action == "score":
                        handle.write(json.dumps({
                            "event": "final_scoring_started", "candidate": name,
                            "candidate_path": str(candidates[name]), "code_hash": hashes[name],
                            "partition": partition, "fit_variant": fit_variant, "label_set": label_set,
                            "output": str(stem), "utc": _utc(),
                        }, sort_keys=True) + "\n")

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
        if plan[name] == "reuse":
            store = _baseline_store(hashes[name], partition, fit_variant, label_set)
            if not store.exists():
                raise LedgerError(f"the ledger records a baseline scoring but {store} is missing")
            stored = np.load(store)
            if not np.array_equal(stored["clusters"], clusters):
                raise LedgerError("stored baseline predictions do not align with this partition's cases")
            predictions[name] = stored["predictions"]
            continue
        p, failure = evaluator.predict(Path(path), fit_x, fit_y, target_x, isolation=isolation)
        if failure is not None:
            failures[name] = {"status": failure.status, "detail": failure.detail, "stderr_tail": failure.stderr_tail}
            continue
        predictions[name] = p
        if locked and name == "baseline":
            store = _baseline_store(hashes[name], partition, fit_variant, label_set)
            store.parent.mkdir(parents=True, exist_ok=True)
            with store.open("xb") as handle:
                np.savez(handle, predictions=p, clusters=clusters)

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

    scored_utc = _utc()
    record = {
        "partition": partition,
        "fit_variant": fit_variant,
        "label_set": label_set,
        "scored_utc": scored_utc,
        "output": str(stem),
        "fit_rows": int(len(fit_y)),
        "isolation": isolation,
        "candidates": {
            name: {"path": str(path), "code_hash": hashes[name], "baseline_reused": plan[name] == "reuse"}
            for name, path in candidates.items()
        },
        "failures": failures,
        "reference": rates,
        "bootstrap": {"resamples": n_resamples, "seed": config.BOOTSTRAP_SEED, "level": config.INTERVAL_LEVEL},
        "reliability_bin_edges": list(config.RELIABILITY_BIN_EDGES),
        "results": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = "x" if locked else "w"
    with stem.with_suffix(".json").open(mode) as handle:
        handle.write(json.dumps(record, indent=2, default=float) + "\n")
    with stem.with_suffix(".npz").open(mode + "b") as handle:
        np.savez(
            handle,
            partition=np.array(partition), fit_variant=np.array(fit_variant),
            label_set=np.array(label_set), scored_utc=np.array(scored_utc),
            failed=np.array(sorted(failures), dtype=str),
            clusters=clusters, basins=basins, seasons=seasons, reference=reference,
            candidate_hashes=np.array([f"{name}={sha}" for name, sha in sorted(hashes.items())]),
            **{f"labels_{t}kt": y for t, y in labels.items()},
            **{f"pred_{name}": p for name, p in predictions.items()},
        )
    if locked:
        with _ledger_lock(), ledger_path().open("a") as handle:
            handle.write(json.dumps({
                "event": "final_scoring_completed", "partition": partition, "fit_variant": fit_variant,
                "label_set": label_set, "output": str(stem), "failures": sorted(failures), "utc": _utc(),
            }, sort_keys=True) + "\n")
    return record


def primary_estimand(
    validation_npz: Path,
    locked_npz: Path,
    threshold_kt: int = config.RI_THRESHOLD_KT,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
) -> dict:
    """Difference of differences for every selected candidate, pooled and by basin.

    Reads two `score_final` outputs and refuses any pair that does not define the
    estimand: the first must be validation and the second the locked test, from two
    different files, with the same fit variant, label set, and candidate code.
    """
    if Path(validation_npz).resolve() == Path(locked_npz).resolve():
        raise ValueError("validation and locked inputs are the same file")
    val = np.load(validation_npz, allow_pickle=False)
    lock = np.load(locked_npz, allow_pickle=False)
    if str(val["partition"]) != "validation" or str(lock["partition"]) != "locked_test":
        raise ValueError(
            f"expected validation then locked_test, got {val['partition']} then {lock['partition']}"
        )
    for field in ("fit_variant", "label_set"):
        if str(val[field]) != str(lock[field]):
            raise ValueError(f"{field} differs: {val[field]} versus {lock[field]}")
    if sorted(val["candidate_hashes"].tolist()) != sorted(lock["candidate_hashes"].tolist()):
        raise ValueError("validation and locked results come from different candidate files")
    for data, label in ((val, "validation"), (lock, "locked")):
        if "pred_baseline" not in data.files:
            raise ValueError(f"the baseline failed on {label}; the estimand is undefined")

    label = f"labels_{threshold_kt}kt"
    names = sorted({h.split("=", 1)[0] for h in val["candidate_hashes"].tolist()} - {"baseline"})

    def part(data, name, mask):
        return {"selected": data[f"pred_{name}"][mask], "baseline": data["pred_baseline"][mask],
                "y": data[label][mask], "clusters": data["clusters"][mask]}

    out = {}
    for name in names:
        failed_in = [tag for data, tag in ((val, "validation"), (lock, "locked_test"))
                     if f"pred_{name}" not in data.files]
        if failed_in:
            out[name] = {"status": "failed", "failed_in": failed_in}
            continue
        out[name] = {"pooled": analysis.difference_in_differences(
            part(val, name, slice(None)), part(lock, name, slice(None)), n_resamples=n_resamples)}
        for basin in sorted(set(val["basins"].tolist()) & set(lock["basins"].tolist())):
            out[name][basin] = analysis.difference_in_differences(
                part(val, name, val["basins"] == basin), part(lock, name, lock["basins"] == basin),
                n_resamples=n_resamples)
    return {"threshold_kt": threshold_kt, "fit_variant": str(val["fit_variant"]),
            "label_set": str(val["label_set"]), "estimand": out}
