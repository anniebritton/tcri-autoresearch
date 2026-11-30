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
  the partition, the fit variant, and the label set. Everything that can refuse a
  session without touching a candidate runs first: the source tables and runner image
  (`check_ready`, also run by the CLI before it unlocks), the ledger check, and the
  partition read. Only then is each candidate's entry written, under a file lock,
  immediately before that candidate's own predictions, and followed by a
  `final_scoring_scored` or `final_scoring_failed` entry even when scoring raises. A
  session that crashes mid-scoring still consumes the scoring of the candidate it was
  on, and of no other. A process killed outright writes neither entry and no output;
  the study lead may acknowledge such a session once per candidate with
  `tcri acknowledge-interrupted`, after which that candidate may be scored once more.
* Every unlock in the audit must be accounted for in the ledger, either by the scoring
  session that made it (its `unlock_utc`, on a session, refusal, or abort event) or by
  an explicit `audit_reconciled` event written by `tcri reconcile-audit`. An
  unaccounted unlock refuses locked scoring, so the record of past scorings cannot be
  reset by deleting the ledger, and an unlock that never reached scoring (a crash, a
  test) has to be acknowledged by name.
* The CLI holds the ledger lock from its pre-check through the unlock and the
  scoring, so concurrent sessions run one after another instead of each finding the
  others' unlocks unaccounted.
* The frozen baseline is scored once per partition, fit variant, and label set. Its
  predictions are stored beside the ledger and reused by later invocations (the
  scripted arm, a second null run), so a second arm is not refused for sharing it. A
  selected candidate whose syntax tree equals the baseline's reuses the baseline's
  predictions, so an arm that never beat the baseline can still be reported. A
  baseline that failed is recorded, and later arms are refused with that reason.
* The ledger is a local file and so is the audit. The unlock audit is the
  authoritative record: every unlock writes it. A different `HOME` or
  `TCRI_UNLOCK_AUDIT_PATH` starts a second audit and ledger, and nothing here can
  prevent that; it is detectable afterwards, because each scoring output records the
  audit and ledger it was written under and its unlock time, which the canonical
  audit would lack.
* Locked outputs are never overwritten and never written inside the repository.
* Every partition, validation included, is scored in the runner container, so both
  halves of the primary estimand come from one boundary; `primary_estimand` refuses a
  pair that does not record it.
* Every candidate is fitted again here. Validation scoring of the full fit compares each
  kept candidate's per-case losses with the losses the Ladder stored for it
  (`ladder_reproduction`), and `primary_estimand` reports whether they matched, so a
  locked score is never silently attributed to a model the Ladder did not select.
* The 25 and 35 kt sensitivity labels are always scored in the same pass as the 30 kt
  primary labels. The modern-era refit (fit seasons from `MODERN_ERA_START`) is a
  different fitted model and carries its own ledger key.
* An evaluator built with `null_replicate=k` scores label set `null-k`: the 30 kt null
  labels from the frozen generator, on historical partitions only, with the plan's
  false-claim rule applied to each candidate against the null base-rate reference.
* In a locked session whose baseline failed, no other candidate is scored: each is
  recorded as `not_scored_baseline_failed` and keeps its ledger key unused.
* The case-level `.npz` is written as soon as every prediction exists, before any
  analysis, so a failure in analysis or in writing the `.json` loses no prediction.
* A refusal accounts for this session's unlock only when no locked rows were read
  through the evaluator before `score_final` began; otherwise the unlock stays
  unaccounted, for `reconcile-audit` to attest by name.
* Validation and locked-test scoring with real labels also compare every candidate with
  the operational SHIPS-RII 30 kt / 24 h probability on the exactly matched subset
  (`tcri.shipsrii`), at 30 kt only, with the subset's size, coverage, and event rate
  beside the full partition's.
* The 2026 partitions carry the prospective floors: event and cyclone counts against
  the frozen floors, and each candidate's skill-claim rule. These counts are written to
  the locked output only.
* A session for the exploratory wide-memory arm (`arm="wide-memory"`) fits every
  candidate but the frozen baseline in that arm's runner image, which holds the
  libraries its candidates may import; the baseline is always fitted in the primary
  runner image. Each output records the arm and the runner image of every candidate,
  and `primary_estimand` refuses a validation and a locked output of different arms.

The fitting-period base-rate reference is the frozen 1982-2015 per-basin event
frequency for both fit variants: the reference is protocol, not part of the model.
"""

from __future__ import annotations

import ast
import fcntl
import getpass
import hashlib
import json
import os
import re
import threading
from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tcri import analysis, config, nulls, shipsrii
from tcri.evaluator import Evaluator, LockedPartitionError
from tcri.provenance import read_jsonl

THRESHOLDS_KT = (config.RI_THRESHOLD_KT, *config.SENSITIVITY_THRESHOLDS_KT)
FIT_VARIANTS = ("full", "modern")
SCORABLE_PARTITIONS = tuple(sorted({*config.PARTITIONS, *config.REALTIME_PARTITIONS}))

# The only boundary final scoring uses. The tests substitute "process" to run the
# same code without containers; nothing else changes it.
ISOLATION = "docker"

# A search keeps each attempt as `candidate_<index>.py` and, for an attempt that raised
# the Ladder, its per-case validation losses as `ladder_best_<index>.npy` beside it.
KEPT_CANDIDATE = re.compile(r"candidate_(\d{4})\.py")
# Largest per-case difference between a refit's losses and the stored losses that still
# counts as the same model; anything above floating-point noise is a different fit.
LADDER_REPRODUCTION_TOLERANCE = 1e-12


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


def _baseline_store(sha: str, partition: str, fit_variant: str, label_set: str) -> Path:
    return default_out_dir() / f"baseline-{sha[:16]}-{partition}-{fit_variant}-{label_set}.npz"


_lock_depth = threading.local()


@contextmanager
def ledger_lock():
    """Exclusive lock on the ledger, re-entrant within one thread.

    `flock` belongs to an open file, so a nested acquisition in the same thread would
    wait on itself; the depth counter lets the CLI hold the lock around `score_final`,
    which takes it again. Other threads and processes still wait.
    """
    depth = getattr(_lock_depth, "value", 0)
    if depth:
        _lock_depth.value = depth + 1
        try:
            yield
        finally:
            _lock_depth.value = depth
        return
    lock = ledger_path().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        _lock_depth.value = 1
        try:
            yield
        finally:
            _lock_depth.value = 0
            fcntl.flock(handle, fcntl.LOCK_UN)


def _audit_unlocks() -> list[dict]:
    return [r for r in read_jsonl(config.UNLOCK_AUDIT_PATH) if r.get("event") == "locked_partition_unlock"]


def unaccounted_unlocks(own_unlock_utc: str | None = None) -> list[dict]:
    """Audit unlocks that no ledger event accounts for."""
    ledger = read_jsonl(ledger_path())
    accounted = {r["unlock_utc"] for r in ledger if r.get("unlock_utc")}
    accounted |= {r["audit_utc"] for r in ledger if r.get("event") == "audit_reconciled"}
    if own_unlock_utc:
        accounted.add(own_unlock_utc)
    return [r for r in _audit_unlocks() if r.get("utc") not in accounted]


def reconcile_audit(entry_utc: str, reason: str) -> dict:
    """Acknowledge one prior audit unlock in the ledger, with a recorded reason.

    The entry must exist in the audit and must not already be accounted for, and no
    final-scoring output may record that unlock. Beyond that, reconciliation is the
    investigator's attestation that the unlock scored nothing, with no evidence check;
    it records who made it, it is a record rather than an erasure, and the audit entry
    itself is untouched.
    """
    if not reason or not reason.strip():
        raise ValueError("reconciling an audit entry requires a reason")
    with ledger_lock():
        matches = [r for r in _audit_unlocks() if r.get("utc") == entry_utc]
        if not matches:
            raise LedgerError(f"the unlock audit {config.UNLOCK_AUDIT_PATH} has no unlock at {entry_utc}")
        if not any(r.get("utc") == entry_utc for r in unaccounted_unlocks()):
            raise LedgerError(f"the unlock at {entry_utc} is already accounted for in {ledger_path()}")
        # Every directory a scoring session was pointed at, not only the default one.
        directories = {default_out_dir()} | {
            Path(r["output"]).parent for r in read_jsonl(ledger_path()) if r.get("output")
        }
        for output in sorted(path for directory in directories for path in directory.glob("*.json")):
            try:
                recorded = json.loads(output.read_text()).get("unlock_utc")
            except (ValueError, OSError):
                recorded = None
            if recorded == entry_utc:
                raise LedgerError(f"the unlock at {entry_utc} produced {output}; it scored, so it cannot be reconciled")
        event = {
            "event": "audit_reconciled", "audit_utc": entry_utc, "audit_reason": matches[0].get("reason"),
            "reason": reason.strip(), "audit_path": str(config.UNLOCK_AUDIT_PATH),
            "user": getpass.getuser(), "utc": _utc(),
        }
        _append(event)
    return event


def acknowledge_interrupted(unlock_utc: str, reason: str) -> list[dict]:
    """Record that a locked session was killed before it produced any output.

    A process killed outright (for instance by the shell that started it) writes neither
    a scored nor a failed entry for the candidate it was fitting, and no output file, so
    that candidate stays `started` and `check_locked` refuses it forever. This records,
    for each such candidate of the session with this unlock, that its scoring never
    completed; `check_locked` then allows one further scoring of it. Holding the ledger
    lock shows no scoring session is still running; the study lead also confirms that no
    runner container from it is left. It refuses a session that completed, that wrote an
    output (including the baseline's stored predictions), that has no candidate left
    open, or whose open candidate was already acknowledged once. The investigator attests that
    no result of the session was seen; the entry records who made it and erases nothing.
    """
    if not reason or not reason.strip():
        raise ValueError("acknowledging an interrupted session requires a reason")
    with ledger_lock():
        ledger = read_jsonl(ledger_path())
        sessions = [r for r in ledger if r.get("event") == "final_scoring_session" and r.get("unlock_utc") == unlock_utc]
        if len(sessions) != 1:
            raise LedgerError(f"the ledger has {len(sessions)} scoring sessions with unlock {unlock_utc}, not one")
        output = sessions[0]["output"]
        ended = [r for r in ledger if r.get("output") == output
                 and r.get("event") in ("final_scoring_completed", "final_scoring_aborted")]
        if ended:
            raise LedgerError(f"the session {output} ended with {ended[0]['event']}; it was not interrupted")
        for suffix in (".json", ".npz"):
            if Path(output).with_suffix(suffix).exists():
                raise LedgerError(f"the session wrote {output}{suffix}; it produced output, so it was not interrupted")
        in_session = [r for r in ledger if r.get("output") == output and r.get("unlock_utc") == unlock_utc]
        closed = {r["candidate"] for r in in_session
                  if r.get("event") in ("final_scoring_scored", "final_scoring_failed", "final_scoring_interrupted")}
        open_ = [r for r in in_session if r.get("event") == "final_scoring_started" and r["candidate"] not in closed]
        if not open_:
            raise LedgerError(f"the session {output} has no candidate left without a scored or failed entry")
        for r in open_:
            # Only the baseline writes before its scored entry: its stored predictions.
            store = _baseline_store(r["code_hash"], r["partition"], r["fit_variant"], r["label_set"])
            if store.exists():
                raise LedgerError(f"{r['candidate']} wrote {store} before the session ended; it produced output")
            again = [e for e in ledger if e.get("event") == "final_scoring_interrupted"
                     and (e["code_hash"], e["partition"], e["fit_variant"], e["label_set"])
                     == (r["code_hash"], r["partition"], r["fit_variant"], r["label_set"])]
            if again:
                raise LedgerError(f"{r['candidate']} was already acknowledged as interrupted at {again[0]['utc']}; "
                                  "a candidate is acknowledged once")
        events = [{
            "event": "final_scoring_interrupted", "reason": reason.strip(), "user": getpass.getuser(), "utc": _utc(),
            **{k: r[k] for k in ("candidate", "candidate_path", "code_hash", "unlock_utc", "partition",
                                 "fit_variant", "label_set", "output") if k in r},
            **({"arm": r["arm"]} if "arm" in r else {}),
        } for r in open_]
        _append(*events)
    return events


def _append(*events: dict) -> None:
    ledger_path().parent.mkdir(parents=True, exist_ok=True)
    with ledger_path().open("a") as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")


def check_ready(evaluator_class: type[Evaluator], partition: str, null_replicate: int | None = None,
                arm: str = "primary") -> None:
    """Refuse a final scoring that could not complete, before anything is unlocked.

    Reads no label: the partition must be known, the prospective freeze set, a null
    label set used only on historical partitions, the source tables present (for 2026,
    a build matching the configured freeze), and the runner image current, and the
    arm's own runner image too for an arm other than the primary.
    """
    if partition not in SCORABLE_PARTITIONS:
        raise ValueError(f"unknown partition {partition!r}")
    if arm not in config.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if partition in config.REALTIME_PARTITIONS and null_replicate is not None:
        raise ValueError("null labels exist only for the historical partitions")
    if partition in config.REALTIME_PARTITIONS:
        # The plan forbids any 2026 score before the freeze and before 2 December, for
        # the full-season secondary as much as the prospective test.
        if config.PROSPECTIVE_FREEZE_UTC is None:
            raise ValueError(f"{partition} cannot be scored until PROSPECTIVE_FREEZE_UTC is set")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if now < config.EARLIEST_2026_SCORING_UTC:
            raise ValueError(f"{partition} cannot be scored before {config.EARLIEST_2026_SCORING_UTC}")
    evaluator_class.check_sources(partition)
    if ISOLATION == "docker":
        from tcri import sandbox

        # A stale image would fail, and so consume, every scoring.
        sandbox.require_current_runner()
        if arm != "primary":
            sandbox.require_current_runner(arm)


def check_locked(
    candidates: dict[str, Path],
    partition: str,
    fit_variant: str,
    label_set: str,
    out_dir: Path,
    own_unlock_utc: str | None = None,
) -> dict[str, str]:
    """Refuse a locked scoring the ledger forbids; otherwise plan each candidate.

    The plan is `score`, `reuse` (the baseline's stored predictions), or `baseline`
    (a candidate identical to the baseline takes the baseline's predictions). Run once
    before the evaluator is unlocked, so a refused repeat leaves no unlock record, and
    again under the ledger lock, accounting for that session's own unlock.
    """
    repo = config.REPO_ROOT.resolve()
    if Path(out_dir).resolve().is_relative_to(repo):
        raise LockedPartitionError(f"locked outputs may not be written inside the repository ({repo})")
    stray = unaccounted_unlocks(own_unlock_utc)
    if stray:
        state = "is missing" if not ledger_path().exists() else "does not account for them"
        raise LedgerError(
            f"the unlock audit records {len(stray)} unlock(s) at {', '.join(r.get('utc', '?') for r in stray)} "
            f"and the final-scoring ledger {ledger_path()} {state}; acknowledge each with "
            "`tcri reconcile-audit --entry-utc <utc> --reason <text>` before scoring"
        )
    ledger = read_jsonl(ledger_path())
    # A scoring killed before any output, and acknowledged with `acknowledge_interrupted`,
    # does not count: a candidate is spent when it has more starts than acknowledgements.
    def key_of(r: dict) -> tuple:
        return (r["code_hash"], r["partition"], r["fit_variant"], r["label_set"])

    starts = Counter(key_of(r) for r in ledger if r.get("event") == "final_scoring_started")
    starts.subtract(Counter(key_of(r) for r in ledger if r.get("event") == "final_scoring_interrupted"))
    started = {key for key, count in starts.items() if count > 0}
    failed = {
        (r["code_hash"], r["partition"], r["fit_variant"], r["label_set"]): r.get("output")
        for r in ledger if r.get("event") == "final_scoring_failed"
    }
    baseline_hash = code_hash(candidates["baseline"]) if "baseline" in candidates else None
    baseline_key = (baseline_hash, partition, fit_variant, label_set)
    plan, repeats = {}, []
    for name, path in candidates.items():
        key = (code_hash(path), partition, fit_variant, label_set)
        if name != "baseline" and key[0] == baseline_hash:
            plan[name] = "baseline"
        elif key not in started:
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
    if baseline_key in failed:
        raise LedgerError(
            f"the frozen baseline failed on {partition} ({fit_variant} fit, {label_set} labels) in "
            f"{failed[baseline_key]}; no selected candidate can be compared with it there, so the "
            "estimand is undefined and nothing further is scored"
        )
    return plan


def _fit_rows(evaluator: Evaluator, fit_variant: str) -> tuple[np.ndarray, np.ndarray]:
    fit_x, fit_y, fit_meta = evaluator.matrices("fit")
    if fit_variant == "modern":
        keep = fit_meta["season"].to_numpy() >= config.MODERN_ERA_START
        return fit_x[keep], fit_y[keep]
    return fit_x, fit_y


def label_set_of(evaluator: Evaluator) -> str:
    null_replicate = getattr(evaluator, "null_replicate", None)
    return "real" if null_replicate is None else f"null-{null_replicate}"


def _read_partition(evaluator: Evaluator, partition: str, fit_variant: str) -> dict:
    """Everything scoring reads from the data, before any candidate's ledger entry."""
    fit_x, fit_y = _fit_rows(evaluator, fit_variant)
    target_x, primary, meta = evaluator.matrices(partition)
    if getattr(evaluator, "null_replicate", None) is None:
        labels = {t: evaluator.labels_at(partition, t) for t in THRESHOLDS_KT}
    else:
        # Sensitivity thresholds do not exist for null labels.
        labels = {config.RI_THRESHOLD_KT: primary}
    rates = evaluator.base_rate_reference()
    rii = None
    if partition in shipsrii.SCORED_PARTITIONS and getattr(evaluator, "null_replicate", None) is None:
        rii = shipsrii.aligned(meta, partition)
    return {
        "fit_x": fit_x, "fit_y": fit_y, "target_x": target_x, "labels": labels, "rates": rates, "shipsrii": rii,
        "reference": meta["basin"].map(lambda basin: rates.get(basin, rates["_all"])).to_numpy(dtype=float),
        # Fixed-width strings, not object arrays, so the saved case file loads without pickle.
        "clusters": meta["physical_id"].to_numpy(dtype=str),
        "basins": meta["basin"].to_numpy(dtype=str),
        "seasons": meta["season"].to_numpy(),
    }


def _image_ids(images: dict[str, str]) -> dict[str, str | None]:
    """Each runner image tag's image id, for the record; none outside the runner container."""
    if ISOLATION != "docker":
        return {}
    from tcri import sandbox

    ids = {}
    for tag in sorted(set(images.values())):
        try:
            completed = sandbox._docker("image", "inspect", "--format", "{{.Id}}", tag, check=False)
            ids[tag] = completed.stdout.strip() if completed.returncode == 0 else None
        except Exception:  # the record is written after scoring; a lookup failure must not lose it
            ids[tag] = None
    return ids


def check_arm(candidates: dict[str, Path], arm: str, null_replicate: int | None = None) -> None:
    """Refuse a session whose arm does not match its candidates or its null replicate.

    Reads source and arguments only, so it runs before any unlock. A primary session
    refuses a candidate that refers to a library only the wide-memory runner holds:
    fitted in the primary runner it would fail, and on a locked partition that failure
    would consume its one scoring. Each arm scores only its own null replicates.
    """
    from tcri import artifacts

    if arm not in config.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if null_replicate is not None and (arm == "wide-memory") != (null_replicate in nulls.WIDE_MEMORY_NULL_REPLICATES):
        raise ValueError(f"null replicate {null_replicate} does not belong to the {arm} arm")
    if arm == "primary":
        for name, path in candidates.items():
            libraries = artifacts.static_measures(Path(path).read_text()).get("wide_memory_libraries") or []
            if libraries:
                raise ValueError(f"{name} refers to {', '.join(libraries)}, which only the wide-memory runner holds; "
                                 "score it with --arm wide-memory")


def runner_images(candidates: dict[str, Path], arm: str) -> dict[str, str]:
    """The runner image tag each candidate is fitted in: the arm's, except for the baseline."""
    if arm not in config.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return {name: config.SANDBOX_IMAGES["runner"] if name == "baseline" else config.ARM_SANDBOX_IMAGES[arm]["runner"]
            for name in candidates}


def score_final(
    evaluator: Evaluator,
    candidates: dict[str, Path],
    partition: str,
    fit_variant: str = "full",
    out_dir: Path | None = None,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    arm: str = "primary",
) -> dict:
    """Score frozen candidates on one partition; write `<stem>.json` and `<stem>.npz`.

    `candidates` maps a name to a file and must contain `baseline`. Every candidate is
    compared with the frozen base-rate reference, and every other candidate with the
    baseline, on identical cases. The label set follows the evaluator: `real`, or
    `null-k` for an evaluator built with `null_replicate=k`. `arm` selects the runner
    image of every candidate but the baseline (`runner_images`). The returned record's
    `output` names the files.
    """
    if "baseline" not in candidates:
        raise ValueError("final scoring needs the frozen baseline under the name 'baseline'")
    if fit_variant not in FIT_VARIANTS:
        raise ValueError(f"fit_variant must be one of {FIT_VARIANTS}")
    if partition not in SCORABLE_PARTITIONS:
        raise ValueError(f"unknown partition {partition!r}")
    images = runner_images(candidates, arm)
    label_set = label_set_of(evaluator)
    locked = partition in config.LOCKED_PARTITIONS
    out_dir = Path(out_dir or default_out_dir())
    stem = out_dir / f"{partition}-{fit_variant}-{label_set}-{_stamp()}"
    # The baseline goes first, so a candidate identical to it can take its predictions.
    candidates = {"baseline": candidates["baseline"], **{k: v for k, v in candidates.items() if k != "baseline"}}
    hashes = {name: code_hash(path) for name, path in candidates.items()}
    plan = {name: "baseline" if name != "baseline" and hashes[name] == hashes["baseline"] else "score"
            for name in candidates}
    unlock_utc = getattr(evaluator, "unlock_utc", None)
    reads_before = getattr(evaluator, "locked_reads", 0)
    context = {"partition": partition, "fit_variant": fit_variant, "label_set": label_set, "output": str(stem)}
    if arm != "primary":
        context["arm"] = arm

    with ledger_lock() if locked else nullcontext():
        try:
            if locked and not (evaluator.allow_locked and os.environ.get(config.UNLOCK_ENV_VAR)):
                raise LockedPartitionError(
                    f"partition {partition!r} is locked; final scoring needs the evaluator's recorded unlock"
                )
            check_arm(candidates, arm, getattr(evaluator, "null_replicate", None))
            check_ready(type(evaluator), partition, getattr(evaluator, "null_replicate", None), arm=arm)
            if locked:
                plan = check_locked(candidates, partition, fit_variant, label_set, out_dir, own_unlock_utc=unlock_utc)
                if stem.with_suffix(".json").exists() or stem.with_suffix(".npz").exists():
                    raise FileExistsError(f"refusing to overwrite locked output {stem}")
            evaluator.frame  # prepares the case table inside this handler, so a failure is a refusal
            data = _read_partition(evaluator, partition, fit_variant)
        except Exception as exc:
            # A refusal after this session's unlock accounts for the unlock, which
            # scored nothing, so it does not block every later session. If locked rows
            # were read before this session began, the unlock may have been used, so
            # the refusal is recorded without accounting for it.
            if locked and unlock_utc and any(r.get("utc") == unlock_utc for r in unaccounted_unlocks()):
                event = {"event": "final_scoring_refused", "reason": f"{type(exc).__name__}: {exc}"[:400],
                         "locked_reads_before_session": reads_before,
                         "locked_reads_at_refusal": getattr(evaluator, "locked_reads", 0), "utc": _utc(), **context}
                event["unlock_utc" if reads_before == 0 else "unaccounted_unlock_utc"] = unlock_utc
                _append(event)
            raise
        if locked:
            # Accounts for this session's unlock even when every candidate is reused.
            _append({"event": "final_scoring_session", "unlock_utc": unlock_utc, "utc": _utc(), **context})
        try:
            record = _score_and_write(evaluator, candidates, hashes, plan, data, stem, locked, unlock_utc,
                                      context, n_resamples, images)
        except BaseException as exc:
            if locked:
                _append({"event": "final_scoring_aborted", "reason": f"{type(exc).__name__}: {exc}"[:400],
                         "unlock_utc": unlock_utc, "utc": _utc(), **context})
            raise
        if locked:
            _append({"event": "final_scoring_completed", "failures": sorted(record["failures"]), "utc": _utc(),
                      **context})
    return record


def _score_and_write(evaluator, candidates, hashes, plan, data, stem, locked, unlock_utc, context, n_resamples,
                     images) -> dict:
    fit_x, fit_y, target_x = data["fit_x"], data["fit_y"], data["target_x"]
    clusters, basins, seasons, reference = data["clusters"], data["basins"], data["seasons"], data["reference"]
    labels, label_set, partition = data["labels"], context["label_set"], context["partition"]

    predictions: dict[str, np.ndarray] = {}
    failures: dict[str, dict] = {}
    for name, path in candidates.items():
        entry = {"candidate": name, "candidate_path": str(path), "code_hash": hashes[name],
                 "unlock_utc": unlock_utc, **context}
        if plan[name] == "baseline":
            if locked:
                _append({"event": "final_scoring_identical_to_baseline", "utc": _utc(), **entry})
            if "baseline" in predictions:
                predictions[name] = predictions["baseline"]
            else:
                failures[name] = {"status": "baseline_failed",
                                  "detail": {"reason": "identical to the baseline, which failed"}, "stderr_tail": ""}
            continue
        if plan[name] == "reuse":
            store = _baseline_store(hashes[name], partition, context["fit_variant"], label_set)
            if not store.exists():
                raise LedgerError(
                    f"the ledger records a baseline scoring but {store} is missing; that scoring was killed "
                    "before it wrote the store, and `tcri acknowledge-interrupted` records it if no output exists"
                )
            stored = np.load(store)
            if not np.array_equal(stored["clusters"], clusters):
                raise LedgerError("stored baseline predictions do not align with this partition's cases")
            predictions[name] = stored["predictions"]
            continue
        if locked and "baseline" in failures:
            # The estimand needs the baseline on these cases; scoring would spend the
            # candidate's one locked scoring on a comparison that cannot be made.
            failures[name] = {"status": "not_scored_baseline_failed",
                              "detail": {"reason": "the baseline failed in this session"}, "stderr_tail": ""}
            continue
        if locked:
            # Written immediately before this candidate's own scoring, and closed by a
            # scored or failed entry whatever happens.
            _append({"event": "final_scoring_started", "utc": _utc(), **entry})
        status = "exception"
        try:
            # A primary-image fit is requested exactly as before arms existed.
            image = images[name]
            extra = {} if image == config.SANDBOX_IMAGES["runner"] else {"runner_image": image}
            p, failure = evaluator.predict(Path(path), fit_x, fit_y, target_x, clusters, isolation=ISOLATION, **extra)
            if failure is not None:
                status = failure.status
                failures[name] = {"status": failure.status, "detail": failure.detail,
                                  "stderr_tail": failure.stderr_tail}
            else:
                predictions[name] = p
                if locked and name == "baseline":
                    store = _baseline_store(hashes[name], partition, context["fit_variant"], label_set)
                    store.parent.mkdir(parents=True, exist_ok=True)
                    with store.open("xb") as handle:
                        np.savez(handle, predictions=p, clusters=clusters)
                status = "ok"
        finally:
            if locked:
                event = "final_scoring_scored" if status == "ok" else "final_scoring_failed"
                _append({"event": event, "status": status, "utc": _utc(), **entry})

    # The Ladder scored the full fit on the validation partition, so that is the one
    # scoring a refit can be checked against.
    reproduction = {}
    if partition == "validation" and context["fit_variant"] == "full":
        reproduction = ladder_reproduction(candidates, predictions, labels[config.RI_THRESHOLD_KT])

    # Every prediction is on disk before any analysis runs.
    scored_utc = _utc()
    rii = data.get("shipsrii")
    stem.parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if locked else "w"
    with stem.with_suffix(".npz").open(mode + "b") as handle:
        np.savez(
            handle,
            partition=np.array(partition), fit_variant=np.array(context["fit_variant"]),
            label_set=np.array(label_set), scored_utc=np.array(scored_utc), isolation=np.array(ISOLATION),
            arm=np.array(context.get("arm", "primary")),
            runner_images=np.array([f"{name}={tag}" for name, tag in sorted(images.items())], dtype=str),
            failed=np.array(sorted(failures), dtype=str),
            clusters=clusters, basins=basins, seasons=seasons, reference=reference,
            candidate_hashes=np.array([f"{name}={sha}" for name, sha in sorted(hashes.items())]),
            ladder_reproduced=np.array(
                [f"{name}={'yes' if check['reproduces'] else 'no'}" for name, check in sorted(reproduction.items())],
                dtype=str,
            ),
            **({"shipsrii": rii["probability"], "shipsrii_cross_basin": rii["cross_basin"]} if rii else {}),
            **{f"labels_{t}kt": y for t, y in labels.items()},
            **{f"pred_{name}": p for name, p in predictions.items()},
        )

    floors = None
    if partition in config.REALTIME_PARTITIONS and label_set == "real":
        floors = floor_counts(labels[config.RI_THRESHOLD_KT], clusters, partition)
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
            if label_set != "real":
                # The plan's false-claim rule: the cyclone-cluster interval on the paired
                # Brier difference against the null base-rate reference lies wholly below zero.
                interval = analysis.paired_difference(p, reference, y, clusters, **boot)
                entry["null_false_claim"] = {**interval, "false_claim": bool(interval["upper"] < 0)}
            if threshold == config.RI_THRESHOLD_KT and rii is not None:
                entry["vs_shipsrii"] = shipsrii_comparison(p, rii["probability"], y, clusters, basins, **boot)
            if threshold == config.RI_THRESHOLD_KT and floors is not None:
                entry["skill_claim_vs_reference"] = skill_claim(entry["vs_reference"]["pooled"], floors, partition)
            if name != "baseline" and "baseline" in predictions:
                base = predictions["baseline"]
                entry["vs_baseline"] = analysis.by_basin(p, base, y, clusters, basins, **boot)
                entry["per_season_vs_baseline"] = analysis.per_season(p, base, y, clusters, seasons)
                entry["jackknife_vs_baseline"] = analysis.leave_one_season_out(p, base, y, seasons)
            per_threshold[name] = entry
        results[f"{threshold}kt"] = per_threshold

    record = {
        **{key: context[key] for key in ("partition", "fit_variant", "label_set")},
        "scored_utc": scored_utc,
        "output": str(stem),
        "fit_rows": int(len(fit_y)),
        "isolation": ISOLATION,
        "arm": context.get("arm", "primary"),
        "runner_images": images,
        "runner_image_ids": _image_ids(images),
        "candidates": {
            name: {"path": str(path), "code_hash": hashes[name], "baseline_reused": plan[name] == "reuse",
                   "identical_to_baseline": plan[name] == "baseline"}
            for name, path in candidates.items()
        },
        "ledger": str(ledger_path()),
        "unlock_audit": str(config.UNLOCK_AUDIT_PATH),
        "unlock_utc": unlock_utc,
        "failures": failures,
        "ladder_reproduction": reproduction,
        "reference": data["rates"],
        "bootstrap": {"resamples": n_resamples, "seed": config.BOOTSTRAP_SEED, "level": config.INTERVAL_LEVEL},
        "reliability_bin_edges": list(config.RELIABILITY_BIN_EDGES),
        "results": results,
    }
    if rii is not None:
        record["shipsrii_reference"] = shipsrii_subset(rii, labels[config.RI_THRESHOLD_KT], clusters, basins, seasons)
        # The secondary result is traceable to the exact match table it used.
        record["shipsrii_reference"]["matched_table_sha256"] = rii["table_sha256"]
    if floors is not None:
        record["prospective_floors"] = floors
    with stem.with_suffix(".json").open(mode) as handle:
        handle.write(json.dumps(record, indent=2, default=float) + "\n")
    return record


def ladder_reproduction(candidates: dict[str, Path], predictions: dict[str, np.ndarray], y: np.ndarray) -> dict:
    """Compare each refit's validation losses with the losses the Ladder stored for that file.

    Final scoring fits every candidate again, so the model it scores is the model the Ladder
    selected only if the fit reproduces. Equal per-case losses on the validation partition
    show that it does; a difference means the locked test would score a different fit, and
    is reported rather than silently accepted. Files without stored losses, such as the
    baseline, are not checked.
    """
    out = {}
    for name, path in candidates.items():
        match = KEPT_CANDIDATE.fullmatch(Path(path).name)
        stored_path = Path(path).parent / f"ladder_best_{match.group(1)}.npy" if match else None
        if stored_path is None or not stored_path.exists() or name not in predictions:
            continue
        try:
            stored = np.load(stored_path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            # Recorded, never raised: this runs before the predictions are written.
            out[name] = {"stored_losses": str(stored_path), "reproduces": False, "max_abs_difference": None,
                         "reason": f"the stored losses could not be read: {exc}"[:200]}
            continue
        refit = (np.asarray(predictions[name], dtype=float) - np.asarray(y, dtype=float)) ** 2
        if stored.shape != refit.shape:
            out[name] = {"stored_losses": str(stored_path), "reproduces": False, "max_abs_difference": None,
                         "reason": f"the Ladder stored {stored.size} case losses and the refit has {refit.size}"}
            continue
        difference = float(np.max(np.abs(refit - stored))) if refit.size else 0.0
        out[name] = {"stored_losses": str(stored_path), "reproduces": difference <= LADDER_REPRODUCTION_TOLERANCE,
                     "max_abs_difference": difference}
    return out


def shipsrii_comparison(p, rii, y, clusters, basins, **bootstrap) -> dict:
    """Paired Brier difference against SHIPS-RII on the matched subset, pooled and by case basin.

    Negative means the candidate is better. Only cases with a usable SHIPS-RII
    probability enter; the primary population is unchanged.
    """
    mask = np.isfinite(rii)
    if not mask.any():
        return {"pooled": None, "reason": "no case has a usable SHIPS-RII probability"}
    return analysis.by_basin(np.asarray(p)[mask], rii[mask], np.asarray(y)[mask], np.asarray(clusters)[mask],
                             np.asarray(basins)[mask], **bootstrap)


def shipsrii_subset(rii: dict, y, clusters, basins, seasons) -> dict:
    """Size, coverage, and event rate of the matched subset beside the full partition's."""
    y, clusters, basins, seasons = map(np.asarray, (y, clusters, basins, seasons))
    mask = np.isfinite(rii["probability"])

    def describe(rows) -> dict:
        n = int(rows.sum())
        return {"n_cases": n, "n_cyclones": int(len(np.unique(clusters[rows]))), "n_events": int(y[rows].sum()),
                "event_rate": float(y[rows].mean()) if n else None}

    def coverage(groups) -> dict:
        return {str(g): {"n_cases": int((groups == g).sum()), "n_matched": int((mask & (groups == g)).sum()),
                         "coverage": float(mask[groups == g].mean())} for g in sorted(np.unique(groups))}

    return {
        "reference": "operational SHIPS-RII 30 kt / 24 h probability (stext SHIPS-RII row), exactly matched",
        "table": rii["table"],
        "threshold_kt": config.RI_THRESHOLD_KT,
        "full_partition": describe(np.ones(len(y), dtype=bool)),
        "matched_subset": describe(mask),
        "coverage": float(mask.mean()) if len(mask) else None,
        "coverage_by_basin": coverage(basins),
        "coverage_by_season": coverage(seasons),
        "brier_shipsrii_matched": analysis.brier(rii["probability"][mask], y[mask]) if mask.any() else None,
        "cross_basin_cases": {
            "n_cases": len(rii["cross_basin_cases"]),
            "n_in_matched_subset": sum(case["usable"] for case in rii["cross_basin_cases"]),
            "stratum": "the case basin, which is the basin the centre is in (identity.BASIN_CHANGES); counted per basin and in the pooled result",
            "cases": rii["cross_basin_cases"],
        },
    }


def floor_counts(y, clusters, partition: str) -> dict:
    """Event and cyclone counts against the frozen prospective floors."""
    n_events, n_cyclones = int(np.sum(y)), int(len(np.unique(clusters)))
    floors = {"min_events_declared": config.PROSPECTIVE_MIN_EVENTS,
              "min_events_simulated": config.PROSPECTIVE_SIMULATED_MIN_EVENTS,
              "min_cyclones": config.PROSPECTIVE_MIN_CYCLONES}
    met = {"min_events_declared": n_events >= floors["min_events_declared"],
           "min_events_simulated": n_events >= floors["min_events_simulated"],
           "min_cyclones": n_cyclones >= floors["min_cyclones"]}
    counts_met = all(met.values())
    if partition != "prospective":
        reason = "full-season 2026 is out-of-sample, not prospective, and is reported descriptively"
    elif not counts_met:
        reason = "below the prospective floors: counts, data-path checks, and label changes only"
    else:
        reason = None
    return {"n_events": n_events, "n_cyclones": n_cyclones, "floors": floors, "met": met,
            "counts_met": counts_met, "descriptive_only": reason is not None, "reason": reason}


def skill_claim(pooled: dict, floors: dict, partition: str) -> dict:
    """The plan's skill-claim rule for one candidate against the base-rate reference.

    A claim needs every count floor met and the cyclone-cluster interval on the paired
    Brier difference wholly below zero (the favorable side), on the prospective
    partition only.
    """
    excludes_zero = bool(pooled["upper"] < 0)
    return {"counts_met": floors["counts_met"], "interval_excludes_zero_favorably": excludes_zero,
            "satisfied": bool(partition == "prospective" and floors["counts_met"] and excludes_zero),
            "descriptive_only": floors["descriptive_only"]}


def primary_estimand(
    validation_npz: Path,
    locked_npz: Path,
    threshold_kt: int = config.RI_THRESHOLD_KT,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
) -> dict:
    """Difference of differences for every selected candidate, pooled and by basin.

    Reads two `score_final` outputs and refuses any pair that does not define the
    estimand: the first must be validation and the second the locked test, from two
    different files, with the same fit variant, label set, and candidate code, both
    scored in the runner container.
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
    # An output written before arms existed is a primary-arm output.
    arms = [str(data["arm"]) if "arm" in data.files else "primary" for data in (val, lock)]
    if arms[0] != arms[1]:
        raise ValueError(f"arm differs: {arms[0]} versus {arms[1]}")
    for data, tag in ((val, "validation"), (lock, "locked")):
        recorded = str(data["isolation"]) if "isolation" in data.files else "unrecorded"
        if recorded != ISOLATION:
            raise ValueError(f"the {tag} input was scored under {recorded} isolation, not {ISOLATION}")
    if sorted(val["candidate_hashes"].tolist()) != sorted(lock["candidate_hashes"].tolist()):
        raise ValueError("validation and locked results come from different candidate files")
    for data, label in ((val, "validation"), (lock, "locked")):
        if "pred_baseline" not in data.files:
            raise ValueError(f"the baseline failed on {label}; the estimand is undefined")

    label = f"labels_{threshold_kt}kt"
    names = sorted({h.split("=", 1)[0] for h in val["candidate_hashes"].tolist()} - {"baseline"})
    # Whether validation scoring reproduced the losses the Ladder stored; None where no
    # stored losses existed or the output predates the check.
    reproduced = {}
    if "ladder_reproduced" in val.files:
        reproduced = dict(item.split("=", 1) for item in val["ladder_reproduced"].tolist())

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
            part(val, name, slice(None)), part(lock, name, slice(None)), n_resamples=n_resamples),
            "reproduces_ladder": {"yes": True, "no": False}.get(reproduced.get(name)),
            "leave_one_cyclone_out": analysis.leave_one_cyclone_out(
                part(val, name, slice(None)), part(lock, name, slice(None)))}
        for basin in sorted(set(val["basins"].tolist()) & set(lock["basins"].tolist())):
            out[name][basin] = analysis.difference_in_differences(
                part(val, name, val["basins"] == basin), part(lock, name, lock["basins"] == basin),
                n_resamples=n_resamples)
    return {"threshold_kt": threshold_kt, "fit_variant": str(val["fit_variant"]),
            "label_set": str(val["label_set"]), "arm": arms[0], "estimand": out}
