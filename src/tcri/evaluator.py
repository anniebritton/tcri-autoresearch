"""The evaluator: the fixed, non-AI side of the loop.

The evaluator owns data loading, partitions, preprocessing, outcomes, scoring, and the
physical-cyclone mapping. Candidate code owns one thing: a model.

The boundary is enforced by construction, not by convention:

* Candidate code runs in separate processes. One fits the model from an array bundle
  holding fitting features and fitting labels. Others predict target cases in
  batches, each holding at most one case per physical cyclone, each in a fresh
  process with its own copy of the model and its own temporary directory. Target
  labels are never written to any bundle.
* Only the runner container (`isolation="docker"`) keeps one batch's rows out of every
  other batch's reach: each step sees one private mount and nothing else. The
  `process` path runs candidate code as the invoking user, so a candidate can still
  write a file in one batch and read it in a later one of the same scoring (through
  `..`, the scoring's private parent directory, or any path it names). The parent is
  deleted after the scoring, but nothing else on the host is protected. It is a
  development tool; every reported result is produced in the container.
* The candidate returns probabilities. The evaluator scores them and returns a single
  rounded aggregate number.
* Locked partitions are never materialized into arrays without an explicit unlock and
  a recorded reason, so no locked array can reach the candidate environment even by
  mistake. Their rows do remain in the evaluator's own dataframe, because the
  partition-integrity assertions have to see every case to check that no cyclone
  straddles a boundary. The boundary is the array bundle, not the dataframe.

What crosses back to the agent is one float. Case-level scores, labels, identifiers,
filesystem paths, and evaluator logs stay on this side.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tcri import allowlist, cases, config, dataset, identity, landmask, nulls


class LockedPartitionError(RuntimeError):
    """Raised when code attempts to materialize a locked partition without an unlock."""


# Modules a candidate has no legitimate need for. The model receives arrays; it does
# not need the filesystem, the network, or a subprocess. Reading the study tree from
# inside a candidate is the cheapest possible leak: the labelled case table, the
# best-track source, and every positive-lead column all sit on the same disk.
FORBIDDEN_IMPORTS = frozenset(
    {
        "os", "sys", "io", "glob", "pathlib", "shutil", "subprocess", "socket",
        "urllib", "requests", "http", "ftplib", "importlib", "pickle", "sqlite3",
        "ctypes", "multiprocessing", "tempfile", "builtins", "runpy", "pkgutil",
        "tcri", "pyarrow", "fastparquet", "atexit",
    }
)

FORBIDDEN_NAMES = frozenset(
    {
        "open", "eval", "exec", "compile", "__import__", "globals", "vars",
        # `__builtins__["open"]` reaches open without an ast.Name for `open`;
        # `__file__` hands the candidate its own location; `chr` rebuilds a path
        # separator from an integer, which the string-literal check cannot see.
        "__builtins__", "__file__", "chr", "getattr", "setattr", "input", "memoryview",
    }
)

# Reader and writer attributes matter more than module names. `pandas` stays available
# because candidates legitimately use it, but `pd.read_parquet` never mentions pyarrow
# in the candidate's own syntax tree, so blocking the import list alone leaves the
# answer key one call away. Writers are blocked because a file written in one predict
# call and read in a later one pools cases across batches outside the container.
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "read_text", "read_bytes", "system", "popen", "glob", "iglob", "listdir", "walk",
        "read_parquet", "read_csv", "read_table", "read_pickle", "read_feather",
        "read_hdf", "read_json", "read_excel", "read_orc", "read_sql",
        "load", "loadtxt", "genfromtxt", "fromfile", "memmap",
        "save", "savez", "savez_compressed", "savetxt", "tofile", "dump",
        "to_pickle", "to_csv", "to_parquet", "to_feather", "to_hdf", "to_json", "to_excel",
        "to_orc", "to_sql", "to_stata", "to_xml", "to_html", "to_latex", "to_markdown",
    }
)


# The wide-memory arm's added libraries read and write model files through their own
# methods and keyword arguments; these are rejected for that arm's candidates as well.
# A data file passed by name (`lgb.Dataset("x.bin")`, `xgb.DMatrix("x")`) is not caught,
# and CatBoost writes its training log to `catboost_info` in the working directory by
# default. Under docker isolation neither reaches anything: every step's /io mount is
# fresh and the root filesystem is read-only. Under process isolation, a development
# tool, the working directory is a temporary directory on the host.
WIDE_MEMORY_FORBIDDEN_ATTRIBUTES = frozenset({"dump_model", "load_model", "save_binary", "save_model"})
WIDE_MEMORY_FORBIDDEN_KEYWORDS = frozenset({"model_file", "train_dir"})


def _forbidden_attribute(name: str, arm: str = "primary") -> bool:
    # `write_text`, `write_bytes`, and every other `write_*` method writes a file.
    if arm == "wide-memory" and name in WIDE_MEMORY_FORBIDDEN_ATTRIBUTES:
        return True
    return name in FORBIDDEN_ATTRIBUTES or name.startswith("write_")


def static_check(candidate_path: Path, arm: str = "primary") -> str | None:
    """Reject a candidate that reaches outside its arrays, before executing it.

    This is a cheap, deterministic gate, not a sandbox. It parses the candidate and
    refuses obvious escape routes: filesystem and network imports, file readers and
    writers whether reached as attributes or imported by name (`from numpy import
    load`), dynamic execution, `global` and `nonlocal`, and literal path separators. A
    determined candidate can defeat it; an ordinary one that wanders toward the answer
    key cannot. The runner container is the control that does not depend on it.
    The wide-memory arm adds the rules in `WIDE_MEMORY_FORBIDDEN_ATTRIBUTES` and
    `WIDE_MEMORY_FORBIDDEN_KEYWORDS`.

    Returns a reason string when the candidate is rejected, or None when it passes.
    """
    import ast

    try:
        tree = ast.parse(candidate_path.read_text())
    except SyntaxError as exc:
        return f"candidate does not parse: {exc}"

    # Docstrings are prose, and a rejection over prose costs the agent an iteration it
    # cannot diagnose. A docstring used as a path would need `__doc__` plus a reader,
    # and the container holds no study file to reach in any case.
    docstrings = set()
    for owner in ast.walk(tree):
        if isinstance(owner, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and owner.body:
            first = owner.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                return f"forbidden import from: {node.module}"
            for alias in node.names:
                if alias.name in FORBIDDEN_NAMES or _forbidden_attribute(alias.name, arm):
                    return f"forbidden import: {alias.name} from {node.module}"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"forbidden name: {node.id}"
        elif isinstance(node, ast.Attribute) and _forbidden_attribute(node.attr, arm):
            return f"forbidden attribute access: .{node.attr}"
        elif arm == "wide-memory" and isinstance(node, ast.keyword) and node.arg in WIDE_MEMORY_FORBIDDEN_KEYWORDS:
            return f"forbidden keyword argument: {node.arg}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            if "/" in node.value or "\\" in node.value:
                return f"string literal contains a path separator: {node.value[:60]!r}"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            # State carried from one predict call to the next is how a candidate would
            # pool cases across batches. This catches only the trivially visible form;
            # a mutable module-level container defeats it. The control is that every
            # batch runs in a fresh process or container, where no such state survives.
            return f"forbidden statement: {type(node).__name__.lower()} {', '.join(node.names)}"
    return None


def cyclone_batches(groups: np.ndarray, seed: int = config.PREDICT_BATCH_SEED) -> list[np.ndarray]:
    """Split target rows into prediction batches holding at most one case per cyclone.

    Handed every target case at once, a candidate can link a case to a later case of
    the same storm by content, such as the next day of year at a nearby position, and
    read that case's initial intensity, which is its own 24-hour outcome. Shuffling
    rows does not stop this; separating the cases does. With one case per cyclone in a
    batch, no case in the batch carries another's future.

    There are as many batches as the longest cyclone has cases. Each cyclone's cases
    go to a uniformly random subset of the batches rather than to batch 0, 1, 2 in
    time order, so batch sizes are roughly equal and a small batch does not announce
    that its members belong to long-lived storms, a fact about the future.

    Returns row indices per batch, each batch in a random order. `groups` is evaluator
    metadata; the candidate never receives it.
    """
    groups = np.asarray(groups)
    if len(groups) == 0:
        return []
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    n_batches = int(np.bincount(inverse).max())
    batch_of = np.empty(len(groups), dtype=np.int64)
    for code in range(int(inverse.max()) + 1):
        rows = np.flatnonzero(inverse == code)
        batch_of[rows] = rng.choice(n_batches, size=len(rows), replace=False)
    batches = [rng.permutation(np.flatnonzero(batch_of == b)) for b in range(n_batches)]
    return [batch for batch in batches if len(batch)]


def _run_step(
    isolation: str, candidate_path: Path, step: list, produced: Path, workdir: Path,
    timeout_seconds: int, memory_limit_mb: int, runner_image: str | None = None,
) -> tuple[str, str] | None:
    """Run one runner step, `["fit", bundle, model]` or `["predict", model, batch, output]`.

    Returns `(status, stderr)` on failure and None when `produced` was written.
    `runner_image` is the container image tag (default: the primary runner image);
    process isolation ignores it.
    """
    if isolation == "docker":
        from tcri import sandbox

        if step[0] == "fit":
            outcome = sandbox.run_fit(candidate_path, step[1], step[2], timeout_seconds, memory_limit_mb,
                                      image=runner_image)
        else:
            outcome = sandbox.run_predict(candidate_path, step[1], step[2], step[3], timeout_seconds, memory_limit_mb,
                                          image=runner_image)
        if outcome.timed_out:
            return "timeout", ""
        if outcome.returncode != 0 or not produced.exists():
            return "error", outcome.stderr
        return None
    command = [
        sys.executable, "-m", "tcri.candidate_runner", step[0], str(candidate_path),
        *(str(item) for item in step[1:]), str(memory_limit_mb),
    ]
    # Fit and every prediction batch are separate processes; a fixed hash seed gives them
    # one iteration order for sets of strings, as the runner image's ENV does in containers.
    env = {**os.environ, "PYTHONHASHSEED": config.RUNNER_HASH_SEED}
    try:
        completed = subprocess.run(command, cwd=workdir, capture_output=True, text=True, timeout=timeout_seconds,
                                   env=env)
    except subprocess.TimeoutExpired:
        return "timeout", ""
    if completed.returncode != 0 or not produced.exists():
        return "error", completed.stderr
    return None


def _read_predictions(path: Path) -> np.ndarray | str:
    """A returned prediction file as a float64 array, or the reason it is not one.

    The file is candidate-controlled. `np.load` returns an `NpzFile` for a zip archive,
    so anything other than a plain float64 `.npy` array is a candidate failure.
    """
    try:
        values = np.load(path, allow_pickle=False)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"[:200]
    if not isinstance(values, np.ndarray):
        if hasattr(values, "close"):
            values.close()
        return f"not a .npy array: {type(values).__name__}"
    if values.dtype != np.float64:
        return f"dtype {values.dtype}, expected float64"
    return values


@dataclass
class CandidateResult:
    """Outcome of one candidate evaluation.

    Only `score` crosses back to the agent. The remaining fields are for the
    investigator's append-only log.
    """

    status: str
    score: float | None
    wall_seconds: float
    stderr_tail: str = ""
    n_validation: int = 0
    detail: dict = field(default_factory=dict)
    # Per-case squared errors, evaluator side only. The Ladder needs them for its
    # paired test; they are never logged and never cross the boundary.
    case_losses: np.ndarray | None = field(default=None, repr=False)


def brier_score(probabilities: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probabilities - outcomes) ** 2))


@dataclass
class LadderStep:
    released: float
    improved: bool
    threshold: float | None


class Ladder:
    """Parameter-free Ladder mechanism (Blum & Hardt 2015, Algorithm 2).

    Repeatedly releasing a validation score lets an adaptive search fit the
    validation labels; rounding alone carries no bound on that. The Ladder releases a
    new score only when a submission beats the current best by more than one
    standard error of the paired per-case loss difference, rounded to 1/n.
    Otherwise it releases the previous best again, so a submission that does not
    improve reveals nothing beyond "not better".

    The formal guarantee in that paper (Theorem 3.1) is for the fixed-step version,
    whose step size at this sample size would be as large as the score itself. This
    is the variant the authors ran in their own experiments, and the study cites it
    as such.
    """

    # One deviation from the paper, which scored 0/1 error: a mean of 0/1 losses is
    # already a multiple of 1/n, so comparing against the rounded best loses nothing
    # there. Brier losses are continuous, and comparing against a best rounded upward
    # would let even an identical resubmission count as an improvement. The
    # comparison uses the unrounded best; only the released value is rounded.
    #
    # A submission that changes one case's loss by b has a paired mean difference of
    # exactly b/n and a threshold of exactly b/n, so it sits on the boundary; the
    # tolerance keeps floating-point error from tipping it over.
    TOLERANCE = 1e-12

    def __init__(self) -> None:
        self.best_raw = float("inf")
        self.released = float("inf")
        self.best_losses: np.ndarray | None = None

    def submit(self, losses: np.ndarray) -> LadderStep:
        losses = np.asarray(losses, dtype=np.float64)
        n = len(losses)
        reference = self.best_losses if self.best_losses is not None else np.zeros(n)
        threshold = float(np.std(losses - reference, ddof=1) / np.sqrt(n))
        score = float(np.mean(losses))
        if score < self.best_raw - threshold - self.TOLERANCE:
            self.best_raw = score
            self.released = round(score * n) / n
            self.best_losses = losses
            return LadderStep(released=self.released, improved=True, threshold=threshold)
        return LadderStep(released=self.released, improved=False, threshold=threshold)

    def restore(self, losses: np.ndarray, released: float) -> None:
        """Resume from a logged best: its rescored per-case losses and the value released then."""
        self.best_losses = np.asarray(losses, dtype=np.float64)
        self.best_raw = float(np.mean(self.best_losses))
        self.released = released


class Evaluator:
    """Builds partitions and scores candidates."""

    def __init__(
        self, allow_locked: bool = False, unlock_reason: str | None = None, null_replicate: int | None = None
    ) -> None:
        if null_replicate is not None and not nulls.valid_replicate(null_replicate):
            raise ValueError(f"null replicate must be in 0..{nulls.NULL_REPLICATES - 1}, or "
                             f"{nulls.WIDE_MEMORY_NULL_REPLICATES.start}..{nulls.WIDE_MEMORY_NULL_REPLICATES.stop - 1} "
                             "for the wide-memory arm")
        if allow_locked:
            if not unlock_reason:
                raise ValueError("unlocking a locked partition requires a recorded reason")
            # A keyword argument is not an access control. Anything that can read this
            # file can pass the argument, so the unlock additionally requires an
            # environment variable set outside the code the agent can see, and it
            # leaves an audit record. This raises the cost of an accidental or casual
            # unlock; it does not stop a determined one. Real protection is keeping
            # locked data off the machine the agent can reach.
            if not os.environ.get(config.UNLOCK_ENV_VAR):
                raise LockedPartitionError(
                    f"locked partitions require {config.UNLOCK_ENV_VAR} to be set, "
                    "and unlocking is a one-time protocol event"
                )
        # The audit timestamp identifies this session's own unlock to the final-scoring
        # ledger, which must account for every unlock the audit records.
        self.unlock_utc = self._record_unlock(unlock_reason) if allow_locked else None
        self.allow_locked = allow_locked
        self.unlock_reason = unlock_reason
        self.null_replicate = null_replicate
        self._frame: pd.DataFrame | None = None
        self._features: list[str] | None = None
        self.build_report: dict = {}
        # Reads of locked rows through `_partition_frame`. Final scoring records the count
        # so a refused session cannot silently account for an unlock that read labels.
        self.locked_reads = 0

    @staticmethod
    def _record_unlock(reason: str) -> str:
        """Append an unlock to the audit trail and return its timestamp.

        Opening the locked test is a one-time protocol event. If it happens, the
        record has to survive independently of the run log, because a run that opened
        the locked test and one that did not are otherwise indistinguishable. The file
        is a plain append, not tamper-evident; it is the authoritative record because
        every unlock writes it, not because it cannot be edited. Timestamps carry
        microseconds so each entry can be named on its own.
        """
        path = config.UNLOCK_AUDIT_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "event": "locked_partition_unlock",
            "reason": reason,
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        }
        with path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        return record["utc"]

    # ---------------------------------------------------------------- data

    def prepare(self) -> pd.DataFrame:
        """Load, resolve identity, deduplicate, filter, and partition the case table."""
        raw = dataset.load()
        mapping = pd.read_parquet(config.DERIVED_DIR / "identity_mapping.parquet")
        frame = raw.merge(mapping[["atcf_id", "physical_id"]], on="atcf_id", how="left")
        frame["physical_id"] = frame["physical_id"].fillna(frame["atcf_id"])

        allowed = allowlist.build(list(frame.columns))
        predictor_columns = [item.column for item in allowed]

        frame, dedup_report = identity.deduplicate_physical_time(frame)

        # Position-only land rule: best-track paths, followed by physical cyclone,
        # against Natural Earth 1:10m land. See tcri.landmask.
        best_track = pd.read_parquet(dataset.BEST_TRACK_TABLE)
        best_track = best_track.merge(mapping[["atcf_id", "physical_id"]], on="atcf_id", how="left")
        best_track["physical_id"] = best_track["physical_id"].fillna(best_track["atcf_id"])
        frame = frame.join(landmask.land_flags(frame, best_track))

        eligibility = cases.apply_eligibility(frame)
        frame = cases.add_derived_fields(eligibility.frame)
        frame["partition"] = cases.assign_partition(frame["season"])
        frame = frame[frame["partition"].notna()]
        cases.assert_partition_integrity(frame)
        # Checks that read no outcome value run on every partition, so a defect in
        # locked rows surfaces before any unlock. Checks that read outcome winds or
        # labels run only on partitions this evaluator may materialize.
        dataset.check_wind_units(frame)
        dataset.check_time_alignment(frame, best_track)
        dataset.check_outcome_interval(frame, labels=False)
        readable = frame[frame["partition"].isin(self._readable_partitions())]
        dataset.check_label_provenance(readable, best_track)
        dataset.check_outcome_interval(readable)

        candidate_features = predictor_columns + list(allowlist.DERIVED_FIELDS)

        # Drop features with no observed value in the fitting partition, decided from that
        # partition alone; an empty column breaks some model families.
        fit_rows = frame[frame["season"].between(*config.PARTITIONS["fit"])]
        observed = fit_rows[candidate_features].notna().any()
        self._features = [name for name in candidate_features if bool(observed.get(name, False))]
        dropped = [name for name in candidate_features if name not in set(self._features)]

        self._frame = frame
        self.build_report = {
            "dedup": dedup_report,
            "eligibility": eligibility.counts,
            "features": len(self._features),
            "features_dropped_all_missing_in_fit": len(dropped),
            "dropped_feature_examples": sorted(dropped)[:8],
            "partition_rows": frame["partition"].value_counts().to_dict(),
            # Event rates are outcome statistics, so locked partitions are left out
            # unless this evaluator was unlocked. Row and cyclone counts carry no label.
            "partition_event_rate": frame[
                frame["partition"].isin(config.OPEN_PARTITIONS) | self.allow_locked
            ].groupby("partition")["ri_label"].mean().round(4).to_dict(),
            "partition_cyclones": frame.groupby("partition")["physical_id"].nunique().to_dict(),
        }
        if self.null_replicate is not None:
            self._apply_null_labels()
        return self._frame

    @classmethod
    def check_sources(cls, partition: str) -> None:
        """Raise unless the tables a partition is read from exist. Reads no label.

        Final scoring calls this before it unlocks, so a missing table refuses the
        session instead of failing after the unlock is recorded.
        """
        if partition in config.REALTIME_PARTITIONS:
            from tcri import realtime

            realtime.check_build()
            return
        mapping = config.DERIVED_DIR / "identity_mapping.parquet"
        for path in (dataset.CASE_TABLE, dataset.BEST_TRACK_TABLE, mapping):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; run `tcri build-dataset` and `tcri resolve-identity`")

    def _readable_partitions(self) -> set[str]:
        return set(config.PARTITIONS) if self.allow_locked else set(config.OPEN_PARTITIONS)

    def _apply_null_labels(self) -> None:
        """Replace labels with null replicate `null_replicate`, partition by partition.

        Labels are reassigned as contiguous, time-ordered sequences between cyclones of
        the same basin, within each partition separately. Locked partitions get null labels only on an unlocked
        evaluator; otherwise their labels are
        blanked, so real and null labels never sit in one frame. Candidates see exactly
        what they see in an ordinary run: the fitting labels in the bundle are null, and
        the one returned score is against null validation labels.
        """
        frame = self.frame.copy()
        readable = self._readable_partitions()
        for partition in frame["partition"].unique():
            rows = frame["partition"] == partition
            if partition in readable:
                frame.loc[rows, "ri_label"] = nulls.generate(frame[rows], self.null_replicate)
            else:
                frame.loc[rows, "ri_label"] = np.nan
        # Intensity change is the real outcome; sensitivity labels do not exist for nulls.
        frame["delta_vmax_kt"] = np.nan
        self._frame = frame

    @property
    def frame(self) -> pd.DataFrame:
        if self._frame is None:
            self.prepare()
        assert self._frame is not None
        return self._frame

    @property
    def features(self) -> list[str]:
        if self._features is None:
            self.prepare()
        assert self._features is not None
        return self._features

    def matrices(self, partition: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Return features, labels, and evaluator-side metadata for one partition."""
        if partition in config.LOCKED_PARTITIONS and not self.allow_locked:
            raise LockedPartitionError(
                f"partition {partition!r} is locked; it is scored once, after the protocol "
                "freezes, with a recorded unlock reason"
            )
        # Every fit, in every arm, passes through here, so a feature without a
        # non-positive valid time stops the pipeline before any model is fitted.
        allowlist.check_temporal_validity(self.features)
        subset = self._partition_frame(partition)
        # Real-time rows lack some developmental columns; those arrive as missing,
        # in the same column order the candidate was fitted on.
        features = subset.reindex(columns=self.features).to_numpy(dtype=np.float64)
        labels = subset["ri_label"].to_numpy(dtype=np.float64)
        meta = subset[["physical_id", "atcf_id", "init_iso", "season", "basin"]].reset_index(drop=True)
        return features, labels, meta

    def labels_at(self, partition: str, threshold_kt: int) -> np.ndarray:
        """Outcome labels for a partition at a sensitivity threshold, in `matrices` order.

        Used only to rescore frozen final candidates; fitting always uses the primary
        30 kt labels. The locked-partition rule applies exactly as in `matrices`.
        """
        if partition in config.LOCKED_PARTITIONS and not self.allow_locked:
            raise LockedPartitionError(f"partition {partition!r} is locked")
        if self.null_replicate is not None:
            raise ValueError("sensitivity thresholds are undefined for null labels")
        subset = self._partition_frame(partition)
        delta = subset["delta_vmax_kt"].to_numpy(dtype=np.float64)
        return (delta >= threshold_kt).astype(np.float64)

    def _partition_frame(self, partition: str) -> pd.DataFrame:
        """Rows of one partition. The 2026 partitions come from the real-time tables."""
        if partition in config.LOCKED_PARTITIONS:
            # Counts reads through this method only. An unlocked evaluator's `frame`
            # and `build_report` also hold locked rows and rates, and are not counted;
            # the unlock audit, not this counter, is the record that locked data was
            # reachable.
            self.locked_reads += 1
        if partition in config.REALTIME_PARTITIONS:
            # Null labels replace labels in `self.frame` only; the 2026 tables would
            # hand a null evaluator the real outcomes.
            if self.null_replicate is not None:
                raise ValueError("null labels exist only for the historical partitions")
            # The same gate as final_scoring.check_ready, repeated where every read
            # passes, so no path reaches 2026 rows before the freeze and 2 December.
            if config.PROSPECTIVE_FREEZE_UTC is None:
                raise LockedPartitionError(f"{partition} is unreadable until PROSPECTIVE_FREEZE_UTC is set")
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if now < config.EARLIEST_2026_SCORING_UTC:
                raise LockedPartitionError(f"{partition} is unreadable before {config.EARLIEST_2026_SCORING_UTC}")
            from tcri import realtime

            frame = realtime.read_locked(self)
            return frame[frame[partition].astype(bool)].sort_values(["physical_id", "init_iso"])
        return self.frame[self.frame["partition"] == partition]

    # ------------------------------------------------------------ scoring

    def score_candidate(
        self,
        candidate_path: Path,
        timeout_seconds: int = 600,
        memory_limit_mb: int = 4096,
        isolation: str = "process",
        runner_image: str | None = None,
    ) -> CandidateResult:
        """Fit and score one candidate on validation behind the process or container boundary.

        `process` runs the candidate as subprocesses of the evaluator: a development
        tool, not a boundary, since the candidate can still read and write the host
        filesystem. `docker` runs each step in a runner container with no network and
        only that step's label-free bundle mounted. Every reported result, in every arm
        and in final scoring, uses `docker`.
        """
        fit_x, fit_y, _ = self.matrices("fit")
        val_x, val_y, meta = self.matrices("validation")
        started = time.time()
        predictions, failure = self._fit_and_predict(
            candidate_path, fit_x, fit_y, val_x, meta["physical_id"].to_numpy(),
            timeout_seconds, memory_limit_mb, isolation, runner_image,
        )
        if failure is not None:
            failure.n_validation = len(val_y)
            return failure
        return self._score_predictions(predictions, val_y, time.time() - started)

    def predict(
        self,
        candidate_path: Path,
        fit_x: np.ndarray,
        fit_y: np.ndarray,
        target_x: np.ndarray,
        groups: np.ndarray,
        timeout_seconds: int = 600,
        memory_limit_mb: int = 4096,
        isolation: str = "process",
        runner_image: str | None = None,
    ) -> tuple[np.ndarray | None, CandidateResult | None]:
        """Fit a candidate on the given rows and return its probabilities on `target_x`.

        The same static check, batching, and process or container boundary as
        `score_candidate`. Used for final scoring and the floor simulation, which need
        case-level predictions on the evaluator side. `groups` gives each target row's
        physical cyclone. Returns `(predictions, None)` or `(None, failure)`,
        predictions in the caller's row order.
        """
        started = time.time()
        predictions, failure = self._fit_and_predict(
            candidate_path, fit_x, fit_y, target_x, groups, timeout_seconds, memory_limit_mb, isolation, runner_image
        )
        if failure is not None:
            return None, failure
        # Validity checks only; the dummy outcomes are never used as labels.
        check = self._score_predictions(predictions, np.zeros(len(target_x)), time.time() - started)
        if check.status != "ok":
            return None, check
        return predictions, None

    def _fit_and_predict(
        self, candidate_path: Path, fit_x: np.ndarray, fit_y: np.ndarray, target_x: np.ndarray,
        groups: np.ndarray, timeout_seconds: int, memory_limit_mb: int, isolation: str,
        runner_image: str | None = None,
    ) -> tuple[np.ndarray | None, CandidateResult | None]:
        """Fit once, then predict cyclone-separated batches, each in a fresh process.

        Fitting and the prediction phase each get `timeout_seconds` of wall time.
        Predictions come back in the caller's row order.
        """
        if isolation not in ("process", "docker"):
            raise ValueError(f"unknown isolation {isolation!r}")
        # The runner image identifies the arm: a candidate fitted in the wide-memory
        # runner is checked against that arm's added rules.
        arm = "wide-memory" if runner_image == config.ARM_SANDBOX_IMAGES["wide-memory"]["runner"] else "primary"
        rejection = static_check(candidate_path, arm) if arm != "primary" else static_check(candidate_path)
        if rejection is not None:
            return None, CandidateResult(
                status="rejected_static_check", score=None, wall_seconds=0.0, detail={"reason": rejection}
            )
        if len(groups) != len(target_x):
            raise ValueError("groups must give one physical cyclone per target row")
        started = time.time()
        names = np.array(self.features, dtype=object)
        candidate_path = Path(candidate_path).resolve()

        def failed(status: str, stderr: str = "", **detail) -> CandidateResult:
            return CandidateResult(status=status, score=None, wall_seconds=time.time() - started,
                                   stderr_tail=stderr[-2000:], detail=detail)

        with tempfile.TemporaryDirectory(prefix="tcri-candidate-") as workdir, \
                tempfile.TemporaryDirectory(prefix="tcri-batches-") as batches_parent:
            work = Path(workdir)
            fit_dir = work / "fit"
            fit_dir.mkdir()
            np.savez(fit_dir / "data.npz", fit_x=fit_x, fit_y=fit_y, feature_names=names)
            model = work / "model.pkl"
            outcome = _run_step(isolation, candidate_path, ["fit", fit_dir / "data.npz", model],
                                model, fit_dir, timeout_seconds, memory_limit_mb, runner_image)
            if outcome is not None:
                return None, failed(outcome[0], outcome[1], step="fit")
            model.chmod(0o400)

            batches = cyclone_batches(groups)
            deadline = time.time() + timeout_seconds
            predictions = np.full(len(target_x), np.nan)
            problems: list[CandidateResult] = []

            def run_batch(index: int) -> None:
                if problems:
                    return
                rows = batches[index]
                # Outside `work`, so the shared pickle is not reachable through `..`.
                # On the process path every batch of this scoring shares the private
                # parent, which is removed with the scoring; only the container separates
                # batches.
                batch_dir = Path(tempfile.mkdtemp(prefix="tcri-batch-", dir=batches_parent))
                try:
                    if isolation == "docker":
                        batch_model = model  # the runner copies it into the batch's own mount
                    else:
                        # A per-batch copy, so a batch that rewrites its model cannot
                        # hand state to the next.
                        batch_model = batch_dir / "model.pkl"
                        shutil.copyfile(model, batch_model)
                    np.savez(batch_dir / "batch.npz", x=target_x[rows], feature_names=names)
                    output = batch_dir / "predictions.npy"
                    outcome = _run_step(
                        isolation, candidate_path,
                        ["predict", batch_model, batch_dir / "batch.npz", output],
                        output, batch_dir, max(1, int(deadline - time.time())), memory_limit_mb, runner_image,
                    )
                    if outcome is not None:
                        problems.append(failed(outcome[0], outcome[1], step="predict"))
                        return
                    values = _read_predictions(output)
                    if isinstance(values, str):
                        problems.append(failed("invalid_output", reason=values))
                        return
                    if values.shape != (len(rows),):
                        problems.append(failed("invalid_shape", returned=list(values.shape), expected=[len(rows)]))
                        return
                    predictions[rows] = values
                except Exception as exc:  # one batch's failure is the candidate's failure, never a crash
                    problems.append(failed("error", f"{type(exc).__name__}: {exc}", step="predict"))
                finally:
                    shutil.rmtree(batch_dir, ignore_errors=True)

            with ThreadPoolExecutor(max_workers=config.PREDICT_WORKERS) as pool:
                list(pool.map(run_batch, range(len(batches))))
            if problems:
                return None, problems[0]
        return predictions, None

    def _score_predictions(
        self, predictions: np.ndarray, outcomes: np.ndarray, wall: float
    ) -> CandidateResult:
        if predictions.shape != outcomes.shape:
            return CandidateResult(
                status="invalid_shape",
                score=None,
                wall_seconds=wall,
                n_validation=len(outcomes),
                detail={"returned": list(predictions.shape), "expected": list(outcomes.shape)},
            )
        if not np.all(np.isfinite(predictions)):
            return CandidateResult(
                status="invalid_values",
                score=None,
                wall_seconds=wall,
                n_validation=len(outcomes),
                detail={"non_finite": int((~np.isfinite(predictions)).sum())},
            )
        if predictions.min() < 0.0 or predictions.max() > 1.0:
            return CandidateResult(
                status="out_of_range",
                score=None,
                wall_seconds=wall,
                n_validation=len(outcomes),
                detail={"min": float(predictions.min()), "max": float(predictions.max())},
            )

        score = round(brier_score(predictions, outcomes), config.SCORE_DECIMALS)
        return CandidateResult(
            status="ok",
            score=score,
            wall_seconds=wall,
            n_validation=len(outcomes),
            case_losses=(predictions - outcomes) ** 2,
        )

    # --------------------------------------------------------- references

    def base_rate_reference(self) -> dict[str, float]:
        """Fitting-period event frequency by basin, frozen before validation is used."""
        fit = self.frame[self.frame["partition"] == "fit"]
        rates = fit.groupby("basin")["ri_label"].mean().to_dict()
        rates["_all"] = float(fit["ri_label"].mean())
        return {key: float(value) for key, value in rates.items()}

    def reference_score(self, partition: str = "validation") -> float:
        """Brier score of the frozen base-rate reference on a partition."""
        if partition in config.LOCKED_PARTITIONS and not self.allow_locked:
            raise LockedPartitionError(f"partition {partition!r} is locked")
        rates = self.base_rate_reference()
        subset = self._partition_frame(partition)
        predictions = subset["basin"].map(lambda basin: rates.get(basin, rates["_all"])).to_numpy()
        outcomes = subset["ri_label"].to_numpy(dtype=float)
        return round(brier_score(predictions, outcomes), config.SCORE_DECIMALS)

    def save_report(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.build_report, indent=2, default=str) + "\n")
