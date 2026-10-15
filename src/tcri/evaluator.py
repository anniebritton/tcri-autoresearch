"""The evaluator: the fixed, non-AI side of the loop.

The evaluator owns data loading, partitions, preprocessing, outcomes, scoring, and the
physical-cyclone mapping. Candidate code owns one thing: a model.

The boundary is enforced by construction, not by convention:

* Candidate code runs in a separate process with a working directory containing one
  file: an array bundle holding fitting features, fitting labels, and validation
  features. Validation labels are never written to that file.
* The candidate returns validation probabilities. The evaluator scores them and returns
  a single rounded aggregate number.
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
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tcri import allowlist, cases, config, dataset, identity, landmask, nulls


class LockedPartitionError(RuntimeError):
    """Raised when code attempts to materialize a locked partition without an unlock."""


class CandidateRejected(RuntimeError):
    """Raised when a candidate fails the static check before it is ever executed."""


# Modules a candidate has no legitimate need for. The model receives arrays; it does
# not need the filesystem, the network, or a subprocess. Reading the study tree from
# inside a candidate is the cheapest possible leak: the labelled case table, the
# best-track source, and every positive-lead column all sit on the same disk.
FORBIDDEN_IMPORTS = frozenset(
    {
        "os", "sys", "io", "glob", "pathlib", "shutil", "subprocess", "socket",
        "urllib", "requests", "http", "ftplib", "importlib", "pickle", "sqlite3",
        "ctypes", "multiprocessing", "tempfile", "builtins", "runpy", "pkgutil",
        "tcri", "pyarrow", "fastparquet",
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

# Reader attributes matter more than module names. `pandas` stays available because
# candidates legitimately use it, but `pd.read_parquet` never mentions pyarrow in the
# candidate's own syntax tree, so blocking the import list alone leaves the answer key
# one call away.
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "read_text", "read_bytes", "system", "popen", "glob", "iglob", "listdir", "walk",
        "read_parquet", "read_csv", "read_table", "read_pickle", "read_feather",
        "read_hdf", "read_json", "read_excel", "read_orc", "read_sql",
        "load", "loadtxt", "genfromtxt", "fromfile", "memmap",
    }
)


def static_check(candidate_path: Path) -> str | None:
    """Reject a candidate that reaches outside its arrays, before executing it.

    This is a cheap, deterministic gate, not a sandbox. It parses the candidate and
    refuses obvious escape routes: filesystem and network imports, dynamic execution,
    and literal path separators. A determined candidate can defeat it; an ordinary one
    that wanders toward the answer key cannot.

    Returns a reason string when the candidate is rejected, or None when it passes.
    """
    import ast

    try:
        tree = ast.parse(candidate_path.read_text())
    except SyntaxError as exc:
        return f"candidate does not parse: {exc}"

    # Docstrings are prose. The headless pilot lost an iteration to a docstring that
    # said "linear/boosted", which the agent had no way to diagnose. A docstring used
    # as a path would need `__doc__` plus a reader, and the container holds no study
    # file to reach in any case.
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
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"forbidden name: {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            return f"forbidden attribute access: .{node.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            if "/" in node.value or "\\" in node.value:
                return f"string literal contains a path separator: {node.value[:60]!r}"
    return None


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


class Evaluator:
    """Builds partitions and scores candidates."""

    def __init__(
        self, allow_locked: bool = False, unlock_reason: str | None = None, null_replicate: int | None = None
    ) -> None:
        if null_replicate is not None and not 0 <= null_replicate < nulls.NULL_REPLICATES:
            raise ValueError(f"null replicate must be in 0..{nulls.NULL_REPLICATES - 1}")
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
            self._record_unlock(unlock_reason)
        self.allow_locked = allow_locked
        self.unlock_reason = unlock_reason
        self.null_replicate = null_replicate
        self._frame: pd.DataFrame | None = None
        self._features: list[str] | None = None
        self.build_report: dict = {}

    @staticmethod
    def _record_unlock(reason: str) -> None:
        """Append an unlock to a tamper-evident audit trail.

        Opening the locked test is a one-time protocol event. If it happens, the
        record has to survive independently of the run log, because a run that opened
        the locked test and one that did not are otherwise indistinguishable.
        """
        path = config.UNLOCK_AUDIT_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "event": "locked_partition_unlock",
            "reason": reason,
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    # ---------------------------------------------------------------- data

    def prepare(self) -> pd.DataFrame:
        """Load, resolve identity, deduplicate, filter, and partition the case table."""
        raw = dataset.load()
        mapping = pd.read_parquet(config.DERIVED_DIR / "identity_mapping.parquet")
        frame = raw.merge(mapping[["atcf_id", "physical_id"]], on="atcf_id", how="left")
        frame["physical_id"] = frame["physical_id"].fillna(frame["atcf_id"])

        allowed = allowlist.build(list(frame.columns))
        predictor_columns = [item.column for item in allowed]

        frame, dedup_report = identity.deduplicate_physical_time(frame, predictor_columns)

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

        # Drop features with no observed value in the fitting partition. In the
        # developmental record most environmental rows begin at hour 0 and leave the
        # -6 and -12 slots blank, so the lag columns for those rows are empty by
        # construction rather than by chance. Handing a candidate 218 all-missing
        # columns is an evaluator defect: it wastes the search and breaks model
        # families whose binning cannot fit an empty column.
        #
        # The decision uses the fitting partition only, so it never inspects
        # validation or locked data.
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

    def _readable_partitions(self) -> set[str]:
        return set(config.PARTITIONS) if self.allow_locked else set(config.OPEN_PARTITIONS)

    def _apply_null_labels(self) -> None:
        """Replace labels with null replicate `null_replicate`, partition by partition.

        Strata cut points come from fitting and validation rows only. Locked partitions
        get null labels only on an unlocked evaluator; otherwise their labels are
        blanked, so real and null labels never sit in one frame. Candidates see exactly
        what they see in an ordinary run: the fitting labels in the bundle are null, and
        the one returned score is against null validation labels.
        """
        frame = self.frame.copy()
        spec = nulls.freeze_strata(frame)
        readable = self._readable_partitions()
        for partition in frame["partition"].unique():
            rows = frame["partition"] == partition
            if partition in readable:
                frame.loc[rows, "ri_label"] = nulls.generate(frame[rows], spec, self.null_replicate)
            else:
                frame.loc[rows, "ri_label"] = np.nan
        # Intensity change is the real outcome; sensitivity labels do not exist for nulls.
        frame["delta_vmax_kt"] = np.nan
        self._frame = frame
        self.null_spec = spec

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
        if getattr(self, "null_replicate", None) is not None:
            raise ValueError("sensitivity thresholds are undefined for null labels")
        subset = self._partition_frame(partition)
        delta = subset["delta_vmax_kt"].to_numpy(dtype=np.float64)
        return (delta >= threshold_kt).astype(np.float64)

    def _partition_frame(self, partition: str) -> pd.DataFrame:
        """Rows of one partition. The 2026 partitions come from the real-time tables."""
        if partition in config.REALTIME_PARTITIONS:
            from tcri import realtime

            if partition == "prospective" and config.PROSPECTIVE_FREEZE_UTC is None:
                raise ValueError("the prospective partition is undefined until PROSPECTIVE_FREEZE_UTC is set")
            frame = realtime.read_locked(self)
            return frame[frame[partition].astype(bool)].sort_values(["physical_id", "init_iso"])
        return self.frame[self.frame["partition"] == partition]

    def shuffled_validation(self) -> tuple[np.ndarray, np.ndarray]:
        """Validation features in a fixed random order, with the matching labels.

        Rows otherwise arrive sorted by physical cyclone and time, which is itself a
        case identifier: 93.8 percent of adjacent validation rows share a cyclone, and
        an outcome is far more likely when its neighbour's is. Consecutive cases from
        one storm are genuinely correlated, so leaving them adjacent hands the
        candidate an ordering over basin, storm number, season, and time — four things
        the protocol says are not exposed.

        The permutation is seeded and recorded so scoring stays reproducible. Labels
        are permuted with the features here on the evaluator side; only the features
        cross the boundary.
        """
        features, labels, _ = self.matrices("validation")
        rng = np.random.default_rng(config.VALIDATION_SHUFFLE_SEED)
        order = rng.permutation(len(labels))
        return features[order], labels[order]

    # ------------------------------------------------------------ scoring

    def score_candidate(
        self,
        candidate_path: Path,
        timeout_seconds: int = 600,
        memory_limit_mb: int = 4096,
        isolation: str = "process",
    ) -> CandidateResult:
        """Fit and score one candidate behind the process or container boundary.

        `process` runs the candidate as a subprocess of the evaluator: a boundary against
        accidental leakage, not a sandbox, since the candidate can still read the host
        filesystem. `docker` runs it in the runner container with no network and only
        the label-free bundle mounted, which is the control the agent arm relies on.
        """
        fit_x, fit_y, _ = self.matrices("fit")
        val_x, val_y = self.shuffled_validation()

        rejection = static_check(candidate_path)
        if rejection is not None:
            return CandidateResult(
                status="rejected_static_check",
                score=None,
                wall_seconds=0.0,
                n_validation=len(val_y),
                detail={"reason": rejection},
            )

        started = time.time()
        with tempfile.TemporaryDirectory(prefix="tcri-candidate-") as workdir:
            work = Path(workdir)
            bundle = work / "data.npz"
            # Validation labels are deliberately absent from this bundle.
            np.savez(
                bundle,
                fit_x=fit_x,
                fit_y=fit_y,
                val_x=val_x,
                feature_names=np.array(self.features, dtype=object),
            )
            output = work / "predictions.npy"
            if isolation == "docker":
                failure = self._run_in_container(
                    candidate_path, bundle, output, timeout_seconds, memory_limit_mb, started, len(val_y)
                )
            elif isolation == "process":
                failure = self._run_in_process(
                    candidate_path, bundle, output, work, timeout_seconds, memory_limit_mb, started, len(val_y)
                )
            else:
                raise ValueError(f"unknown isolation {isolation!r}")
            if failure is not None:
                return failure
            wall = time.time() - started
            try:
                predictions = np.load(output, allow_pickle=False)
            except (ValueError, OSError, EOFError) as exc:
                return CandidateResult(
                    status="invalid_output",
                    score=None,
                    wall_seconds=wall,
                    n_validation=len(val_y),
                    detail={"reason": f"{type(exc).__name__}: {exc}"[:200]},
                )

        return self._score_predictions(predictions, val_y, wall)

    def predict(
        self,
        candidate_path: Path,
        fit_x: np.ndarray,
        fit_y: np.ndarray,
        target_x: np.ndarray,
        timeout_seconds: int = 600,
        memory_limit_mb: int = 4096,
        isolation: str = "process",
    ) -> tuple[np.ndarray | None, CandidateResult | None]:
        """Fit a candidate on the given rows and return its probabilities on `target_x`.

        The same static check, bundle, and process or container boundary as
        `score_candidate`. Used for final scoring and the floor simulation, which need
        case-level predictions on the evaluator side. Returns `(predictions, None)` or
        `(None, failure)`, predictions in the caller's row order.

        Target rows are permuted with the same fixed seed as `shuffled_validation`
        before they enter the bundle, and the predictions are un-permuted on return.
        Callers pass rows sorted by cyclone and time, and in that order a candidate can
        read a later case's intensity from the next row. On the validation partition
        this reproduces `score_candidate`'s row order exactly. The permutation removes
        row order as a case identifier; it does not hide which partition is being
        predicted, which a candidate could still infer from the feature values.
        """
        rejection = static_check(candidate_path)
        if rejection is not None:
            return None, CandidateResult(
                status="rejected_static_check", score=None, wall_seconds=0.0, detail={"reason": rejection}
            )
        started = time.time()
        n_target = len(target_x)
        order = np.random.default_rng(config.VALIDATION_SHUFFLE_SEED).permutation(n_target)
        with tempfile.TemporaryDirectory(prefix="tcri-candidate-") as workdir:
            work = Path(workdir)
            bundle = work / "data.npz"
            np.savez(bundle, fit_x=fit_x, fit_y=fit_y, val_x=target_x[order],
                     feature_names=np.array(self.features, dtype=object))
            output = work / "predictions.npy"
            if isolation == "docker":
                failure = self._run_in_container(
                    candidate_path, bundle, output, timeout_seconds, memory_limit_mb, started, n_target
                )
            elif isolation == "process":
                failure = self._run_in_process(
                    candidate_path, bundle, output, work, timeout_seconds, memory_limit_mb, started, n_target
                )
            else:
                raise ValueError(f"unknown isolation {isolation!r}")
            if failure is not None:
                return None, failure
            try:
                predictions = np.load(output, allow_pickle=False)
            except (ValueError, OSError, EOFError) as exc:
                return None, CandidateResult(
                    status="invalid_output", score=None, wall_seconds=time.time() - started,
                    detail={"reason": f"{type(exc).__name__}: {exc}"[:200]},
                )
        # Validity checks only; the dummy outcomes are never used as labels.
        check = self._score_predictions(predictions, np.zeros(n_target), time.time() - started)
        if check.status != "ok":
            return None, check
        restored = np.empty(n_target)
        restored[order] = predictions
        return restored, None

    @staticmethod
    def _run_in_process(
        candidate_path: Path, bundle: Path, output: Path, work: Path,
        timeout_seconds: int, memory_limit_mb: int, started: float, n_validation: int,
    ) -> CandidateResult | None:
        command = [
            sys.executable,
            "-m",
            "tcri.candidate_runner",
            str(candidate_path.resolve()),
            str(bundle),
            str(output),
            str(memory_limit_mb),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=work,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return CandidateResult(
                status="timeout", score=None, wall_seconds=time.time() - started, n_validation=n_validation
            )
        if completed.returncode != 0 or not output.exists():
            return CandidateResult(
                status="error",
                score=None,
                wall_seconds=time.time() - started,
                stderr_tail=completed.stderr[-2000:],
                n_validation=n_validation,
            )
        return None

    @staticmethod
    def _run_in_container(
        candidate_path: Path, bundle: Path, output: Path,
        timeout_seconds: int, memory_limit_mb: int, started: float, n_validation: int,
    ) -> CandidateResult | None:
        from tcri import sandbox

        outcome = sandbox.run_candidate(candidate_path, bundle, output, timeout_seconds, memory_limit_mb)
        if outcome.timed_out:
            return CandidateResult(
                status="timeout", score=None, wall_seconds=time.time() - started, n_validation=n_validation
            )
        if outcome.returncode != 0 or not output.exists():
            return CandidateResult(
                status="error",
                score=None,
                wall_seconds=time.time() - started,
                stderr_tail=outcome.stderr[-2000:],
                n_validation=n_validation,
            )
        return None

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
