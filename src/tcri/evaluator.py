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
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tcri import allowlist, cases, config, dataset, identity


class LockedPartitionError(RuntimeError):
    """Raised when code attempts to materialize a locked partition without an unlock."""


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


def brier_score(probabilities: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probabilities - outcomes) ** 2))


class Evaluator:
    """Builds partitions and scores candidates."""

    def __init__(self, allow_locked: bool = False, unlock_reason: str | None = None) -> None:
        if allow_locked and not unlock_reason:
            raise ValueError("unlocking a locked partition requires a recorded reason")
        self.allow_locked = allow_locked
        self.unlock_reason = unlock_reason
        self._frame: pd.DataFrame | None = None
        self._features: list[str] | None = None
        self.build_report: dict = {}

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

        eligibility = cases.apply_eligibility(frame)
        frame = cases.add_derived_fields(eligibility.frame)
        frame["partition"] = cases.assign_partition(frame["season"])
        frame = frame[frame["partition"].notna()]
        cases.assert_partition_integrity(frame)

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
            "partition_event_rate": frame.groupby("partition")["ri_label"].mean().round(4).to_dict(),
            "partition_cyclones": frame.groupby("partition")["physical_id"].nunique().to_dict(),
        }
        return frame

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
        subset = self.frame[self.frame["partition"] == partition]
        features = subset[self.features].to_numpy(dtype=np.float64)
        labels = subset["ri_label"].to_numpy(dtype=np.float64)
        meta = subset[["physical_id", "atcf_id", "init_iso", "season", "basin"]].reset_index(drop=True)
        return features, labels, meta

    # ------------------------------------------------------------ scoring

    def score_candidate(
        self,
        candidate_path: Path,
        timeout_seconds: int = 600,
        memory_limit_mb: int = 4096,
    ) -> CandidateResult:
        """Fit and score one candidate behind the process boundary."""
        fit_x, fit_y, _ = self.matrices("fit")
        val_x, val_y, _ = self.matrices("validation")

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
                    status="timeout",
                    score=None,
                    wall_seconds=time.time() - started,
                    n_validation=len(val_y),
                )

            wall = time.time() - started
            if completed.returncode != 0 or not output.exists():
                return CandidateResult(
                    status="error",
                    score=None,
                    wall_seconds=wall,
                    stderr_tail=completed.stderr[-2000:],
                    n_validation=len(val_y),
                )
            predictions = np.load(output)

        return self._score_predictions(predictions, val_y, wall)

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
        rates = self.base_rate_reference()
        subset = self.frame[self.frame["partition"] == partition]
        predictions = subset["basin"].map(lambda basin: rates.get(basin, rates["_all"])).to_numpy()
        outcomes = subset["ri_label"].to_numpy(dtype=float)
        return round(brier_score(predictions, outcomes), config.SCORE_DECIMALS)

    def save_report(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.build_report, indent=2, default=str) + "\n")
