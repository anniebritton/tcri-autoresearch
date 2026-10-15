"""Tests for final scoring: the lock, the score-once ledger, and the scored variants.

Everything here runs on a synthetic case table through a subclass of the real
`Evaluator`, so the unlock check, the audit record, and the candidate process boundary
are the production code paths. The unlock environment variable, the audit file, the
ledger, and HOME are all redirected into a temporary directory; no real locked data
exists in these tests and none is reachable from them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcri import config, final_scoring
from tcri.evaluator import Evaluator, LockedPartitionError

FIXTURES = Path(__file__).parent / "fixtures" / "final_scoring"
MEAN_CANDIDATE = FIXTURES / "mean_candidate.py"
BASELINE = config.REPO_ROOT / "candidates" / "baseline.py"


class SyntheticEvaluator(Evaluator):
    """The real evaluator over a synthetic case table."""

    def prepare(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        rows = []
        seasons = list(range(1990, 2011)) + [2016, 2017, 2021, 2022]
        for season in seasons:
            for storm in range(4):
                basin = "AL" if storm % 2 == 0 else "EP"
                physical_id = f"{basin}{storm + 1:02d}{season}"
                for step in range(5):
                    if season <= 2015:
                        # Fit labels: none before the modern era, all events from it.
                        delta = 40 if season >= config.MODERN_ERA_START else 0
                    else:
                        delta = int(rng.integers(-20, 50))
                    rows.append({
                        "physical_id": physical_id, "atcf_id": physical_id,
                        "init_iso": f"{season}-08-01T{6 * step:02d}:00:00Z", "season": season, "basin": basin,
                        "delta_vmax_kt": float(delta), "ri_label": float(delta >= config.RI_THRESHOLD_KT),
                        "f0": rng.normal(), "f1": rng.normal(), "f2": rng.normal(),
                    })
        frame = pd.DataFrame(rows)
        bounds = config.PARTITIONS
        frame["partition"] = None
        for name, (start, end) in bounds.items():
            frame.loc[frame["season"].between(start, end), "partition"] = name
        self._frame = frame
        self._features = ["f0", "f1", "f2"]
        return frame


@pytest.fixture
def sandboxed(tmp_path, monkeypatch):
    """Redirect HOME, the unlock audit, and the ledger into tmp_path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(config.UNLOCK_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "UNLOCK_AUDIT_PATH", tmp_path / ".tcri" / "unlock-audit.jsonl")
    monkeypatch.setattr(config, "FINAL_SCORING_LEDGER_PATH", tmp_path / ".tcri" / "ledger.jsonl")
    monkeypatch.setattr(config, "FINAL_SCORING_DIR", tmp_path / ".tcri" / "final-scoring")
    return tmp_path


def _unlocked(monkeypatch) -> SyntheticEvaluator:
    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: synthetic data only")
    evaluator = SyntheticEvaluator(allow_locked=True, unlock_reason="test")
    evaluator.prepare()
    return evaluator


def _candidates(tmp_path: Path) -> dict[str, Path]:
    selected = tmp_path / "selected.py"
    selected.write_text(MEAN_CANDIDATE.read_text())
    return {"baseline": BASELINE, "agent_run1": selected}


def test_validation_scoring_writes_all_thresholds_and_no_ledger(sandboxed):
    evaluator = SyntheticEvaluator()
    evaluator.prepare()
    record = final_scoring.score_final(evaluator, _candidates(sandboxed), "validation", n_resamples=100)
    assert set(record["results"]) == {"30kt", "25kt", "35kt"}
    assert record["failures"] == {}
    assert "vs_baseline" in record["results"]["30kt"]["agent_run1"]
    assert "vs_baseline" not in record["results"]["30kt"]["baseline"]
    out = config.FINAL_SCORING_DIR / "validation-full.json"
    assert json.loads(out.read_text())["partition"] == "validation"
    assert not config.FINAL_SCORING_LEDGER_PATH.exists()
    # Sensitivity labels nest: 25 kt events include 30 kt events, which include 35 kt events.
    data = np.load(config.FINAL_SCORING_DIR / "validation-full.npz")
    assert np.all(data["labels_25kt"] >= data["labels_30kt"]) and np.all(data["labels_30kt"] >= data["labels_35kt"])


def test_locked_partition_is_refused_without_the_unlock(sandboxed):
    evaluator = SyntheticEvaluator()
    evaluator.prepare()
    for partition in sorted(config.LOCKED_PARTITIONS):
        with pytest.raises(LockedPartitionError):
            final_scoring.score_final(evaluator, _candidates(sandboxed), partition, n_resamples=10)
    assert not config.FINAL_SCORING_LEDGER_PATH.exists()
    assert not config.FINAL_SCORING_DIR.exists()


def test_locked_partition_needs_the_environment_variable_at_scoring_time(sandboxed, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    monkeypatch.delenv(config.UNLOCK_ENV_VAR)
    with pytest.raises(LockedPartitionError):
        final_scoring.score_final(evaluator, _candidates(sandboxed), "locked_test", n_resamples=10)


def test_locked_partition_is_scored_once_per_candidate(sandboxed, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    assert config.UNLOCK_AUDIT_PATH.exists(), "the unlock left no audit record"
    candidates = _candidates(sandboxed)
    final_scoring.score_final(evaluator, candidates, "locked_test", n_resamples=50)
    ledger = [json.loads(line) for line in config.FINAL_SCORING_LEDGER_PATH.read_text().splitlines()]
    assert sum(r["event"] == "final_scoring_started" for r in ledger) == 2
    assert ledger[-1]["event"] == "final_scoring_completed"

    with pytest.raises(final_scoring.AlreadyScoredError):
        final_scoring.score_final(evaluator, candidates, "locked_test", n_resamples=50)
    # A rename does not reset the count: the key is the file's content.
    renamed = {"baseline": BASELINE, "other_name": candidates["agent_run1"]}
    with pytest.raises(final_scoring.AlreadyScoredError):
        final_scoring.score_final(evaluator, renamed, "locked_test", n_resamples=50)
    # The refusal happens before anything new is written to the ledger.
    assert len(config.FINAL_SCORING_LEDGER_PATH.read_text().splitlines()) == len(ledger)


def test_ledger_entry_is_written_before_predictions(sandboxed, monkeypatch):
    """A crash mid-scoring still consumes the one scoring."""
    evaluator = _unlocked(monkeypatch)

    def crash(*args, **kwargs):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(evaluator, "predict", crash)
    with pytest.raises(RuntimeError):
        final_scoring.score_final(evaluator, _candidates(sandboxed), "locked_test", n_resamples=10)
    fresh = _unlocked(monkeypatch)
    with pytest.raises(final_scoring.AlreadyScoredError):
        final_scoring.score_final(fresh, _candidates(sandboxed), "locked_test", n_resamples=10)


def test_modern_era_refit_uses_only_modern_fit_seasons(sandboxed):
    evaluator = SyntheticEvaluator()
    evaluator.prepare()
    candidates = {"baseline": BASELINE, "mean": MEAN_CANDIDATE}
    final_scoring.score_final(evaluator, candidates, "validation", fit_variant="modern", n_resamples=10)
    final_scoring.score_final(evaluator, candidates, "validation", fit_variant="full", n_resamples=10)
    modern = np.load(config.FINAL_SCORING_DIR / "validation-modern.npz")["pred_mean"]
    full = np.load(config.FINAL_SCORING_DIR / "validation-full.npz")["pred_mean"]
    # Synthetic fit labels are 1 from MODERN_ERA_START and 0 before it.
    assert np.allclose(modern, 1.0)
    fit_seasons = np.arange(1990, 2011)
    assert np.allclose(full, np.mean(fit_seasons >= config.MODERN_ERA_START))


def test_modern_and_full_fits_carry_separate_ledger_keys(sandboxed, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    candidates = _candidates(sandboxed)
    final_scoring.score_final(evaluator, candidates, "locked_test", fit_variant="full", n_resamples=10)
    final_scoring.score_final(evaluator, candidates, "locked_test", fit_variant="modern", n_resamples=10)
    with pytest.raises(final_scoring.AlreadyScoredError):
        final_scoring.score_final(evaluator, candidates, "locked_test", fit_variant="modern", n_resamples=10)


def test_baseline_is_required(sandboxed):
    evaluator = SyntheticEvaluator()
    evaluator.prepare()
    with pytest.raises(ValueError, match="baseline"):
        final_scoring.score_final(evaluator, {"x": MEAN_CANDIDATE}, "validation")


def test_primary_estimand_combines_validation_and_locked_runs(sandboxed, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    candidates = _candidates(sandboxed)
    final_scoring.score_final(evaluator, candidates, "validation", n_resamples=10)
    final_scoring.score_final(evaluator, candidates, "locked_test", n_resamples=10)
    result = final_scoring.primary_estimand(
        config.FINAL_SCORING_DIR / "validation-full.npz", config.FINAL_SCORING_DIR / "locked_test-full.npz",
        n_resamples=100,
    )
    pooled = result["estimand"]["agent_run1"]["pooled"]
    assert pooled["estimand"] == pytest.approx(pooled["locked_difference"] - pooled["validation_difference"])
    assert {"AL", "EP"} <= set(result["estimand"]["agent_run1"])

    other = sandboxed / "other"
    altered = sandboxed / "altered.py"
    altered.write_text(MEAN_CANDIDATE.read_text() + "\n# altered\n")
    final_scoring.score_final(evaluator, {"baseline": BASELINE, "agent_run1": altered}, "validation",
                              n_resamples=10, out_dir=other)
    with pytest.raises(ValueError, match="different candidate files"):
        final_scoring.primary_estimand(other / "validation-full.npz", config.FINAL_SCORING_DIR / "locked_test-full.npz")


def test_floor_simulation_folds_read_only_the_fit_partition_and_hold_out_the_reference(sandboxed):
    from tcri import floor_simulation

    evaluator = SyntheticEvaluator()
    evaluator.prepare()
    requested = []
    original = evaluator.matrices
    evaluator.matrices = lambda partition: requested.append(partition) or original(partition)
    oos = floor_simulation.out_of_sample(evaluator, MEAN_CANDIDATE, workers=2)
    assert set(requested) == {"fit"}
    fit_seasons = np.arange(1990, 2011)
    for season in (1990, 2005):
        held = oos["seasons"] == season
        others = fit_seasons[fit_seasons != season]
        expected = np.mean(others >= config.MODERN_ERA_START)
        # Both the refitted candidate and the fold reference exclude the held-out season.
        assert np.allclose(oos["reference"][held], expected)
        assert np.allclose(oos["candidate"][held], expected)
