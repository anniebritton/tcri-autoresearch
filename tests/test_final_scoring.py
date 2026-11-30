"""Tests for final scoring: the lock, the score-once ledger, and the scored variants.

Everything here runs on a synthetic case table through a subclass of the real
`Evaluator`, so the unlock check, the audit record, and the candidate process boundary
are the production code paths. `conftest.py` redirects the unlock audit, and with it
the ledger and output directory, into a temporary directory for every test; no real
locked data exists in these tests and none is reachable from them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcri import agent_loop, analysis, cli, config, final_scoring, shipsrii
from tcri.evaluator import Evaluator, LockedPartitionError

FIXTURES = Path(__file__).parent / "fixtures" / "final_scoring"
MEAN_CANDIDATE = FIXTURES / "mean_candidate.py"
LOOKAHEAD_CANDIDATE = FIXTURES / "lookahead_candidate.py"
FAILING_CANDIDATE = FIXTURES / "failing_candidate.py"
ZIP_OUTPUT_CANDIDATE = FIXTURES / "zip_output_candidate.py"
BASELINE = config.REPO_ROOT / "candidates" / "baseline.py"


class SyntheticEvaluator(Evaluator):
    """The real evaluator over a synthetic case table.

    Fit labels are 0 before `MODERN_ERA_START` and 1 from it. Outside the fitting
    partition, labels are random and feature `SYN0_h+000` of each case carries the previous
    case's label within the cyclone, so a candidate reading the next row in cyclone
    order would know the answer.
    """

    def prepare(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        rows = []
        for season in list(range(1990, 2011)) + [2016, 2017, 2021, 2022]:
            for storm in range(4):
                basin = "AL" if storm % 2 == 0 else "EP"
                physical_id = f"{basin}{storm + 1:02d}{season}"
                previous = float(rng.random() < 0.5)
                for step in range(5):
                    if season <= 2015:
                        delta = 40 if season >= config.MODERN_ERA_START else 0
                    else:
                        delta = int(rng.integers(-20, 50))
                    label = float(delta >= config.RI_THRESHOLD_KT)
                    rows.append({
                        "physical_id": physical_id, "atcf_id": physical_id,
                        "init_iso": f"{season}-08-01T{6 * step:02d}:00:00Z", "season": season, "basin": basin,
                        "delta_vmax_kt": float(delta), "ri_label": label,
                        "SYN0_h+000": previous, "SYN1_h+000": rng.normal(), "SYN2_h+000": rng.normal(),
                    })
                    previous = label
        frame = pd.DataFrame(rows)
        frame["partition"] = None
        for name, (start, end) in config.PARTITIONS.items():
            frame.loc[frame["season"].between(start, end), "partition"] = name
        self._frame = frame
        self._features = ["SYN0_h+000", "SYN1_h+000", "SYN2_h+000"]
        if self.null_replicate is not None:
            self._apply_null_labels()
        return self._frame

    @classmethod
    def check_sources(cls, partition: str) -> None:
        # The synthetic table needs no derived file; the 2026 builds are checked for real.
        if partition in config.REALTIME_PARTITIONS:
            super().check_sources(partition)


@pytest.fixture(autouse=True)
def process_isolation(monkeypatch):
    """The production code, minus containers: tests score in subprocesses."""
    monkeypatch.setattr(final_scoring, "ISOLATION", "process")


@pytest.fixture(autouse=True)
def synthetic_shipsrii(tmp_path, monkeypatch):
    """A matched SHIPS-RII table for the synthetic cases, in the real table's columns.

    Every fifth case has no usable probability, and storm AL01 of 2016 is matched to an
    eastern-Pacific file, as Bonnie 2022 and Otto 2016 are in the archive.
    """
    frame = SyntheticEvaluator().prepare()
    cases = frame[frame["partition"].isin(["validation", "locked_test"])].reset_index(drop=True)
    usable = cases.index % 5 != 0
    table = cases[["atcf_id", "physical_id", "basin", "season", "init_iso", "partition"]].assign(
        stem=cases["atcf_id"] + cases["init_iso"],
        status=np.where(usable, "ok", "missing_probability"),
        rii_30_24=np.where(usable, 0.2, np.nan),
        file_basin=np.where(cases["atcf_id"] == "AL012016", "EP", cases["basin"]),
        match_method=np.where(cases["atcf_id"] == "AL012016", "physical_id", "atcf_id"),
    )
    path = tmp_path / "shipsrii_matched.parquet"
    table.to_parquet(path, index=False)
    monkeypatch.setattr(shipsrii, "MATCHED_TABLE", path)
    return table


def _open() -> SyntheticEvaluator:
    evaluator = SyntheticEvaluator()
    evaluator.prepare()
    return evaluator


def _unlocked(monkeypatch) -> SyntheticEvaluator:
    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: synthetic data only")
    evaluator = SyntheticEvaluator(allow_locked=True, unlock_reason="test")
    evaluator.prepare()
    return evaluator


def _candidates(tmp_path: Path, name: str = "agent_run1", body: str | None = None) -> dict[str, Path]:
    selected = tmp_path / f"{name}.py"
    selected.write_text(body if body is not None else MEAN_CANDIDATE.read_text())
    return {"baseline": BASELINE, name: selected}


def _score(evaluator, candidates, partition, **kwargs):
    kwargs.setdefault("n_resamples", 20)
    return final_scoring.score_final(evaluator, candidates, partition, **kwargs)


def _ledger() -> list[dict]:
    path = final_scoring.ledger_path()
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ------------------------------------------------------------- open partitions


def test_validation_scoring_writes_all_thresholds_metadata_and_no_ledger(tmp_path):
    record = _score(_open(), _candidates(tmp_path), "validation")
    assert set(record["results"]) == {"30kt", "25kt", "35kt"}
    assert record["failures"] == {}
    assert "vs_baseline" in record["results"]["30kt"]["agent_run1"]
    assert "vs_baseline" not in record["results"]["30kt"]["baseline"]
    data = np.load(record["output"] + ".npz")
    assert (str(data["partition"]), str(data["fit_variant"]), str(data["label_set"])) == ("validation", "full", "real")
    assert str(data["scored_utc"]) == record["scored_utc"]
    assert json.loads(Path(record["output"] + ".json").read_text())["partition"] == "validation"
    assert not final_scoring.ledger_path().exists()
    assert np.all(data["labels_25kt"] >= data["labels_30kt"]) and np.all(data["labels_30kt"] >= data["labels_35kt"])


def test_predict_batches_rows_so_order_carries_no_lookahead():
    """predict receives rows in batches whose order carries no lookahead within a cyclone."""
    evaluator = _open()
    fit_x, fit_y, _ = evaluator.matrices("fit")
    target_x, y, meta = evaluator.matrices("validation")
    module = {}
    exec(LOOKAHEAD_CANDIDATE.read_text(), module)
    in_order = analysis.brier(module["predict"](module["fit"](fit_x, fit_y, None), target_x, None), y)

    p, failure = evaluator.predict(LOOKAHEAD_CANDIDATE, fit_x, fit_y, target_x, meta["physical_id"].to_numpy())
    assert failure is None
    through_predict = analysis.brier(p, y)
    scored = evaluator.score_candidate(LOOKAHEAD_CANDIDATE)
    # The exploit works on ordered rows, and predict gives exactly the batched score.
    assert in_order < 0.2 < through_predict
    assert through_predict == pytest.approx(float(np.mean(scored.case_losses)))


def test_modern_era_refit_uses_only_modern_fit_seasons():
    evaluator = _open()
    candidates = {"baseline": BASELINE, "mean": MEAN_CANDIDATE}
    modern = np.load(_score(evaluator, candidates, "validation", fit_variant="modern")["output"] + ".npz")
    full = np.load(_score(evaluator, candidates, "validation", fit_variant="full")["output"] + ".npz")
    assert np.allclose(modern["pred_mean"], 1.0)
    assert np.allclose(full["pred_mean"], np.mean(np.arange(1990, 2011) >= config.MODERN_ERA_START))


def test_baseline_is_required():
    with pytest.raises(ValueError, match="baseline"):
        final_scoring.score_final(_open(), {"x": MEAN_CANDIDATE}, "validation")


# ------------------------------------------------------------------ the lock


def test_locked_partition_is_refused_without_the_unlock(tmp_path):
    evaluator = _open()
    for partition in sorted(config.LOCKED_PARTITIONS):
        with pytest.raises(LockedPartitionError):
            _score(evaluator, _candidates(tmp_path), partition)
    assert not final_scoring.ledger_path().exists()
    assert not final_scoring.default_out_dir().exists()


def test_locked_partition_needs_the_environment_variable_at_scoring_time(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    monkeypatch.delenv(config.UNLOCK_ENV_VAR)
    with pytest.raises(LockedPartitionError):
        _score(evaluator, _candidates(tmp_path), "locked_test")


def test_locked_output_inside_the_repository_is_refused(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    with pytest.raises(LockedPartitionError, match="inside the repository"):
        _score(evaluator, _candidates(tmp_path), "locked_test", out_dir=config.REPO_ROOT / "runs" / "x")
    # The refusal accounts for its own unlock and consumes no candidate.
    assert [(r["event"], r["unlock_utc"]) for r in _ledger()] == [("final_scoring_refused", evaluator.unlock_utc)]
    assert final_scoring.unaccounted_unlocks() == []


def test_every_partition_is_scored_in_the_runner_container_only(tmp_path, monkeypatch):
    """Validation included, so both halves of the estimand share one boundary."""
    evaluator = _unlocked(monkeypatch)
    seen, checked = [], []

    def fake_predict(path, fit_x, fit_y, target_x, groups, isolation):
        seen.append(isolation)
        return np.full(len(target_x), 0.1), None

    from tcri import sandbox

    monkeypatch.setattr(final_scoring, "ISOLATION", "docker")
    monkeypatch.setattr(evaluator, "predict", fake_predict)
    monkeypatch.setattr(sandbox, "require_current_runner", lambda: checked.append(True))
    for partition in ("validation", "locked_test"):
        record = final_scoring.score_final(evaluator, _candidates(tmp_path), partition, n_resamples=10)
        assert record["isolation"] == "docker"
        assert str(np.load(record["output"] + ".npz")["isolation"]) == "docker"
    assert set(seen) == {"docker"} and len(checked) == 2
    assert "isolation" not in {action.dest for action in _subparser("score-final")._actions}
    for command in ("agent-loop", "scripted-search"):
        assert "isolation" not in {action.dest for action in _subparser(command)._actions}


def _subparser(command: str):
    parser = cli.build_parser()
    return parser._subparsers._group_actions[0].choices[command]


# ---------------------------------------------------------------- the ledger


def test_locked_partition_is_scored_once_per_candidate(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    assert config.UNLOCK_AUDIT_PATH.exists(), "the unlock left no audit record"
    candidates = _candidates(tmp_path)
    _score(evaluator, candidates, "locked_test")
    ledger = _ledger()
    assert sum(r["event"] == "final_scoring_started" for r in ledger) == 2
    assert ledger[-1]["event"] == "final_scoring_completed"

    with pytest.raises(final_scoring.AlreadyScoredError):
        _score(evaluator, candidates, "locked_test")
    # Neither a rename nor a whitespace-and-comment edit makes a new candidate.
    source = MEAN_CANDIDATE.read_text()
    edited = source.replace("import numpy as np", "import numpy as np  # edited\n\n") + "\n# trailing comment\n"
    for name, body in (("renamed", source), ("edited", edited)):
        with pytest.raises(final_scoring.AlreadyScoredError):
            _score(evaluator, _candidates(tmp_path, name, body), "locked_test")
    assert _ledger() == ledger, "a refusal wrote to the ledger"


def test_a_crash_consumes_only_the_candidate_being_scored(tmp_path, monkeypatch):
    """Each key is written immediately before that candidate's scoring and always closed."""
    evaluator = _unlocked(monkeypatch)
    original = evaluator.predict

    def crash_on_second(path, *args, **kwargs):
        if Path(path).name == "second.py":
            raise RuntimeError("simulated crash")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(evaluator, "predict", crash_on_second)
    candidates = {**_candidates(tmp_path, "second"), "third": _candidates(tmp_path, "third", LOOKAHEAD_CANDIDATE.read_text())["third"]}
    with pytest.raises(RuntimeError):
        _score(evaluator, candidates, "locked_test")
    events = [(r["event"], r.get("candidate")) for r in _ledger()]
    assert ("final_scoring_scored", "baseline") in events
    assert events.index(("final_scoring_started", "second")) < events.index(("final_scoring_failed", "second"))
    assert not any(name == "third" for _, name in events), "a crash consumed a candidate it never reached"
    assert events[-1][0] == "final_scoring_aborted"
    with pytest.raises(final_scoring.AlreadyScoredError, match="second"):
        _score(_unlocked(monkeypatch), _candidates(tmp_path, "second"), "locked_test")
    record = _score(_unlocked(monkeypatch), {"baseline": BASELINE, "third": candidates["third"]}, "locked_test")
    assert record["failures"] == {} and record["candidates"]["baseline"]["baseline_reused"]


def test_a_partition_read_that_fails_after_the_unlock_consumes_nothing(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    original = evaluator.matrices

    def unreadable(partition):
        if partition == "locked_test":
            raise FileNotFoundError("locked table missing")
        return original(partition)

    monkeypatch.setattr(evaluator, "matrices", unreadable)
    with pytest.raises(FileNotFoundError):
        _score(evaluator, _candidates(tmp_path), "locked_test")
    assert [r["event"] for r in _ledger()] == ["final_scoring_refused"]
    assert final_scoring.unaccounted_unlocks() == []
    monkeypatch.setattr(evaluator, "matrices", original)
    assert _score(_unlocked(monkeypatch), _candidates(tmp_path), "locked_test")["failures"] == {}


def test_a_zip_prediction_file_is_one_candidates_recorded_failure(tmp_path, monkeypatch):
    """A malformed prediction file fails that candidate only and does not consume the others."""
    from tcri import evaluator as evaluator_module

    # The fixture uses `atexit` and a writer, which the static check rejects; the
    # evaluator must still fail it cleanly if a candidate got past the check.
    monkeypatch.setattr(evaluator_module, "static_check", lambda path: None)
    evaluator = _unlocked(monkeypatch)
    candidates = {"baseline": BASELINE, "good": MEAN_CANDIDATE, "crash": ZIP_OUTPUT_CANDIDATE}
    record = _score(evaluator, candidates, "locked_test")
    assert set(record["failures"]) == {"crash"}
    assert record["failures"]["crash"]["status"] == "invalid_output"
    assert "NpzFile" in record["failures"]["crash"]["detail"]["reason"]
    closing = {r["candidate"]: r["event"] for r in _ledger() if r["event"] in ("final_scoring_scored", "final_scoring_failed")}
    assert closing == {"baseline": "final_scoring_scored", "good": "final_scoring_scored", "crash": "final_scoring_failed"}
    assert _ledger()[-1]["event"] == "final_scoring_completed"


def test_missing_ledger_is_refused_after_earlier_unlocks(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    _score(evaluator, _candidates(tmp_path), "locked_test")
    final_scoring.ledger_path().unlink()
    fresh = _unlocked(monkeypatch)
    with pytest.raises(final_scoring.LedgerError, match="missing"):
        _score(fresh, _candidates(tmp_path, "another"), "locked_test")


def test_existing_locked_output_is_never_overwritten(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    monkeypatch.setattr(final_scoring, "_stamp", lambda: "FIXED")
    _score(evaluator, _candidates(tmp_path, "first"), "locked_test")
    before = _ledger()
    with pytest.raises(FileExistsError):
        _score(evaluator, {"baseline": BASELINE, "second": _candidates(tmp_path, "second", "import numpy as np\n"
               "def fit(a, b, c):\n    return 0.2\n\n\ndef predict(m, x, n):\n    return np.full(len(x), m)\n")["second"]}, "locked_test")
    assert _ledger() == before


def test_modern_and_full_fits_carry_separate_ledger_keys(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    candidates = _candidates(tmp_path)
    _score(evaluator, candidates, "locked_test", fit_variant="full")
    _score(evaluator, candidates, "locked_test", fit_variant="modern")
    # The baseline cannot fit the modern era's one-class labels, so the second modern
    # session is refused for the failed baseline before it reaches the repeat check.
    with pytest.raises((final_scoring.AlreadyScoredError, final_scoring.LedgerError)):
        _score(evaluator, candidates, "locked_test", fit_variant="modern")
    started = {(r["candidate"], r["fit_variant"]) for r in _ledger() if r["event"] == "final_scoring_started"}
    assert {("baseline", "full"), ("agent_run1", "full"), ("baseline", "modern")} <= started


def test_baseline_is_scored_once_and_reused_by_later_arms(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    first = _score(evaluator, _candidates(tmp_path, "agent_run1"), "locked_test")
    second = _score(evaluator, _candidates(tmp_path, "scripted", LOOKAHEAD_CANDIDATE.read_text()), "locked_test")
    assert not first["candidates"]["baseline"]["baseline_reused"]
    assert second["candidates"]["baseline"]["baseline_reused"]
    a, b = np.load(first["output"] + ".npz"), np.load(second["output"] + ".npz")
    assert np.array_equal(a["pred_baseline"], b["pred_baseline"])
    baseline_starts = [r for r in _ledger() if r["event"] == "final_scoring_started" and r["candidate"] == "baseline"]
    assert len(baseline_starts) == 1


def test_cli_refuses_a_repeat_before_unlocking(tmp_path, monkeypatch):
    """A refused repeat must leave no unlock record behind."""
    evaluator = _unlocked(monkeypatch)
    candidates = _candidates(tmp_path)
    _score(evaluator, candidates, "locked_test")
    audit_before = config.UNLOCK_AUDIT_PATH.read_text()
    monkeypatch.setattr(cli, "Evaluator", SyntheticEvaluator)
    args = argparse.Namespace(
        baseline=str(BASELINE), candidate=[f"agent_run1={candidates['agent_run1']}"], partition="locked_test",
        fit_variant="full", unlock_reason="repeat", out_dir=None, null_replicate=None,
    )
    with pytest.raises(final_scoring.AlreadyScoredError):
        cli.cmd_score_final(args)
    assert config.UNLOCK_AUDIT_PATH.read_text() == audit_before


# ------------------------------------------------- refit against the Ladder's losses


def _run_dir_with_ladder_best(tmp_path: Path, evaluator, index: int = 7) -> tuple[Path, np.ndarray]:
    """A run directory as a search leaves it: the kept candidate and the Ladder's stored losses."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    candidate = run_dir / f"candidate_{index:04d}.py"
    candidate.write_text(MEAN_CANDIDATE.read_text())
    scored = evaluator.score_candidate(candidate, isolation="process")
    agent_loop.save_ladder_best(run_dir, index, scored.case_losses)
    return candidate, scored.case_losses


def test_validation_scoring_records_whether_a_refit_reproduces_the_ladder_losses(tmp_path):
    evaluator = _open()
    candidate, losses = _run_dir_with_ladder_best(tmp_path, evaluator)
    candidates = {"baseline": BASELINE, "run1": candidate}

    check = _score(evaluator, candidates, "validation")["ladder_reproduction"]["run1"]
    assert check["reproduces"] is True
    assert check["max_abs_difference"] == 0.0
    assert check["stored_losses"] == str(candidate.parent / "ladder_best_0007.npy")

    # Stored losses that the refit does not match in one case are flagged, with the size of the difference.
    tampered = losses.copy()
    tampered[3] += 0.01
    agent_loop.save_ladder_best(candidate.parent, 7, tampered)
    record = _score(evaluator, candidates, "validation")
    assert record["ladder_reproduction"]["run1"]["reproduces"] is False
    assert record["ladder_reproduction"]["run1"]["max_abs_difference"] == pytest.approx(0.01)
    # A file outside a run directory, like the baseline, has no stored losses to check against.
    assert "baseline" not in record["ladder_reproduction"]


def test_primary_estimand_reports_whether_validation_scoring_reproduced_the_ladder(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    candidate, losses = _run_dir_with_ladder_best(tmp_path, evaluator)
    agent_loop.save_ladder_best(candidate.parent, 7, losses + 0.01)
    outside = tmp_path / "outside.py"
    outside.write_text(MEAN_CANDIDATE.read_text() + "\nX = 1\n")
    candidates = {"baseline": BASELINE, "run1": candidate, "outside": outside}
    val = Path(_score(evaluator, candidates, "validation")["output"] + ".npz")
    locked_record = _score(evaluator, candidates, "locked_test")
    # The Ladder's losses are validation losses; the locked test has nothing to compare them with.
    assert locked_record["ladder_reproduction"] == {}
    locked = Path(locked_record["output"] + ".npz")

    result = final_scoring.primary_estimand(val, locked, n_resamples=20)
    assert result["estimand"]["run1"]["reproduces_ladder"] is False
    assert result["estimand"]["outside"]["reproduces_ladder"] is None


# ------------------------------------------------------------ primary estimand


def _pair(tmp_path, monkeypatch, candidates):
    evaluator = _unlocked(monkeypatch)
    val = _score(evaluator, candidates, "validation")["output"] + ".npz"
    locked = _score(evaluator, candidates, "locked_test")["output"] + ".npz"
    return evaluator, Path(val), Path(locked)


def test_primary_estimand_combines_validation_and_locked_runs(tmp_path, monkeypatch):
    _, val, locked = _pair(tmp_path, monkeypatch, _candidates(tmp_path))
    result = final_scoring.primary_estimand(val, locked, n_resamples=50)
    pooled = result["estimand"]["agent_run1"]["pooled"]
    assert pooled["estimand"] == pytest.approx(pooled["locked_difference"] - pooled["validation_difference"])
    assert {"AL", "EP"} <= set(result["estimand"]["agent_run1"])
    influence = result["estimand"]["agent_run1"]["leave_one_cyclone_out"]
    assert influence["estimand"] == pytest.approx(pooled["estimand"])
    assert influence["min"] <= influence["most_influential"]["estimand_without"] <= influence["max"]


def test_primary_estimand_refuses_inputs_that_do_not_define_it(tmp_path, monkeypatch):
    evaluator, val, locked = _pair(tmp_path, monkeypatch, _candidates(tmp_path))
    with pytest.raises(ValueError, match="validation then locked_test"):
        final_scoring.primary_estimand(locked, val)
    with pytest.raises(ValueError, match="same file"):
        final_scoring.primary_estimand(val, val)
    modern_val = Path(_score(evaluator, _candidates(tmp_path), "validation", fit_variant="modern")["output"] + ".npz")
    with pytest.raises(ValueError, match="fit_variant"):
        final_scoring.primary_estimand(modern_val, locked)
    other = Path(_score(evaluator, _candidates(tmp_path, "agent_run1", MEAN_CANDIDATE.read_text() + "\nX = 1\n"),
                        "validation")["output"] + ".npz")
    with pytest.raises(ValueError, match="different candidate files"):
        final_scoring.primary_estimand(other, locked)


def test_primary_estimand_reports_a_failed_candidate(tmp_path, monkeypatch):
    candidates = {"baseline": BASELINE, "good": MEAN_CANDIDATE, "broken": FAILING_CANDIDATE}
    _, val, locked = _pair(tmp_path, monkeypatch, candidates)
    result = final_scoring.primary_estimand(val, locked, n_resamples=20)
    assert result["estimand"]["broken"] == {"status": "failed", "failed_in": ["validation", "locked_test"]}
    assert "pooled" in result["estimand"]["good"]


# ------------------------------------------------------------ floor simulation


def test_floor_simulation_folds_read_only_the_fit_partition_and_hold_out_the_reference():
    from tcri import floor_simulation

    evaluator = _open()
    requested = []
    original = evaluator.matrices
    evaluator.matrices = lambda partition: requested.append(partition) or original(partition)
    oos = floor_simulation.out_of_sample(evaluator, MEAN_CANDIDATE, workers=2)
    assert set(requested) == {"fit"}
    fit_seasons = np.arange(1990, 2011)
    for season in (1990, 2005):
        held = oos["seasons"] == season
        expected = np.mean(fit_seasons[fit_seasons != season] >= config.MODERN_ERA_START)
        assert np.allclose(oos["reference"][held], expected)
        assert np.allclose(oos["candidate"][held], expected)


# ------------------------------------------------------- audit reconciliation


def _cli_args(candidates: dict[str, Path], partition: str = "locked_test") -> argparse.Namespace:
    return argparse.Namespace(
        baseline=str(candidates["baseline"]),
        candidate=[f"{name}={path}" for name, path in candidates.items() if name != "baseline"],
        partition=partition, fit_variant="full", unlock_reason="synthetic", out_dir=None, null_replicate=None,
    )


def _stray_unlocks(*utcs: str) -> None:
    config.UNLOCK_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.UNLOCK_AUDIT_PATH.open("a") as handle:
        for utc in utcs:
            handle.write(json.dumps({"event": "locked_partition_unlock", "reason": "test", "utc": utc}) + "\n")


def _audit_lines() -> list[str]:
    return config.UNLOCK_AUDIT_PATH.read_text().splitlines()


def test_stray_unlocks_refuse_locked_scoring_until_each_is_reconciled(tmp_path, monkeypatch):
    """The two 2026-10-15 `test` entries, reproduced: scoring is refused before any new unlock."""
    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: synthetic data only")
    monkeypatch.setattr(cli, "Evaluator", SyntheticEvaluator)
    stray = ("2026-10-15T01:47:00Z", "2026-10-15T02:31:00Z")
    _stray_unlocks(*stray)
    args = _cli_args(_candidates(tmp_path))

    with pytest.raises(final_scoring.LedgerError, match="reconcile-audit"):
        cli.cmd_score_final(args)
    assert len(_audit_lines()) == 2, "a refused scoring unlocked anyway"

    cli.cmd_reconcile_audit(argparse.Namespace(entry_utc=stray[0], reason="test fixture, synthetic evaluator"))
    with pytest.raises(final_scoring.LedgerError, match=stray[1]):
        cli.cmd_score_final(args)
    cli.cmd_reconcile_audit(argparse.Namespace(entry_utc=stray[1], reason="test fixture, synthetic evaluator"))
    cli.cmd_score_final(args)
    assert final_scoring.unaccounted_unlocks() == []
    reconciled = [r for r in _ledger() if r["event"] == "audit_reconciled"]
    assert [r["audit_utc"] for r in reconciled] == list(stray)
    assert all(r["audit_reason"] == "test" for r in reconciled)


def test_reconciliation_names_one_existing_unaccounted_entry_and_needs_a_reason():
    _stray_unlocks("2026-10-15T01:47:00Z")
    with pytest.raises(final_scoring.LedgerError, match="no unlock"):
        final_scoring.reconcile_audit("2026-10-15T01:48:00Z", "typo")
    with pytest.raises(ValueError, match="reason"):
        final_scoring.reconcile_audit("2026-10-15T01:47:00Z", "  ")
    final_scoring.reconcile_audit("2026-10-15T01:47:00Z", "test fixture")
    with pytest.raises(final_scoring.LedgerError, match="already accounted"):
        final_scoring.reconcile_audit("2026-10-15T01:47:00Z", "again")
    assert config.UNLOCK_AUDIT_PATH.read_text().count("locked_partition_unlock") == 1, "the audit was edited"


def test_concurrent_first_runs_through_the_cli_all_score(tmp_path, monkeypatch):
    """Concurrent first runs all complete under the ledger lock, and the baseline is scored once."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: synthetic data only")
    monkeypatch.setattr(cli, "Evaluator", SyntheticEvaluator)
    runs = [_candidates(tmp_path, f"arm{i}", MEAN_CANDIDATE.read_text() + f"\nX = {i}\n") for i in range(3)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda c: cli.cmd_score_final(_cli_args(c)), runs))
    ledger = _ledger()
    assert sum(r["event"] == "final_scoring_completed" for r in ledger) == 3
    assert sum(r["event"] == "final_scoring_started" and r["candidate"] == "baseline" for r in ledger) == 1
    assert len(_audit_lines()) == 3 and final_scoring.unaccounted_unlocks() == []


def test_an_unlock_that_never_reached_scoring_must_be_reconciled(tmp_path, monkeypatch):
    _unlocked(monkeypatch)  # unlocks, then the session ends without scoring
    with pytest.raises(final_scoring.LedgerError, match="missing"):
        _score(_unlocked(monkeypatch), _candidates(tmp_path), "locked_test")


# ------------------------------------------------------ baseline-identical arms


def test_an_arm_identical_to_the_baseline_reuses_its_predictions(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    first = _score(evaluator, _candidates(tmp_path, "agent_run1"), "locked_test")
    source = BASELINE.read_text()
    arms = {"baseline": BASELINE, "null_arm": tmp_path / "null_arm.py", "scripted": tmp_path / "scripted.py"}
    arms["null_arm"].write_text(source)
    arms["scripted"].write_text(source.replace("import numpy as np", "import numpy as np  # copied") + "\n# end\n")
    second = _score(evaluator, arms, "locked_test")
    assert second["failures"] == {}
    assert second["candidates"]["null_arm"]["identical_to_baseline"]
    assert second["candidates"]["scripted"]["identical_to_baseline"]
    data = np.load(second["output"] + ".npz")
    assert np.array_equal(data["pred_null_arm"], np.load(first["output"] + ".npz")["pred_baseline"])
    assert np.array_equal(data["pred_scripted"], data["pred_baseline"])
    assert sum(r["event"] == "final_scoring_identical_to_baseline" for r in _ledger()) == 2


def test_an_arm_identical_to_the_baseline_has_an_estimand_of_exactly_zero(tmp_path, monkeypatch):
    copy = tmp_path / "null_arm.py"
    copy.write_text(BASELINE.read_text())
    _, val, locked = _pair(tmp_path, monkeypatch, {"baseline": BASELINE, "null_arm": copy})
    pooled = final_scoring.primary_estimand(val, locked, n_resamples=20)["estimand"]["null_arm"]["pooled"]
    assert pooled["estimand"] == 0.0


def test_a_failed_baseline_refuses_later_arms_with_a_clear_error(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    first = _score(evaluator, {"baseline": FAILING_CANDIDATE, "agent_run1": MEAN_CANDIDATE}, "locked_test")
    assert "baseline" in first["failures"]
    with pytest.raises(final_scoring.LedgerError, match="baseline failed"):
        _score(evaluator, {"baseline": FAILING_CANDIDATE, "scripted": LOOKAHEAD_CANDIDATE}, "locked_test")


def test_outputs_record_the_audit_and_ledger_they_were_written_under(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    record = _score(evaluator, _candidates(tmp_path), "locked_test")
    assert record["unlock_audit"] == str(config.UNLOCK_AUDIT_PATH)
    assert record["ledger"] == str(final_scoring.ledger_path())
    assert record["unlock_utc"] == evaluator.unlock_utc
    assert json.loads(_audit_lines()[-1])["utc"] == evaluator.unlock_utc


# ------------------------------------------------------------ readiness and 2026


def test_score_final_offers_both_2026_partitions():
    choices = next(a for a in _subparser("score-final")._actions if a.dest == "partition").choices
    assert {"validation", "locked_test", "full_season_2026", "prospective"} <= set(choices)


@pytest.mark.parametrize("partition", ["prospective", "full_season_2026"])
def test_a_2026_session_that_cannot_complete_is_refused_before_the_unlock(tmp_path, monkeypatch, partition):
    """A failed read after the unlock is recorded and does not use up the one locked scoring."""
    from tcri import realtime

    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: synthetic data only")
    monkeypatch.setattr(cli, "Evaluator", SyntheticEvaluator)
    monkeypatch.setattr(realtime, "BUILD_ROOT", tmp_path / "no-builds")
    with pytest.raises((ValueError, FileNotFoundError)):
        cli.cmd_score_final(_cli_args(_candidates(tmp_path), partition))
    assert not config.UNLOCK_AUDIT_PATH.exists(), "a refused session unlocked anyway"
    assert _ledger() == []


def test_null_labels_are_refused_on_2026_partitions():
    with pytest.raises(ValueError, match="historical"):
        final_scoring.check_ready(SyntheticEvaluator, "full_season_2026", null_replicate=0)
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.null_replicate, evaluator.locked_reads = None, 0
    evaluator.allow_locked, evaluator.null_replicate = True, 0
    with pytest.raises(ValueError, match="historical"):
        evaluator._partition_frame("full_season_2026")


# ------------------------------------------------------------- null finals


def test_a_null_run_is_scored_on_locked_null_labels_with_the_false_claim_rule(tmp_path, monkeypatch):
    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: synthetic data only")
    null = SyntheticEvaluator(allow_locked=True, unlock_reason="test", null_replicate=3)
    null.prepare()
    record = _score(null, _candidates(tmp_path), "locked_test", n_resamples=50)
    assert record["label_set"] == "null-3" and set(record["results"]) == {"30kt"}
    data = np.load(record["output"] + ".npz")
    _, null_y, _ = null.matrices("locked_test")
    assert np.array_equal(data["labels_30kt"], null_y)
    assert record["reference"] == null.base_rate_reference()
    for name in ("baseline", "agent_run1"):
        rule = record["results"]["30kt"][name]["null_false_claim"]
        assert rule["false_claim"] == (rule["upper"] < 0)
        expected = analysis.paired_difference(data[f"pred_{name}"], data["reference"], null_y, data["clusters"],
                                              n_resamples=50)
        assert rule["difference"] == pytest.approx(expected["difference"])
    # The null key is its own: the same candidates still score once on the real labels.
    real = _score(_unlocked(monkeypatch), _candidates(tmp_path), "locked_test")
    assert real["label_set"] == "real" and "null_false_claim" not in real["results"]["30kt"]["agent_run1"]
    null_again = SyntheticEvaluator(allow_locked=True, unlock_reason="test", null_replicate=3)
    null_again.prepare()
    with pytest.raises(final_scoring.AlreadyScoredError):
        _score(null_again, _candidates(tmp_path), "locked_test")


# -------------------------------------------- reconciliation and the estimand


def test_reconciliation_records_the_user_and_refuses_an_unlock_that_scored(tmp_path, monkeypatch):
    import getpass

    _stray_unlocks("2026-10-15T01:47:00Z", "2026-10-15T02:31:00Z")
    event = final_scoring.reconcile_audit("2026-10-15T01:47:00Z", "test fixture")
    assert event["user"] == getpass.getuser()
    final_scoring.default_out_dir().mkdir(parents=True, exist_ok=True)
    (final_scoring.default_out_dir() / "locked_test-full-real-X.json").write_text(
        json.dumps({"unlock_utc": "2026-10-15T02:31:00Z"}))
    with pytest.raises(final_scoring.LedgerError, match="it scored"):
        final_scoring.reconcile_audit("2026-10-15T02:31:00Z", "claims it scored nothing")


def test_primary_estimand_refuses_a_half_scored_outside_the_container(tmp_path, monkeypatch):
    _, val, locked = _pair(tmp_path, monkeypatch, _candidates(tmp_path))
    monkeypatch.setattr(final_scoring, "ISOLATION", "docker")
    with pytest.raises(ValueError, match="isolation"):
        final_scoring.primary_estimand(val, locked, n_resamples=20)


def test_reconciliation_checks_outputs_in_every_directory_the_ledger_names(tmp_path):
    """Every output directory is checked, not only the default."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _stray_unlocks("2026-10-15T03:00:00Z")
    (elsewhere / "locked_test-full-real-Y.json").write_text(json.dumps({"unlock_utc": "2026-10-15T03:00:00Z"}))
    final_scoring._append({"event": "final_scoring_started", "output": str(elsewhere / "locked_test-full-real-Y")})
    with pytest.raises(final_scoring.LedgerError, match="it scored"):
        final_scoring.reconcile_audit("2026-10-15T03:00:00Z", "claims it scored nothing")


# ------------------------------------------------- locked-session hardening


def test_a_failed_baseline_stops_the_session_and_leaves_candidate_keys_unused(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    record = _score(evaluator, {"baseline": FAILING_CANDIDATE, "agent_run1": MEAN_CANDIDATE}, "locked_test")
    assert record["failures"]["agent_run1"]["status"] == "not_scored_baseline_failed"
    events = _ledger()
    started = [r["candidate"] for r in events if r["event"] == "final_scoring_started"]
    assert started == ["baseline"], "a candidate's one locked scoring was spent on an undefined comparison"
    assert events[-1]["event"] == "final_scoring_completed"


def test_predictions_are_on_disk_before_analysis_runs(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)

    def broken(*args, **kwargs):
        raise RuntimeError("analysis failed")

    monkeypatch.setattr(analysis, "summary", broken)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="analysis failed"):
        _score(evaluator, _candidates(tmp_path), "locked_test", out_dir=out)
    (npz,) = out.glob("*.npz")
    data = np.load(npz)
    assert {"pred_baseline", "pred_agent_run1", "labels_30kt"} <= set(data.files)
    assert not list(out.glob("*.json"))
    assert _ledger()[-1]["event"] == "final_scoring_aborted"


def test_a_preparation_failure_after_the_unlock_is_a_refusal(tmp_path, monkeypatch):
    """`prepare` runs inside the refusal handler, so every unlock is accounted for."""

    class Broken(SyntheticEvaluator):
        def prepare(self):
            raise AssertionError("seeded defect")

    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: synthetic data only")
    evaluator = Broken(allow_locked=True, unlock_reason="test")
    with pytest.raises(AssertionError, match="seeded defect"):
        _score(evaluator, _candidates(tmp_path), "locked_test")
    assert [r["event"] for r in _ledger()] == ["final_scoring_refused"]
    assert final_scoring.unaccounted_unlocks() == []


def test_a_refusal_after_locked_rows_were_read_leaves_the_unlock_unaccounted(tmp_path, monkeypatch):
    """A refusal cannot account for an unlock under which locked arrays were read."""
    evaluator = _unlocked(monkeypatch)
    evaluator.matrices("locked_test")
    with pytest.raises(LockedPartitionError, match="inside the repository"):
        _score(evaluator, _candidates(tmp_path), "locked_test", out_dir=config.REPO_ROOT / "tmp-out")
    (event,) = _ledger()
    assert event["event"] == "final_scoring_refused" and "unlock_utc" not in event
    assert event["unaccounted_unlock_utc"] == evaluator.unlock_utc
    assert event["locked_reads_before_session"] == 1
    assert [r["utc"] for r in final_scoring.unaccounted_unlocks()] == [evaluator.unlock_utc]


def test_a_refusal_without_prior_locked_reads_accounts_for_the_unlock(tmp_path, monkeypatch):
    evaluator = _unlocked(monkeypatch)
    with pytest.raises(LockedPartitionError):
        _score(evaluator, _candidates(tmp_path), "locked_test", out_dir=config.REPO_ROOT / "tmp-out")
    (event,) = _ledger()
    assert event["unlock_utc"] == evaluator.unlock_utc and event["locked_reads_before_session"] == 0
    assert final_scoring.unaccounted_unlocks() == []


# ------------------------------------------------------ SHIPS-RII reference


def test_validation_reports_the_shipsrii_comparison_on_the_matched_subset(tmp_path, synthetic_shipsrii):
    record = _score(_open(), _candidates(tmp_path), "validation")
    data = np.load(record["output"] + ".npz")
    rii, y = data["shipsrii"], data["labels_30kt"]
    matched = np.isfinite(rii)
    assert 0 < matched.sum() < len(rii)

    block = record["shipsrii_reference"]
    assert block["coverage"] == pytest.approx(matched.mean())
    assert block["matched_subset"]["n_cases"] == int(matched.sum())
    assert block["matched_subset"]["event_rate"] == pytest.approx(y[matched].mean())
    assert block["full_partition"]["event_rate"] == pytest.approx(y.mean())
    assert set(block["coverage_by_basin"]) == {"AL", "EP"}

    # Bonnie 2022 / Otto 2016 analogue: listed, counted under the case basin.
    flagged = block["cross_basin_cases"]
    assert flagged["n_cases"] == int((data["shipsrii_cross_basin"]).sum()) > 0
    assert {c["atcf_id"] for c in flagged["cases"]} == {"AL012016"}
    assert all(c["basin"] == "AL" and c["file_basin"] == "EP" for c in flagged["cases"])
    in_subset = data["shipsrii_cross_basin"] & matched
    assert flagged["n_in_matched_subset"] == int(in_subset.sum()) > 0
    assert int((data["shipsrii_cross_basin"] & ~matched).sum()) > 0, "an unusable cross-basin file is still listed"

    for name in ("baseline", "agent_run1"):
        comparison = record["results"]["30kt"][name]["vs_shipsrii"]
        p = data[f"pred_{name}"]
        expected = analysis.paired_difference(p[matched], rii[matched], y[matched], data["clusters"][matched],
                                              n_resamples=20)
        assert comparison["pooled"] == pytest.approx(expected)
        assert set(comparison) == {"pooled", "AL", "EP"}
        assert "vs_shipsrii" not in record["results"]["25kt"][name], "SHIPS-RII is a 30 kt probability only"
    json.loads(Path(record["output"] + ".json").read_text(), parse_constant=pytest.fail)


def test_a_stale_matched_table_is_refused(tmp_path, synthetic_shipsrii):
    synthetic_shipsrii.iloc[1:].to_parquet(shipsrii.MATCHED_TABLE, index=False)
    with pytest.raises(ValueError, match="rii-coverage"):
        _score(_open(), _candidates(tmp_path), "validation")


def test_null_labels_carry_no_shipsrii_comparison(tmp_path):
    evaluator = SyntheticEvaluator(null_replicate=0)
    evaluator.prepare()
    record = _score(evaluator, _candidates(tmp_path), "validation")
    assert "shipsrii_reference" not in record
    assert "vs_shipsrii" not in record["results"]["30kt"]["agent_run1"]


# --------------------------------------------------------- prospective floors


@pytest.mark.parametrize("events, cyclones, upper, satisfied", [
    (80, 50, -0.01, True),
    (80, 50, 0.01, False),  # interval includes zero
    (40, 50, -0.01, False),  # above the declared 10 but below the simulated event floor
    (80, 30, -0.01, False),  # below the cyclone floor
])
def test_the_skill_claim_rule_needs_every_floor_and_a_favorable_interval(events, cyclones, upper, satisfied):
    y = np.r_[np.ones(events), np.zeros(200)]
    clusters = np.arange(len(y)) % cyclones
    floors = final_scoring.floor_counts(y, clusters, "prospective")
    assert (floors["n_events"], floors["n_cyclones"]) == (events, cyclones)
    pooled = {"n_events": events, "n_cyclones": cyclones, "lower": upper - 0.02, "upper": upper}
    claim = final_scoring.skill_claim(pooled, floors, "prospective")
    assert claim["satisfied"] is satisfied
    assert claim["descriptive_only"] is not floors["counts_met"]
    full = final_scoring.floor_counts(y, clusters, "full_season_2026")
    assert full["descriptive_only"] and not final_scoring.skill_claim(pooled, full, "full_season_2026")["satisfied"]


def test_jackknife_with_one_season_is_null_with_a_reason():
    out = analysis.leave_one_season_out(np.full(4, 0.2), np.full(4, 0.1), np.array([0, 1, 0, 1]), np.full(4, 2026))
    assert out["jackknife_se"] is None and out["leave_out"] is None and "season" in out["reason"]
    json.dumps(out, allow_nan=False)


def test_a_wide_memory_session_fits_its_candidates_in_its_runner_and_records_the_arm(tmp_path, monkeypatch):
    """docs/decision-log.md, 2026-11-18: arm candidates in the arm's image, the baseline in the primary one."""
    evaluator = _unlocked(monkeypatch)
    calls = []
    original = evaluator.predict

    def spy(path, *args, **kwargs):
        calls.append((Path(path).name, kwargs.get("runner_image")))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(evaluator, "predict", spy)
    candidates = _candidates(tmp_path, "wide_run1")
    val = _score(evaluator, candidates, "validation", arm="wide-memory")
    wide_runner = config.ARM_SANDBOX_IMAGES["wide-memory"]["runner"]
    assert calls == [("baseline.py", None), ("wide_run1.py", wide_runner)]
    assert val["arm"] == "wide-memory"
    assert val["runner_images"] == {"baseline": config.SANDBOX_IMAGES["runner"], "wide_run1": wide_runner}
    assert str(np.load(val["output"] + ".npz")["arm"]) == "wide-memory"
    locked = _score(evaluator, candidates, "locked_test", arm="wide-memory")
    assert {r.get("arm") for r in _ledger() if r.get("output") == locked["output"]} == {"wide-memory"}
    result = final_scoring.primary_estimand(Path(val["output"] + ".npz"), Path(locked["output"] + ".npz"),
                                            n_resamples=20)
    assert result["arm"] == "wide-memory"
    primary_val = _score(evaluator, candidates, "validation")
    assert primary_val["arm"] == "primary"
    with pytest.raises(ValueError, match="arm differs"):
        final_scoring.primary_estimand(Path(primary_val["output"] + ".npz"), Path(locked["output"] + ".npz"),
                                       n_resamples=20)


# ------------------------------------------------- a session killed before any output


def _killed_session(tmp_path, monkeypatch, name="agent_run1"):
    """A locked session as a killed process leaves it: unlocked, session and start recorded, nothing else."""
    candidates = _candidates(tmp_path, name)
    _score(_unlocked(monkeypatch), {"baseline": BASELINE}, "locked_test")  # the baseline's stored predictions
    unlock = "2026-11-30T17:03:47.339077Z"
    output = str(final_scoring.default_out_dir() / "locked_test-full-real-KILLED")
    context = {"partition": "locked_test", "fit_variant": "full", "label_set": "real", "output": output}
    final_scoring._append(
        {"event": "final_scoring_session", "unlock_utc": unlock, "utc": "2026-11-30T17:03:57Z", **context},
        {"event": "final_scoring_started", "candidate": name, "candidate_path": str(candidates[name]),
         "code_hash": final_scoring.code_hash(candidates[name]), "unlock_utc": unlock,
         "utc": "2026-11-30T17:03:57Z", **context},
    )
    return candidates, unlock, output


def test_a_killed_candidate_is_refused_until_acknowledged_then_scored_once(tmp_path, monkeypatch):
    candidates, unlock, _ = _killed_session(tmp_path, monkeypatch)
    with pytest.raises(final_scoring.AlreadyScoredError):
        _score(_unlocked(monkeypatch), candidates, "locked_test")
    events = final_scoring.acknowledge_interrupted(unlock, "test: killed by the shell, no output")
    assert [e["candidate"] for e in events] == ["agent_run1"] and events[0]["user"]
    record = _score(_unlocked(monkeypatch), candidates, "locked_test")
    assert "agent_run1" not in record["failures"]
    with pytest.raises(final_scoring.AlreadyScoredError):
        _score(_unlocked(monkeypatch), candidates, "locked_test")


def test_acknowledgement_is_refused_twice_and_without_a_reason(tmp_path, monkeypatch):
    _, unlock, _ = _killed_session(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="reason"):
        final_scoring.acknowledge_interrupted(unlock, "  ")
    final_scoring.acknowledge_interrupted(unlock, "test")
    with pytest.raises(final_scoring.LedgerError, match="no candidate left"):
        final_scoring.acknowledge_interrupted(unlock, "test")
    with pytest.raises(final_scoring.LedgerError, match="not one"):
        final_scoring.acknowledge_interrupted("2026-01-01T00:00:00Z", "test")


def test_acknowledgement_is_refused_for_a_session_that_wrote_output_or_ended(tmp_path, monkeypatch):
    _, unlock, output = _killed_session(tmp_path, monkeypatch)
    Path(output).with_suffix(".npz").write_bytes(b"")
    with pytest.raises(final_scoring.LedgerError, match="produced output"):
        final_scoring.acknowledge_interrupted(unlock, "test")
    Path(output).with_suffix(".npz").unlink()
    final_scoring._append({"event": "final_scoring_aborted", "output": output, "unlock_utc": unlock})
    with pytest.raises(final_scoring.LedgerError, match="not interrupted"):
        final_scoring.acknowledge_interrupted(unlock, "test")


def test_a_scored_or_failed_candidate_is_never_reopened(tmp_path, monkeypatch):
    """Only a start with no scored or failed entry can be acknowledged."""
    evaluator = _unlocked(monkeypatch)
    candidates = _candidates(tmp_path)
    _score(evaluator, candidates, "locked_test")
    with pytest.raises(final_scoring.LedgerError, match="ended with"):
        final_scoring.acknowledge_interrupted(evaluator.unlock_utc, "test")


def test_only_the_killed_candidate_of_a_session_is_reopened(tmp_path, monkeypatch):
    """A candidate scored earlier in the killed session stays spent."""
    candidates, unlock, output = _killed_session(tmp_path, monkeypatch)
    first = _candidates(tmp_path, "agent_run0")["agent_run0"]
    entry = {"candidate": "agent_run0", "candidate_path": str(first), "code_hash": final_scoring.code_hash(first),
             "unlock_utc": unlock, "partition": "locked_test", "fit_variant": "full", "label_set": "real",
             "output": output}
    final_scoring._append({"event": "final_scoring_started", **entry},
                          {"event": "final_scoring_scored", "status": "ok", **entry})
    events = final_scoring.acknowledge_interrupted(unlock, "test")
    assert [e["candidate"] for e in events] == ["agent_run1"]


def test_a_killed_baseline_that_stored_its_predictions_is_not_acknowledged(tmp_path, monkeypatch):
    unlock = "2026-11-30T17:03:47.339077Z"
    output = str(final_scoring.default_out_dir() / "locked_test-full-real-KILLED")
    sha = final_scoring.code_hash(BASELINE)
    store = final_scoring._baseline_store(sha, "locked_test", "full", "real")
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_bytes(b"partial")
    context = {"partition": "locked_test", "fit_variant": "full", "label_set": "real", "output": output}
    final_scoring._append(
        {"event": "final_scoring_session", "unlock_utc": unlock, **context},
        {"event": "final_scoring_started", "candidate": "baseline", "candidate_path": str(BASELINE),
         "code_hash": sha, "unlock_utc": unlock, **context},
    )
    with pytest.raises(final_scoring.LedgerError, match="produced output"):
        final_scoring.acknowledge_interrupted(unlock, "test")


def test_a_candidate_is_acknowledged_once_and_a_second_kill_spends_it(tmp_path, monkeypatch):
    candidates, unlock, _ = _killed_session(tmp_path, monkeypatch)
    final_scoring.acknowledge_interrupted(unlock, "test")
    second, output = "2026-11-30T18:00:00.000000Z", str(final_scoring.default_out_dir() / "locked_test-full-real-K2")
    context = {"partition": "locked_test", "fit_variant": "full", "label_set": "real", "output": output}
    final_scoring._append(
        {"event": "final_scoring_session", "unlock_utc": second, **context},
        {"event": "final_scoring_started", "candidate": "agent_run1", "candidate_path": str(candidates["agent_run1"]),
         "code_hash": final_scoring.code_hash(candidates["agent_run1"]), "unlock_utc": second, **context},
    )
    with pytest.raises(final_scoring.LedgerError, match="acknowledged once"):
        final_scoring.acknowledge_interrupted(second, "test")
    with pytest.raises(final_scoring.AlreadyScoredError):
        _score(_unlocked(monkeypatch), candidates, "locked_test")


def test_the_cli_acknowledges_an_interrupted_session(tmp_path, monkeypatch, capsys):
    _, unlock, _ = _killed_session(tmp_path, monkeypatch)
    cli.cmd_acknowledge_interrupted(argparse.Namespace(unlock_utc=unlock, reason="test via the CLI"))
    assert json.loads(capsys.readouterr().out)[0]["event"] == "final_scoring_interrupted"
    parsed = cli.build_parser().parse_args(["acknowledge-interrupted", "--unlock-utc", unlock, "--reason", "x"])
    assert parsed.func is cli.cmd_acknowledge_interrupted
