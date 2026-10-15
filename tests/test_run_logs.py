"""Protocol tests for run logs: one run per workdir, every candidate kept, resumable.

Review finding: a second run in the same workdir appended a second index-0 sequence to
the log and overwrote the first run's candidate files, so the selected candidate (the
last Ladder improvement) could become ambiguous or lost. The claims: a workdir holding
a log is refused unless the run is resumed; a resumed run is the same run, record for
record, as one that was never interrupted; and every kept candidate matches the hash in
its record.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from tcri import agent_loop, scripted_search
from tcri.evaluator import CandidateResult


class ContentEvaluator:
    """Scores a candidate by its text alone, deterministically, without running it."""

    features: list[str] = []
    null_replicate = None

    def __init__(self) -> None:
        self.scored = 0

    def prepare(self) -> None:
        pass

    def score_candidate(self, candidate, timeout_seconds=600, isolation="process"):
        self.scored += 1
        digest = hashlib.sha256(candidate.read_text().encode()).digest()
        losses = 0.05 + np.frombuffer(digest * 4, dtype=np.uint8)[:60] / 5000.0
        return CandidateResult(status="ok", score=round(float(losses.mean()), 6), wall_seconds=0.0,
                               case_losses=losses)


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _comparable(records):
    drop = {"wall_seconds", "agent_seconds"}
    return [{k: v for k, v in record.items() if k not in drop} for record in records]


def test_a_second_agent_run_in_the_same_workdir_is_refused(tmp_path):
    agent_loop.run(3, tmp_path, evaluator=ContentEvaluator())
    log = (tmp_path / "attempts.jsonl").read_text()
    kept = {path.name: path.read_text() for path in tmp_path.glob("candidate_*.py")}
    with pytest.raises(RuntimeError, match="--resume"):
        agent_loop.run(3, tmp_path, evaluator=ContentEvaluator())
    assert (tmp_path / "attempts.jsonl").read_text() == log
    assert {path.name: path.read_text() for path in tmp_path.glob("candidate_*.py")} == kept


def test_a_resumed_agent_run_equals_an_uninterrupted_one(tmp_path):
    whole, split = tmp_path / "whole", tmp_path / "split"
    agent_loop.run(5, whole, evaluator=ContentEvaluator())
    agent_loop.run(2, split, evaluator=ContentEvaluator())
    agent_loop.run(5, split, evaluator=ContentEvaluator(), resume=True)
    records = _records(split / "attempts.jsonl")
    assert [r["index"] for r in records] == list(range(5))
    assert _comparable(records) == _comparable(_records(whole / "attempts.jsonl"))
    for record in records:
        code = (split / f"candidate_{record['index']:04d}.py").read_text()
        assert record["code_sha256"] == hashlib.sha256(code.encode()).hexdigest()


def test_a_kept_candidate_that_changed_refuses_the_resume(tmp_path):
    agent_loop.run(2, tmp_path, evaluator=ContentEvaluator())
    with (tmp_path / "candidate_0001.py").open("a") as handle:
        handle.write("\n# edited after the run\n")
    with pytest.raises(RuntimeError, match="logged hash"):
        agent_loop.run(4, tmp_path, evaluator=ContentEvaluator(), resume=True)


def test_a_candidate_left_by_an_interrupted_session_is_logged_and_kept(tmp_path):
    agent_loop.run(2, tmp_path, evaluator=ContentEvaluator())
    orphan = tmp_path / "candidate_0002.py"
    orphan.write_text("partial = True\n")
    attempts = agent_loop.run(4, tmp_path, evaluator=ContentEvaluator(), resume=True)
    assert [a.status for a in attempts][2] == "interrupted"
    assert orphan.read_text() == "partial = True\n"
    assert [r["index"] for r in _records(tmp_path / "attempts.jsonl")] == [0, 1, 2, 3]


def test_a_resumed_scripted_search_equals_an_uninterrupted_one(tmp_path):
    whole, split = tmp_path / "whole", tmp_path / "split"
    scripted_search.run(5, whole, evaluator=ContentEvaluator(), isolation="process")
    scripted_search.run(2, split, evaluator=ContentEvaluator(), isolation="process")
    with pytest.raises(RuntimeError, match="--resume"):
        scripted_search.run(5, split, evaluator=ContentEvaluator(), isolation="process")
    scripted_search.run(5, split, evaluator=ContentEvaluator(), isolation="process", resume=True)
    assert _comparable(_records(split / "scripted_search.jsonl")) == _comparable(_records(whole / "scripted_search.jsonl"))
    assert all(r["code_sha256"] for r in _records(split / "scripted_search.jsonl"))


def test_resuming_restores_the_ladder_from_the_logged_best(tmp_path):
    agent_loop.run(3, tmp_path, evaluator=ContentEvaluator())
    best = agent_loop.ladder_best([agent_loop.Attempt(**r) for r in _records(tmp_path / "attempts.jsonl")])
    evaluator = ContentEvaluator()
    attempts = agent_loop.run(4, tmp_path, evaluator=evaluator, resume=True)
    assert evaluator.scored == 2, "the Ladder best is rescored once, then the new attempt"
    assert best is not None and attempts[3].released <= best.released
