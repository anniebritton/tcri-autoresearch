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
    agent_loop.run(3, tmp_path, evaluator=ContentEvaluator(), isolation="process")
    log = (tmp_path / "attempts.jsonl").read_text()
    kept = {path.name: path.read_text() for path in tmp_path.glob("candidate_*.py")}
    with pytest.raises(RuntimeError, match="--resume"):
        agent_loop.run(3, tmp_path, evaluator=ContentEvaluator(), isolation="process")
    assert (tmp_path / "attempts.jsonl").read_text() == log
    assert {path.name: path.read_text() for path in tmp_path.glob("candidate_*.py")} == kept


def test_a_resumed_agent_run_equals_an_uninterrupted_one(tmp_path):
    whole, split = tmp_path / "whole", tmp_path / "split"
    agent_loop.run(5, whole, evaluator=ContentEvaluator(), isolation="process")
    agent_loop.run(2, split, evaluator=ContentEvaluator(), isolation="process")
    agent_loop.run(5, split, evaluator=ContentEvaluator(), isolation="process", resume=True)
    records = _records(split / "attempts.jsonl")
    assert [r["index"] for r in records] == list(range(5))
    assert _comparable(records) == _comparable(_records(whole / "attempts.jsonl"))
    for record in records:
        code = (split / f"candidate_{record['index']:04d}.py").read_text()
        assert record["code_sha256"] == hashlib.sha256(code.encode()).hexdigest()


def test_a_kept_candidate_that_changed_refuses_the_resume(tmp_path):
    agent_loop.run(2, tmp_path, evaluator=ContentEvaluator(), isolation="process")
    with (tmp_path / "candidate_0001.py").open("a") as handle:
        handle.write("\n# edited after the run\n")
    with pytest.raises(RuntimeError, match="logged hash"):
        agent_loop.run(4, tmp_path, evaluator=ContentEvaluator(), isolation="process", resume=True)


def test_a_candidate_left_by_an_interrupted_session_is_logged_and_kept(tmp_path):
    agent_loop.run(2, tmp_path, evaluator=ContentEvaluator(), isolation="process")
    orphan = tmp_path / "candidate_0002.py"
    orphan.write_text("partial = True\n")
    attempts = agent_loop.run(4, tmp_path, evaluator=ContentEvaluator(), isolation="process", resume=True)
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
    agent_loop.run(3, tmp_path, evaluator=ContentEvaluator(), isolation="process")
    best = agent_loop.ladder_best([agent_loop.Attempt(**r) for r in _records(tmp_path / "attempts.jsonl")])
    evaluator = ContentEvaluator()
    attempts = agent_loop.run(4, tmp_path, evaluator=evaluator, isolation="process", resume=True)
    assert evaluator.scored == 1, "the Ladder is restored from stored losses; only the new attempt is scored"
    assert best is not None and attempts[3].released <= best.released


class NoisyEvaluator(ContentEvaluator):
    """ContentEvaluator plus run-to-run noise, as an unseeded candidate would give."""

    def score_candidate(self, candidate, timeout_seconds=600, isolation="process"):
        result = super().score_candidate(candidate, timeout_seconds, isolation)
        losses = result.case_losses + np.random.default_rng().uniform(0, 0.01, len(result.case_losses))
        return CandidateResult(status="ok", score=round(float(losses.mean()), 6), wall_seconds=0.0,
                               case_losses=losses)


def test_resume_restores_the_ladder_from_stored_losses_without_rescoring(tmp_path, monkeypatch):
    """Review finding: resume rescored the best, so a nondeterministic best made a run unresumable."""
    agent_loop.run(3, tmp_path, evaluator=NoisyEvaluator(), isolation="process")
    records = _records(tmp_path / "attempts.jsonl")
    for record in records:
        stored = tmp_path / f"ladder_best_{record['index']:04d}.npy"
        assert stored.exists() == record["ladder_improved"]
        if record["ladder_improved"]:
            assert record["ladder_losses_sha256"] == hashlib.sha256(stored.read_bytes()).hexdigest()
    best = agent_loop.ladder_best([agent_loop.Attempt(**r) for r in records])
    stored = np.load(tmp_path / f"ladder_best_{best.index:04d}.npy")

    restored = []
    original = agent_loop.Ladder.restore

    def spy(self, losses, released):
        restored.append(losses)
        original(self, losses, released)

    monkeypatch.setattr(agent_loop.Ladder, "restore", spy)
    evaluator = NoisyEvaluator()
    agent_loop.run(5, tmp_path, evaluator=evaluator, isolation="process", resume=True)
    assert len(restored) == 1 and np.array_equal(restored[0], stored)
    assert evaluator.scored == 2, "only the two new attempts are scored"


def test_resume_refuses_stored_losses_that_changed(tmp_path):
    agent_loop.run(2, tmp_path, evaluator=ContentEvaluator(), isolation="process")
    stored = tmp_path / "ladder_best_0000.npy"
    np.save(stored, np.load(stored) * 0.5)
    with pytest.raises(RuntimeError, match="logged hash"):
        agent_loop.run(4, tmp_path, evaluator=ContentEvaluator(), isolation="process", resume=True)


def test_resume_refuses_a_kept_candidate_with_no_logged_hash(tmp_path):
    """Review finding: an empty hash was taken as kept, so a swapped candidate was replayed."""
    agent_loop.run(3, tmp_path, evaluator=ContentEvaluator(), isolation="process")
    log = tmp_path / "attempts.jsonl"
    records = _records(log)
    records[1]["code_sha256"] = ""
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "candidate_0001.py").write_text("swapped = True\n")
    with pytest.raises(RuntimeError, match="no hash"):
        agent_loop.run(4, tmp_path, evaluator=ContentEvaluator(), isolation="process", resume=True)


@pytest.mark.parametrize("change", [
    {"backend": "headless"},
    {"model": "another-model"},
    {"contract_sha256": "0" * 64},
    {"sandbox": {"images": {"runner": "sha256:other", "agent": "sha256:a"}}},
])
def test_resume_refuses_a_different_arm_or_sandbox(change):
    first = {"backend": "stub", "model": None, "contract_sha256": "c" * 64, "null_replicate": None,
             "sandbox": {"images": {"runner": "sha256:r", "agent": "sha256:a"}}, "started_utc": "earlier"}
    agent_loop.check_resume_manifest(first, {**first, "started_utc": "later", "resume": True})
    with pytest.raises(RuntimeError, match="first manifest"):
        agent_loop.check_resume_manifest(first, {**first, **change})


def test_a_repeated_index_never_overwrites_its_transcript(tmp_path, monkeypatch):
    """Review finding: an interrupted session's transcript was overwritten when its index reran."""
    from types import SimpleNamespace

    from tcri import headless, sandbox

    monkeypatch.setattr(sandbox, "load_token", lambda: "token")
    monkeypatch.setattr(sandbox, "ensure_egress", lambda: None)

    def new_scratch(prefix):
        path = tmp_path / "scratch" / prefix
        path.mkdir(parents=True)
        return path

    session = SimpleNamespace(stdout="second session\n", stderr="err\n", timed_out=False, returncode=1,
                              container="c", wall_seconds=0.0)
    monkeypatch.setattr(sandbox, "new_scratch", new_scratch)
    monkeypatch.setattr(sandbox, "run_agent_session", lambda *args: session)
    backend = headless.HeadlessBackend(run_dir=tmp_path / "run", feature_names=["a"])
    transcripts = tmp_path / "run" / "transcripts"
    transcripts.mkdir(parents=True)
    (transcripts / "transcript_0002.jsonl").write_text("first session\n")
    _, _, _, meta = backend.propose("prompt", 2, "start")
    assert (transcripts / "transcript_0002.jsonl").read_text() == "first session\n"
    assert meta["transcript"].startswith("transcript_0002-resumed-")
    assert (transcripts / meta["transcript"]).read_text() == "second session\n"


def test_code_version_records_the_commit_and_uncommitted_changes(tmp_path):
    """Run manifests trace a result to the study code that produced it."""
    import subprocess

    from tcri import provenance

    assert provenance.code_version(tmp_path) == {"git_commit": None, "git_uncommitted_changes": None}
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "f.txt").write_text("a")
    git("add", "f.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    clean = provenance.code_version(tmp_path)
    assert len(clean["git_commit"]) == 40 and clean["git_uncommitted_changes"] is False
    (tmp_path / "f.txt").write_text("b")
    assert provenance.code_version(tmp_path)["git_uncommitted_changes"] is True

