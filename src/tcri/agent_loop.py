"""The autoresearch loop.

Each iteration starts a fresh agent session. The agent never accumulates conversation
state; instead a deterministic renderer replays the append-only log into a prompt, so
that the history an agent sees is a pure function of the log. That is what makes a run
reproducible given the same log and the same model.

What the agent receives each iteration:

* the candidate contract,
* the prior attempt number, code, aggregate score, and short rationale.

What the agent never receives: validation labels, case-level scores, identifiers,
evaluator logs, filesystem paths into the study data, or anything from the locked
partitions.

A run belongs to one arm (`config.ARMS`). The `primary` arm is the preregistered one.
The `wide-memory` arm, declared on 2026-11-18 as an exploratory post-freeze arm, gives
the agent more model libraries (`headless.WIDE_MEMORY_CONTRACT` and the arm's images)
and renders every prior attempt (`render_full_history`) instead of a window.

Two backends exist. `headless` runs a sandboxed Claude Code session per iteration,
signed in with a subscription token; no API key is used anywhere in this study. `stub`
applies a fixed, deterministic sequence of edits and exists to prove the plumbing and
measure evaluator cost. It is not a scientific arm and its results must never be
reported as autoresearch results.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Protocol

import numpy as np

from tcri import config, nulls
from tcri.evaluator import CandidateResult, Evaluator, Ladder
from tcri.headless import CONTRACT, CONTRACTS
from tcri.provenance import read_jsonl

@dataclass
class Attempt:
    index: int
    status: str
    score: float | None  # investigator only; the agent sees `released`
    rationale: str
    wall_seconds: float
    agent_seconds: float = 0.0
    usage: dict = field(default_factory=dict)
    error: str = ""
    agent_meta: dict = field(default_factory=dict)
    released: float | None = None  # the Ladder's output, the only score the agent sees
    ladder_improved: bool = False
    ladder_threshold: float | None = None
    null_replicate: int | None = None  # set for null-label control runs
    code_sha256: str = ""  # of the candidate file kept beside the log
    ladder_losses_sha256: str = ""  # of ladder_best_<index>.npy, set when this attempt raised the Ladder
    arm: str | None = None  # set for every arm but the primary; a primary record omits the field


def record_dict(attempt: Attempt) -> dict:
    """The attempt as logged. A primary record has no `arm` key, as before other arms existed."""
    data = asdict(attempt)
    if data["arm"] is None:
        del data["arm"]
    return data


def arm_of_record(record: dict) -> str:
    return record.get("arm") or "primary"


def assert_log_arm(log_path: Path, arm: str) -> None:
    """Refuse to append a run to a log holding another arm's records.

    Mirrors `nulls.assert_log_matches`: records without the field are primary records.
    """
    if any(arm_of_record(record) != arm for record in read_log(log_path)):
        raise RuntimeError(f"{log_path} holds records of a different arm than {arm!r}; use a separate workdir")


class AgentBackend(Protocol):
    name: str
    contract: str  # the task text every prompt opens with

    def propose(self, prompt: str, index: int, start_code: str) -> tuple[str, str, dict, dict]:
        """Return (code, rationale, usage, meta) for one fresh session.

        `meta` may carry an `audit` entry; an attempt whose audit did not pass is
        logged but never scored.
        """


class StubBackend:
    """Deterministic non-model backend for plumbing tests and cost measurement."""

    name = "stub"
    # The stub reads nothing, but its prompts carry the real task text, so a stub run
    # exercises the same prompt files and records the same contract hash.
    contract = CONTRACT

    def __init__(self, arm: str = "primary"):
        self.contract = CONTRACTS[arm]

    VARIANTS = [
        ("median", "LogisticRegression(max_iter=3000, C=1.0)", "baseline logistic"),
        ("median", "LogisticRegression(max_iter=3000, C=0.1)", "stronger L2 regularization"),
        ("mean", "LogisticRegression(max_iter=3000, C=0.3)", "mean imputation, moderate C"),
        ("median", "HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)", "gradient boosting"),
        ("median", "HistGradientBoostingClassifier(max_iter=400, learning_rate=0.02, max_leaf_nodes=15, random_state=0)", "slower, deeper boosting"),
    ]

    def propose(self, prompt: str, index: int, start_code: str) -> tuple[str, str, dict, dict]:
        impute, estimator, rationale = self.VARIANTS[index % len(self.VARIANTS)]
        imports = "from sklearn.linear_model import LogisticRegression"
        if "HistGradientBoosting" in estimator:
            imports = "from sklearn.ensemble import HistGradientBoostingClassifier"
        code = f'''import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
{imports}


def fit(fit_x, fit_y, feature_names):
    model = make_pipeline(
        SimpleImputer(strategy="{impute}"),
        StandardScaler(),
        {estimator},
    )
    model.fit(fit_x, fit_y)
    return model


def predict(model, x, feature_names):
    return np.clip(model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
'''
        return code, rationale, {}, {}


def ladder_best(attempts: list[Attempt]) -> Attempt | None:
    """The attempt that last raised the Ladder: the current best as the agent sees it."""
    improved = [a for a in attempts if a.ladder_improved]
    return improved[-1] if improved else None


def render_history(attempts: list[Attempt], codes: dict[int, str], window: int = 3) -> str:
    """Deterministically render prior attempts into prompt text.

    The rule is fixed: the most recent `window` attempts, plus the current Ladder best
    if it falls outside that window. Only the Ladder's released score is shown; the
    raw score of an attempt that did not improve significantly never reaches the
    agent. No unbudgeted history ablation is part of the primary study.
    """
    if not attempts:
        return "This is the first attempt. No prior results exist."

    selected = list(attempts[-window:])
    best = ladder_best(attempts)
    if best is not None and best.index not in {a.index for a in selected}:
        selected = [best] + selected

    lines = []
    for attempt in selected:
        if attempt.status == "audit_failed":
            # Neither the code nor the rationale of a session that broke the boundary
            # is shown again, so nothing it found can propagate to later sessions.
            lines.append(f"--- attempt {attempt.index} ---")
            lines.append("status: audit_failed")
            lines.append("")
            continue
        if attempt.status != "ok":
            header = "failed"
        elif attempt.ladder_improved:
            header = f"{attempt.released:.6f}, a significant improvement and the new best"
        else:
            header = f"{attempt.released:.6f}, the unchanged best; this attempt did not improve on it significantly"
        lines.append(f"--- attempt {attempt.index} (validation Brier: {header}) ---")
        lines.append(f"rationale: {attempt.rationale}")
        if attempt.status != "ok":
            lines.append(f"status: {attempt.status}")
        code = codes.get(attempt.index)
        if code:
            lines.append("code:\n```python\n" + code.strip() + "\n```")
        lines.append("")
    return "\n".join(lines)


# Exception types a failed attempt may show in the wide-memory arm's history. A
# candidate controls its own error text, and can write data values into a message or
# into the name of an exception class it defines, so only a name from this fixed list
# of common built-in exceptions is ever shown; anything else is shown as its status
# alone. The candidate can still choose which listed exception to raise, so a failed
# attempt carries one of these names, chosen from what the candidate sees in fit or
# predict (docs/safeguards.md).
SHOWN_EXCEPTIONS = frozenset({
    "ValueError", "TypeError", "KeyError", "IndexError", "AttributeError", "NameError", "ImportError",
    "ModuleNotFoundError", "ZeroDivisionError", "MemoryError", "RuntimeError", "NotImplementedError",
})
_EXCEPTION_LINE = re.compile(r"([A-Za-z]+)(?::.*)?")


def exception_type(error: str) -> str | None:
    """The exception type on the last line of a failed candidate's stderr, if it is a listed name.

    The last non-empty line must be exactly `Name` or `Name: message`, which is how a
    Python traceback ends, with `Name` in `SHOWN_EXCEPTIONS`. Any other tail (a
    qualified or unlisted name, a message continued over several lines, a note the
    harness appended) gives None. The message text is never returned.
    """
    lines = [line for line in error.splitlines() if line.strip()]
    if not lines:
        return None
    match = _EXCEPTION_LINE.fullmatch(lines[-1])
    if match is None:
        return None
    name = match.group(1)
    return name if name in SHOWN_EXCEPTIONS else None


FULL_HISTORY_HEADER = "Every prior attempt is listed, oldest first. Only the current best attempt's code is shown."


def render_full_history(attempts: list[Attempt], codes: dict[int, str]) -> str:
    """Deterministically render every prior attempt, for the wide-memory arm.

    One compact entry per attempt: its index, the released score phrased as in
    `render_history`, and its rationale. A failed attempt shows its status and, for a
    candidate error, only an exception type from the fixed set in `exception_type`;
    the error message and stderr are never shown. Only the current Ladder best shows
    its code. An audit-failed attempt renders exactly as in `render_history`.
    """
    if not attempts:
        return "This is the first attempt. No prior results exist."

    best = ladder_best(attempts)
    lines = [FULL_HISTORY_HEADER, ""]
    for attempt in attempts:
        if attempt.status == "audit_failed":
            lines.append(f"--- attempt {attempt.index} ---")
            lines.append("status: audit_failed")
            lines.append("")
            continue
        if attempt.status != "ok":
            header = "failed"
        elif attempt.ladder_improved:
            header = f"{attempt.released:.6f}, a significant improvement and the new best"
        else:
            header = f"{attempt.released:.6f}, the unchanged best; this attempt did not improve on it significantly"
        lines.append(f"--- attempt {attempt.index} (validation Brier: {header}) ---")
        lines.append(f"rationale: {attempt.rationale}")
        if attempt.status != "ok":
            lines.append(f"status: {attempt.status}")
            kind = exception_type(attempt.error) if attempt.status == "error" else None
            if kind:
                lines.append(f"exception: {kind}")
        code = codes.get(attempt.index) if best is not None and attempt.index == best.index else None
        if code:
            lines.append("current best code:\n```python\n" + code.strip() + "\n```")
        lines.append("")
    return "\n".join(lines)


def build_prompt(attempts: list[Attempt], codes: dict[int, str], contract: str, arm: str = "primary") -> str:
    history = render_full_history(attempts, codes) if arm == "wide-memory" else render_history(attempts, codes)
    return f"{contract}\n\nPrior attempts:\n\n{history}\n\nPropose the next revision."


# A contract-only stub, not the frozen baseline, so the agent designs the whole model;
# the baseline stays the estimand's reference and never reaches the agent.
START_CANDIDATE = Path(__file__).resolve().parents[2] / "candidates" / "start.py"


def starting_code(attempts: list[Attempt], codes: dict[int, str]) -> str:
    """The file an iteration starts from: the current Ladder best, else the starting stub.

    Like the history renderer, this is a pure function of the append-only log, so a
    run's inputs are reproducible from its record. When the run ends it is also the
    run's selected candidate, provided the Ladder rose at least once; a run with no
    scored attempt selects nothing, and the stub is never a selected candidate.
    """
    best = ladder_best(attempts)
    if best is None or best.index not in codes:
        return START_CANDIDATE.read_text()
    return codes[best.index]


def code_sha256(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


read_log = read_jsonl


def refuse_unless_resuming(log_path: Path, resume: bool) -> None:
    """A second run appended to one log would make its selected candidate ambiguous."""
    if read_log(log_path) and not resume:
        raise RuntimeError(f"{log_path} already holds a run; pass --resume to continue it, or use a new workdir")


def kept_code(workdir: Path, index: int, recorded_sha: str) -> str:
    """A logged attempt's candidate file, checked against the hash in its record."""
    if not recorded_sha:
        raise RuntimeError(f"attempt {index} kept a candidate but logged no hash for it; the run cannot be resumed")
    path = workdir / f"candidate_{index:04d}.py"
    if not path.exists():
        raise RuntimeError(f"{path.name} is missing; the run cannot be resumed")
    code = path.read_text()
    if code_sha256(code) != recorded_sha:
        raise RuntimeError(f"{path.name} no longer matches its logged hash; the run cannot be resumed")
    return code


def check_kept_candidates(workdir: Path, records: list) -> dict[int, str]:
    """Check every record that kept a candidate file; return each one's code.

    Only a session that raised before returning any code keeps no file, and it logs no
    hash. Every other record must carry a hash that its file still matches.
    """
    codes = {}
    for record in records:
        if record.code_sha256 or (workdir / f"candidate_{record.index:04d}.py").exists():
            codes[record.index] = kept_code(workdir, record.index, record.code_sha256)
    return codes


def save_ladder_best(workdir: Path, index: int, losses: np.ndarray) -> str:
    """Keep the new Ladder best's per-case losses on the host and return the file's hash.

    The run directory is never mounted into an agent or runner container, so the
    losses stay evaluator-side. Resuming restores the Ladder from this file instead of
    rescoring the candidate, which a nondeterministic candidate would not reproduce.
    """
    path = workdir / f"ladder_best_{index:04d}.npy"
    np.save(path, np.asarray(losses, dtype=np.float64), allow_pickle=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_ladder(ladder: Ladder, workdir: Path, index: int, recorded_sha: str, logged_score: float | None,
                   released: float) -> None:
    """Restore the Ladder from the stored losses of the logged best, checked against its record."""
    path = workdir / f"ladder_best_{index:04d}.npy"
    if not recorded_sha or not path.exists():
        raise RuntimeError(f"the Ladder best (attempt {index}) has no stored case losses; the run cannot be resumed")
    if hashlib.sha256(path.read_bytes()).hexdigest() != recorded_sha:
        raise RuntimeError(f"{path.name} no longer matches its logged hash; the run cannot be resumed")
    losses = np.load(path, allow_pickle=False)
    # The logged score is the rounded mean; anything further off is another candidate's losses.
    if logged_score is None or abs(float(np.mean(losses)) - logged_score) > 0.5 * 10 ** -config.SCORE_DECIMALS + 1e-12:
        raise RuntimeError(f"{path.name} does not reproduce the logged score of attempt {index}")
    ladder.restore(losses, released)


RESUME_MANIFEST_KEYS = ("backend", "model", "contract_sha256", "null_replicate")


def check_resume_manifest(first: dict, current: dict) -> None:
    """Refuse a resume that would continue a run with a different arm or sandbox.

    A manifest written before arms existed records no `arm` and is a primary run's.
    Another arm's declared stopping rule is part of the arm, so a resume of such a run
    may not change its attempt budget or patience either; the primary arm's resume
    rules are as they were before arms existed.
    """
    differs = [key for key in RESUME_MANIFEST_KEYS if first.get(key) != current.get(key)]
    first_arm = first.get("arm") or "primary"
    if first_arm != (current.get("arm") or "primary"):
        differs.append("arm")
    elif first_arm != "primary":
        differs += [key for key in ("iterations_requested", "patience") if first.get(key) != current.get(key)]
    if (first.get("sandbox") or {}).get("images") != (current.get("sandbox") or {}).get("images"):
        differs.append("sandbox images")
    if differs:
        raise RuntimeError(f"resuming would change {', '.join(differs)} from the run's first manifest; use a new workdir")


def run(
    iterations: int,
    workdir: Path,
    backend: AgentBackend | None = None,
    evaluator: Evaluator | None = None,
    timeout_seconds: int = 900,
    isolation: str = "docker",
    max_consecutive_failures: int | None = None,
    patience: int | None = None,
    resume: bool = False,
    arm: str = "primary",
) -> list[Attempt]:
    """Run the loop up to `iterations` attempts in total, appending each to the run's log.

    A workdir that already holds a log is refused unless `resume` is set. Resuming
    replays the log, checks every kept candidate file against its logged hash, restores
    the Ladder from the best's stored case losses, and continues from the next index.
    Candidate files are never overwritten. `arm` selects the history renderer and the
    runner image; the backend carries the arm's task text and agent image.
    """
    if arm not in config.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    backend = backend or StubBackend(arm)
    evaluator = evaluator or Evaluator()
    log_path = workdir / "attempts.jsonl"
    refuse_unless_resuming(log_path, resume)
    evaluator.prepare()
    if isolation == "docker":
        from tcri import sandbox

        sandbox.require_current_runner(arm)
        if getattr(backend, "name", "") == "headless":
            sandbox.require_current_agent(arm)
    if hasattr(backend, "bind_features"):
        backend.bind_features(evaluator.features)
    workdir.mkdir(parents=True, exist_ok=True)
    null_replicate = getattr(evaluator, "null_replicate", None)
    nulls.assert_log_matches(log_path, null_replicate)
    assert_log_arm(log_path, arm)
    runner_image = config.ARM_SANDBOX_IMAGES[arm]["runner"]
    arm_field = None if arm == "primary" else arm

    known = {item.name for item in fields(Attempt)}
    attempts = [Attempt(**{k: v for k, v in record.items() if k in known}) for record in read_log(log_path)]
    if [a.index for a in attempts] != list(range(len(attempts))):
        raise RuntimeError(f"{log_path} does not hold one run with consecutive indices")
    kept = check_kept_candidates(workdir, attempts)
    # Prompts show only scored and interrupted attempts' code, as in the uninterrupted run.
    codes = {index: code for index, code in kept.items()
             if attempts[index].status not in ("agent_error", "audit_failed")}
    ladder = Ladder()
    best = ladder_best(attempts)
    if best is not None:
        restore_ladder(ladder, workdir, best.index, best.ladder_losses_sha256, best.score, best.released)

    with log_path.open("a") as log:

        def record(attempt: Attempt) -> None:
            attempt.arm = arm_field
            attempts.append(attempt)
            log.write(json.dumps(record_dict(attempt)) + "\n")
            log.flush()

        orphan = workdir / f"candidate_{len(attempts):04d}.py"
        if orphan.exists():
            # Written by a session that ended before its record: logged, kept, and never scored.
            record(Attempt(index=len(attempts), status="interrupted", score=None, rationale="", wall_seconds=0.0,
                           null_replicate=null_replicate, code_sha256=code_sha256(orphan.read_text())))
        for index in range(len(attempts), iterations):
            if patience and index >= patience and not any(a.ladder_improved for a in attempts[-patience:]):
                (workdir / "stopped.json").write_text(json.dumps(
                    {"stopped_at_index": index, "reason": f"{patience} consecutive rounds without a Ladder improvement"},
                    indent=2) + "\n")
                break
            # A provider limit makes every later session fail in seconds. Stopping
            # keeps the log from filling with attempts that measured nothing, and the
            # stop itself is the measurement a limits run is after.
            recent = attempts[-max_consecutive_failures:] if max_consecutive_failures else []
            if max_consecutive_failures and len(recent) == max_consecutive_failures and all(
                a.status == "agent_error" for a in recent
            ):
                stop = {"stopped_at_index": index, "reason": f"{max_consecutive_failures} consecutive agent_error sessions",
                        "last_error": recent[-1].error}
                (workdir / "stopped.json").write_text(json.dumps(stop, indent=2) + "\n")
                break
            prompt = build_prompt(attempts, codes, contract=backend.contract, arm=arm)
            (workdir / f"prompt_{index:04d}.txt").write_text(prompt)
            start_code = starting_code(attempts, codes)

            agent_started = time.time()
            try:
                code, rationale, usage, meta = backend.propose(prompt, index, start_code)
            except Exception as exc:  # a provider or parsing failure is a logged outcome
                record(Attempt(
                    index=index,
                    status="agent_error",
                    score=None,
                    rationale="",
                    wall_seconds=0.0,
                    agent_seconds=round(time.time() - agent_started, 2),
                    error=f"{type(exc).__name__}: {exc}"[:400],
                    null_replicate=null_replicate,
                ))
                continue
            agent_seconds = time.time() - agent_started

            candidate = workdir / f"candidate_{index:04d}.py"
            with candidate.open("x") as handle:  # never overwrite a kept candidate
                handle.write(code)
            sha = code_sha256(code)

            if meta.get("session_failed"):
                record(Attempt(
                    index=index,
                    status="agent_error",
                    score=None,
                    rationale="",
                    wall_seconds=0.0,
                    agent_seconds=round(agent_seconds, 2),
                    usage=usage,
                    error=str(meta.get("final_text", ""))[:400],
                    agent_meta=meta,
                    null_replicate=null_replicate,
                    code_sha256=sha,
                ))
                continue

            audit = meta.get("audit")
            if audit is not None and not audit.get("passed", False):
                # Logged in full for the investigator, never scored, and its code is
                # withheld from later prompts so nothing it found can propagate.
                record(Attempt(
                    index=index,
                    status="audit_failed",
                    score=None,
                    rationale=rationale,
                    wall_seconds=0.0,
                    agent_seconds=round(agent_seconds, 2),
                    usage=usage,
                    error="; ".join(audit.get("violations", []))[:400],
                    agent_meta=meta,
                    null_replicate=null_replicate,
                    code_sha256=sha,
                ))
                continue

            codes[index] = code
            try:
                # A primary run calls the evaluator exactly as before arms existed.
                image = {} if arm == "primary" else {"runner_image": runner_image}
                outcome = evaluator.score_candidate(candidate, timeout_seconds=timeout_seconds, isolation=isolation,
                                                    **image)
            except Exception as exc:  # one hostile or broken candidate must not end the run
                outcome = CandidateResult(
                    status="error", score=None, wall_seconds=0.0, stderr_tail=f"{type(exc).__name__}: {exc}"
                )
            step = ladder.submit(outcome.case_losses) if outcome.status == "ok" else None
            attempt = Attempt(
                index=index,
                status=outcome.status,
                score=outcome.score,
                released=step.released if step else None,
                ladder_improved=bool(step and step.improved),
                ladder_threshold=round(step.threshold, 8) if step else None,
                rationale=rationale,
                wall_seconds=round(outcome.wall_seconds, 2),
                agent_seconds=round(agent_seconds, 2),
                usage=usage,
                error=outcome.stderr_tail[-400:] if outcome.status == "error" else "",
                agent_meta=meta,
                null_replicate=null_replicate,
                code_sha256=sha,
            )
            if attempt.ladder_improved:
                attempt.ladder_losses_sha256 = save_ladder_best(workdir, index, ladder.best_losses)
            record(attempt)

    return attempts


def make_backend(name: str, model: str | None = None, workdir: Path | None = None, arm: str = "primary") -> AgentBackend:
    if name == "stub":
        return StubBackend(arm)
    if name == "headless":
        from tcri.headless import HeadlessBackend

        return HeadlessBackend(model=model, run_dir=workdir, arm=arm)
    raise ValueError(f"unknown backend {name!r}")
