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

Two backends exist. `headless` runs a sandboxed Claude Code session per iteration,
signed in with a subscription token; no API key is used anywhere in this study. `stub`
applies a fixed, deterministic sequence of edits and exists to prove the plumbing and
measure evaluator cost. It is not a scientific arm and its results must never be
reported as autoresearch results.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from tcri.evaluator import CandidateResult, Evaluator

CONTRACT = """You are revising one Python file that predicts tropical-cyclone rapid intensification.

The file must define exactly this function:

    def fit_predict(fit_x, fit_y, val_x, feature_names):
        # returns one probability in [0, 1] per row of val_x

`fit_x` is a float64 array of shape (n_fit, n_features) and `fit_y` holds 0/1 outcomes.
`val_x` has the same columns. `feature_names` names the columns. Missing values are NaN.

You may change features, preprocessing, model structure, and hyperparameters. You may
use numpy, pandas, and scikit-learn. You receive one aggregate validation score after
each attempt: a Brier score, where lower is better. You never see validation labels or
per-case results.

Return the complete file contents as a single Python code block and one sentence
explaining the change.
"""


@dataclass
class Attempt:
    index: int
    status: str
    score: float | None
    rationale: str
    wall_seconds: float
    agent_seconds: float = 0.0
    usage: dict = field(default_factory=dict)
    error: str = ""
    agent_meta: dict = field(default_factory=dict)


class AgentBackend(Protocol):
    name: str

    def propose(self, prompt: str, index: int, start_code: str) -> tuple[str, str, dict, dict]:
        """Return (code, rationale, usage, meta) for one fresh session.

        `meta` may carry an `audit` entry; an attempt whose audit did not pass is
        logged but never scored.
        """


class StubBackend:
    """Deterministic non-model backend for plumbing tests and cost measurement."""

    name = "stub"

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


def fit_predict(fit_x, fit_y, val_x, feature_names):
    model = make_pipeline(
        SimpleImputer(strategy="{impute}"),
        StandardScaler(),
        {estimator},
    )
    model.fit(fit_x, fit_y)
    return np.clip(model.predict_proba(val_x)[:, 1], 1e-6, 1 - 1e-6)
'''
        return code, rationale, {}, {}


def render_history(attempts: list[Attempt], codes: dict[int, str], window: int = 3) -> str:
    """Deterministically render prior attempts into prompt text.

    The rule is fixed: the most recent `window` attempts, plus the best-scoring attempt
    so far if it falls outside that window. No unbudgeted history ablation is part of
    the primary study.
    """
    if not attempts:
        return "This is the first attempt. No prior results exist."

    scored = [a for a in attempts if a.score is not None]
    selected = list(attempts[-window:])
    if scored:
        best = min(scored, key=lambda a: a.score)
        if best.index not in {a.index for a in selected}:
            selected = [best] + selected

    lines = []
    for attempt in selected:
        score = "failed" if attempt.score is None else f"{attempt.score:.6f}"
        lines.append(f"--- attempt {attempt.index} (validation Brier: {score}) ---")
        if attempt.status == "audit_failed":
            # Neither the code nor the rationale of a session that broke the boundary
            # is shown again, so nothing it found can propagate to later sessions.
            lines.append("status: audit_failed")
            lines.append("")
            continue
        lines.append(f"rationale: {attempt.rationale}")
        if attempt.status != "ok":
            lines.append(f"status: {attempt.status}")
        code = codes.get(attempt.index)
        if code:
            lines.append("code:\n```python\n" + code.strip() + "\n```")
        lines.append("")
    return "\n".join(lines)


def build_prompt(attempts: list[Attempt], codes: dict[int, str], contract: str = CONTRACT) -> str:
    return f"{contract}\n\nPrior attempts:\n\n{render_history(attempts, codes)}\n\nPropose the next revision."


BASELINE_CANDIDATE = Path(__file__).resolve().parents[2] / "candidates" / "baseline.py"


def starting_code(attempts: list[Attempt], codes: dict[int, str]) -> str:
    """The file an iteration starts from: the best-scoring candidate so far, else the baseline.

    Like the history renderer, this is a pure function of the append-only log, so a
    run's inputs are reproducible from its record. Ties go to the earlier attempt.
    """
    scored = [a for a in attempts if a.score is not None and a.index in codes]
    if not scored:
        return BASELINE_CANDIDATE.read_text()
    best = min(scored, key=lambda a: (a.score, a.index))
    return codes[best.index]


def run(
    iterations: int,
    workdir: Path,
    backend: AgentBackend | None = None,
    evaluator: Evaluator | None = None,
    timeout_seconds: int = 900,
    isolation: str = "process",
    max_consecutive_failures: int | None = None,
) -> list[Attempt]:
    """Run the loop, appending every iteration to the run's log."""
    backend = backend or StubBackend()
    evaluator = evaluator or Evaluator()
    evaluator.prepare()
    if hasattr(backend, "bind_features"):
        backend.bind_features(evaluator.features)
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "attempts.jsonl"

    attempts: list[Attempt] = []
    codes: dict[int, str] = {}

    with log_path.open("a") as log:
        for index in range(iterations):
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
            prompt = build_prompt(attempts, codes, contract=getattr(backend, "contract", CONTRACT))
            (workdir / f"prompt_{index:04d}.txt").write_text(prompt)
            start_code = starting_code(attempts, codes)

            agent_started = time.time()
            try:
                code, rationale, usage, meta = backend.propose(prompt, index, start_code)
            except Exception as exc:  # a provider or parsing failure is a logged outcome
                attempt = Attempt(
                    index=index,
                    status="agent_error",
                    score=None,
                    rationale="",
                    wall_seconds=0.0,
                    agent_seconds=round(time.time() - agent_started, 2),
                    error=f"{type(exc).__name__}: {exc}"[:400],
                )
                attempts.append(attempt)
                log.write(json.dumps(asdict(attempt)) + "\n")
                log.flush()
                continue
            agent_seconds = time.time() - agent_started

            candidate = workdir / f"candidate_{index:04d}.py"
            candidate.write_text(code)

            if meta.get("session_failed"):
                attempt = Attempt(
                    index=index,
                    status="agent_error",
                    score=None,
                    rationale="",
                    wall_seconds=0.0,
                    agent_seconds=round(agent_seconds, 2),
                    usage=usage,
                    error=str(meta.get("final_text", ""))[:400],
                    agent_meta=meta,
                )
                attempts.append(attempt)
                log.write(json.dumps(asdict(attempt)) + "\n")
                log.flush()
                continue

            audit = meta.get("audit")
            if audit is not None and not audit.get("passed", False):
                # Logged in full for the investigator, never scored, and its code is
                # withheld from later prompts so nothing it found can propagate.
                attempt = Attempt(
                    index=index,
                    status="audit_failed",
                    score=None,
                    rationale=rationale,
                    wall_seconds=0.0,
                    agent_seconds=round(agent_seconds, 2),
                    usage=usage,
                    error="; ".join(audit.get("violations", []))[:400],
                    agent_meta=meta,
                )
                attempts.append(attempt)
                log.write(json.dumps(asdict(attempt)) + "\n")
                log.flush()
                continue

            codes[index] = code
            try:
                outcome = evaluator.score_candidate(candidate, timeout_seconds=timeout_seconds, isolation=isolation)
            except Exception as exc:  # one hostile or broken candidate must not end the run
                outcome = CandidateResult(
                    status="error", score=None, wall_seconds=0.0, stderr_tail=f"{type(exc).__name__}: {exc}"
                )
            attempt = Attempt(
                index=index,
                status=outcome.status,
                score=outcome.score,
                rationale=rationale,
                wall_seconds=round(outcome.wall_seconds, 2),
                agent_seconds=round(agent_seconds, 2),
                usage=usage,
                error=outcome.stderr_tail[-400:] if outcome.status == "error" else "",
                agent_meta=meta,
            )
            attempts.append(attempt)
            log.write(json.dumps(asdict(attempt)) + "\n")
            log.flush()

    return attempts


def make_backend(name: str, model: str | None = None, workdir: Path | None = None) -> AgentBackend:
    if name == "stub":
        return StubBackend()
    if name == "headless":
        from tcri.headless import HeadlessBackend

        return HeadlessBackend(model=model, run_dir=workdir)
    raise ValueError(f"unknown backend {name!r}")
