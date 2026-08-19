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

Backends are pluggable so the harness can be exercised without a model provider. The
`stub` backend applies a fixed, deterministic sequence of edits and exists to prove the
plumbing and measure evaluator cost. It is not a scientific arm and its results must
never be reported as autoresearch results.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from tcri.evaluator import Evaluator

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


class AgentBackend(Protocol):
    name: str

    def propose(self, prompt: str, index: int) -> tuple[str, str, dict]:
        """Return (code, rationale, usage) for one fresh session."""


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

    def propose(self, prompt: str, index: int) -> tuple[str, str, dict]:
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
        return code, rationale, {}


class AnthropicBackend:
    """Real agent backend. Each call is an independent, stateless request."""

    name = "anthropic"

    def __init__(self, model: str = "claude-opus-5", max_tokens: int = 8000) -> None:
        import anthropic  # imported lazily so the stub path needs no provider package

        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def propose(self, prompt: str, index: int) -> tuple[str, str, dict]:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        code = _extract_code(text)
        rationale = _extract_rationale(text)
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        return code, rationale, usage


def _extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, flags=re.DOTALL)
    if not blocks:
        raise ValueError("agent response contained no code block")
    return max(blocks, key=len)


def _extract_rationale(text: str) -> str:
    stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL).strip()
    sentence = stripped.split("\n")[0] if stripped else ""
    return sentence[:400]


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
        lines.append(f"rationale: {attempt.rationale}")
        if attempt.status != "ok":
            lines.append(f"status: {attempt.status}")
        code = codes.get(attempt.index)
        if code:
            lines.append("code:\n```python\n" + code.strip() + "\n```")
        lines.append("")
    return "\n".join(lines)


def build_prompt(attempts: list[Attempt], codes: dict[int, str]) -> str:
    return f"{CONTRACT}\n\nPrior attempts:\n\n{render_history(attempts, codes)}\n\nPropose the next revision."


def run(
    iterations: int,
    workdir: Path,
    backend: AgentBackend | None = None,
    evaluator: Evaluator | None = None,
    timeout_seconds: int = 900,
) -> list[Attempt]:
    """Run the loop, appending every iteration to the run's log."""
    backend = backend or StubBackend()
    evaluator = evaluator or Evaluator()
    evaluator.prepare()
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "attempts.jsonl"

    attempts: list[Attempt] = []
    codes: dict[int, str] = {}

    with log_path.open("a") as log:
        for index in range(iterations):
            prompt = build_prompt(attempts, codes)
            (workdir / f"prompt_{index:04d}.txt").write_text(prompt)

            agent_started = time.time()
            try:
                code, rationale, usage = backend.propose(prompt, index)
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
            codes[index] = code

            outcome = evaluator.score_candidate(candidate, timeout_seconds=timeout_seconds)
            attempt = Attempt(
                index=index,
                status=outcome.status,
                score=outcome.score,
                rationale=rationale,
                wall_seconds=round(outcome.wall_seconds, 2),
                agent_seconds=round(agent_seconds, 2),
                usage=usage,
                error=outcome.stderr_tail[-400:] if outcome.status == "error" else "",
            )
            attempts.append(attempt)
            log.write(json.dumps(asdict(attempt)) + "\n")
            log.flush()

    return attempts


def make_backend(name: str, model: str | None = None) -> AgentBackend:
    if name == "stub":
        return StubBackend()
    if name == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set; the anthropic backend cannot run")
        return AnthropicBackend(model=model or "claude-opus-5")
    raise ValueError(f"unknown backend {name!r}")
