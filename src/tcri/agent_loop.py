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

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Protocol

import numpy as np

from tcri import config, nulls
from tcri.evaluator import CandidateResult, Evaluator, Ladder

CONTRACT = """You are revising one Python file that predicts tropical-cyclone rapid intensification.

The file must define exactly these two functions:

    def fit(fit_x, fit_y, feature_names):
        # returns a fitted model: any object that can be pickled

    def predict(model, x, feature_names):
        # returns one probability in [0, 1] per row of x

`fit_x` is a float64 array of shape (n_fit, n_features) and `fit_y` holds 0/1 outcomes.
`x` has the same columns. `feature_names` names the columns. Missing values are NaN.
`fit` is called once. `predict` is called many times on small batches of validation
rows, each call in a fresh container that loads the pickled model, so each row's
prediction should depend on that row and the model alone. `global` and `nonlocal`
statements are rejected, and nothing a call stores survives to the next call.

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


def build_prompt(attempts: list[Attempt], codes: dict[int, str], contract: str = CONTRACT) -> str:
    return f"{contract}\n\nPrior attempts:\n\n{render_history(attempts, codes)}\n\nPropose the next revision."


BASELINE_CANDIDATE = Path(__file__).resolve().parents[2] / "candidates" / "baseline.py"


def starting_code(attempts: list[Attempt], codes: dict[int, str]) -> str:
    """The file an iteration starts from: the current Ladder best, else the baseline.

    Like the history renderer, this is a pure function of the append-only log, so a
    run's inputs are reproducible from its record. It is also the run's selected
    final candidate when the run ends.
    """
    best = ladder_best(attempts)
    if best is None or best.index not in codes:
        return BASELINE_CANDIDATE.read_text()
    return codes[best.index]


def code_sha256(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


def read_log(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]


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
    """Refuse a resume that would continue a run with a different arm or sandbox."""
    differs = [key for key in RESUME_MANIFEST_KEYS if first.get(key) != current.get(key)]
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
) -> list[Attempt]:
    """Run the loop up to `iterations` attempts in total, appending each to the run's log.

    A workdir that already holds a log is refused unless `resume` is set. Resuming
    replays the log, checks every kept candidate file against its logged hash, restores
    the Ladder from the best's stored case losses, and continues from the next index.
    Candidate files are never overwritten.
    """
    backend = backend or StubBackend()
    evaluator = evaluator or Evaluator()
    log_path = workdir / "attempts.jsonl"
    refuse_unless_resuming(log_path, resume)
    evaluator.prepare()
    if isolation == "docker":
        from tcri import sandbox

        sandbox.require_current_runner()
    if hasattr(backend, "bind_features"):
        backend.bind_features(evaluator.features)
    workdir.mkdir(parents=True, exist_ok=True)
    null_replicate = getattr(evaluator, "null_replicate", None)
    nulls.assert_log_matches(log_path, null_replicate)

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
        orphan = workdir / f"candidate_{len(attempts):04d}.py"
        if orphan.exists():
            # Written by a session that ended before its record: logged, kept, and never scored.
            attempt = Attempt(index=len(attempts), status="interrupted", score=None, rationale="", wall_seconds=0.0,
                              null_replicate=null_replicate, code_sha256=code_sha256(orphan.read_text()))
            attempts.append(attempt)
            log.write(json.dumps(asdict(attempt)) + "\n")
            log.flush()
        for index in range(len(attempts), iterations):
            # A provider limit makes every later session fail in seconds. Stopping
            # keeps the log from filling with attempts that measured nothing, and the
            # stop itself is the measurement a limits run is after.
            if patience and index >= patience and not any(a.ladder_improved for a in attempts[-patience:]):
                (workdir / "stopped.json").write_text(json.dumps(
                    {"stopped_at_index": index, "reason": f"{patience} consecutive rounds without a Ladder improvement"},
                    indent=2) + "\n")
                break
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
                attempt.null_replicate = null_replicate
                attempts.append(attempt)
                log.write(json.dumps(asdict(attempt)) + "\n")
                log.flush()
                continue
            agent_seconds = time.time() - agent_started

            candidate = workdir / f"candidate_{index:04d}.py"
            with candidate.open("x") as handle:  # never overwrite a kept candidate
                handle.write(code)
            sha = code_sha256(code)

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
                attempt.null_replicate, attempt.code_sha256 = null_replicate, sha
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
                attempt.null_replicate, attempt.code_sha256 = null_replicate, sha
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
            )
            attempt.null_replicate, attempt.code_sha256 = null_replicate, sha
            if attempt.ladder_improved:
                attempt.ladder_losses_sha256 = save_ladder_best(workdir, index, ladder.best_losses)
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
