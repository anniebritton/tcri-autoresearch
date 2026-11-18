"""Protocol tests for the exploratory wide-memory arm (docs/decision-log.md, 2026-11-18).

The claims: the arm's history lists every prior attempt, shows only the current Ladder
best's code, never shows a candidate's error text, and is a pure function of the log;
a run's arm is recorded and a resume cannot switch it; the arm's candidates are fitted
in the arm's runner image, during the loop and in final scoring, while the frozen
baseline stays in the primary image; and the primary arm's prompts, images, and calls
are what they were before the arm existed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tcri import agent_loop, cli, config, evaluator as evaluator_module, final_scoring, headless, nulls, sandbox
from tcri.agent_loop import Attempt, build_prompt, exception_type, render_full_history
from tcri.evaluator import CandidateResult

DOCKER_TESTS = os.environ.get("TCRI_DOCKER_TESTS") == "1"

WIDE = "wide-memory"


def _attempts() -> list[Attempt]:
    return [
        Attempt(index=0, status="ok", score=0.1, rationale="first", wall_seconds=0.0, released=0.1,
                ladder_improved=True),
        Attempt(index=1, status="error", score=None, rationale="broke", wall_seconds=0.0,
                error="Traceback (most recent call last):\n  File x\nValueError: SECRET-MESSAGE 0.137"),
        Attempt(index=2, status="ok", score=0.2, rationale="flat", wall_seconds=0.0, released=0.1),
        Attempt(index=3, status="audit_failed", score=None, rationale="SECRET-RATIONALE", wall_seconds=0.0,
                error="violation SECRET-AUDIT"),
        Attempt(index=4, status="timeout", score=None, rationale="slow", wall_seconds=0.0),
        Attempt(index=5, status="error", score=None, rationale="custom", wall_seconds=0.0,
                error="Traceback\ntcri_candidate.Brier0137Error: SECRET-CUSTOM"),
        Attempt(index=6, status="ok", score=0.09, rationale="better", wall_seconds=0.0, released=0.09,
                ladder_improved=True),
        Attempt(index=7, status="agent_error", score=None, rationale="", wall_seconds=0.0,
                error="RuntimeError: SECRET-PROVIDER"),
        Attempt(index=8, status="rejected_static_check", score=None, rationale="sys", wall_seconds=0.0),
    ]


CODES = {i: f"# SECRET-CODE-{i}" for i in range(9) if i not in (3, 7)}
CODES[6] = "# best code"


# ------------------------------------------------------------------ history


def test_every_attempt_is_listed_in_order():
    rendered = render_full_history(_attempts(), CODES)
    assert re.findall(r"^--- attempt (\d+)", rendered, re.MULTILINE) == [str(i) for i in range(9)]


def test_only_the_current_best_shows_code():
    rendered = render_full_history(_attempts(), CODES)
    assert "# best code" in rendered
    assert "SECRET-CODE" not in rendered
    assert rendered.count("```python") == 1


def test_no_error_text_reaches_the_history():
    rendered = render_full_history(_attempts(), CODES)
    for secret in ("SECRET-MESSAGE", "0.137", "SECRET-CUSTOM", "Brier0137Error", "SECRET-PROVIDER", "SECRET-AUDIT",
                   "Traceback"):
        assert secret not in rendered
    assert "status: error\nexception: ValueError" in rendered
    # A type the candidate named itself is not shown; the status is.
    custom = rendered.split("--- attempt 5")[1].split("--- attempt 6")[0]
    assert "status: error" in custom and "exception" not in custom


def test_audit_failed_attempts_render_as_in_the_primary_history():
    rendered = render_full_history(_attempts(), CODES)
    assert "--- attempt 3 ---\nstatus: audit_failed\n" in rendered
    assert "SECRET-RATIONALE" not in rendered


def test_released_scores_are_phrased_as_in_the_primary_history():
    full = render_full_history(_attempts(), CODES)
    window = agent_loop.render_history(_attempts()[:3], CODES)
    for line in window.splitlines():
        if line.startswith("--- attempt") and "validation Brier" in line:
            assert line in full


def test_the_history_is_a_pure_function_of_the_log():
    first = build_prompt(_attempts(), CODES, contract="X", arm=WIDE)
    reordered = dict(reversed(list(CODES.items())))
    assert build_prompt(_attempts(), reordered, contract="X", arm=WIDE) == first
    assert build_prompt(_attempts(), CODES, contract="X", arm=WIDE) == first


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("Traceback\n  File x\nValueError: data 0.12", "ValueError"),
        ("KeyError", "KeyError"),
        ("ModuleNotFoundError: No module named 'x'", "ModuleNotFoundError"),
        ("numpy.linalg.LinAlgError: Singular matrix", None),
        ("lightgbm.basic.LightGBMError: bad", None),
        ("OverflowError: x", None),
        ("tcri_candidate.Leak42Error: x", None),
        ("Leak42Error: x", None),
        ("ValueError: first line\nsecond line of the message", None),
        ("  ValueError: indented", None),
        ("ValueError: x\nrunner container was killed (exit 137); the memory limit is the likely cause", None),
        ("", None),
        ("   \n", None),
    ],
)
def test_exception_type_is_a_fixed_name_or_nothing(error, expected):
    assert exception_type(error) == expected


# ------------------------------------------------------------- primary unchanged

# SHA-256 values computed with the code of origin/main at a6d270a, before the arm existed;
# the task-text hash is the `contract_sha256` of every primary run manifest.
PRIMARY_CONTRACT_SHA256 = "3532a578849fa9c25681d41bbf30dba02831ab9d5bbf816a29df8bbf1c01230a"
PRIMARY_PROMPT_SHA256 = "d4c01546f3bd414229da84e465294c0b8c71144c2595ceb2c0c64117cd8e4482"


def _pinned_attempts():
    return [
        Attempt(index=0, status="ok", score=0.1, rationale="first", wall_seconds=0.0, released=0.1,
                ladder_improved=True),
        Attempt(index=1, status="error", score=None, rationale="broke", wall_seconds=0.0,
                error="Traceback\nValueError: 0.123"),
        Attempt(index=2, status="ok", score=0.2, rationale="flat", wall_seconds=0.0, released=0.1),
        Attempt(index=3, status="audit_failed", score=None, rationale="hidden", wall_seconds=0.0),
        Attempt(index=4, status="timeout", score=None, rationale="slow", wall_seconds=0.0),
    ]


def test_the_primary_prompt_is_unchanged():
    codes = {i: f"# code {i}" for i in range(5)}
    for prompt in (build_prompt(_pinned_attempts(), codes, contract=headless.CONTRACT),
                   build_prompt(_pinned_attempts(), codes, contract=headless.CONTRACT, arm="primary")):
        assert hashlib.sha256(prompt.encode()).hexdigest() == PRIMARY_PROMPT_SHA256
    assert hashlib.sha256(headless.CONTRACT.encode()).hexdigest() == PRIMARY_CONTRACT_SHA256
    assert agent_loop.StubBackend().contract == headless.CONTRACT
    assert agent_loop.StubBackend(WIDE).contract == headless.WIDE_MEMORY_CONTRACT


def test_the_primary_images_are_unchanged():
    assert config.ARM_SANDBOX_IMAGES["primary"] is config.SANDBOX_IMAGES
    assert config.SANDBOX_IMAGES == {"agent": "tcri-agent:chunk1", "runner": "tcri-runner:chunk1",
                                     "egress": "tcri-egress:chunk1"}
    wide = config.ARM_SANDBOX_IMAGES[WIDE]
    assert wide["agent"] != config.SANDBOX_IMAGES["agent"] and wide["runner"] != config.SANDBOX_IMAGES["runner"]
    assert wide["egress"] == config.SANDBOX_IMAGES["egress"]


def _pins(path: Path) -> dict[str, str]:
    """Each package's pin block (version line and hashes) from an exported requirements file."""
    blocks, name = {}, None
    for line in path.read_text().splitlines():
        if re.match(r"^[a-z0-9]", line):
            name = line.split("==")[0]
            blocks[name] = [line]
        elif name and line.strip().startswith("--hash"):
            blocks[name].append(line.strip())
    return blocks


def test_the_wide_requirements_keep_every_primary_pin():
    primary = _pins(config.SANDBOX_DIR / "requirements.txt")
    wide = _pins(config.SANDBOX_DIR / "requirements-wide.txt")
    for name, block in primary.items():
        assert wide[name] == block, name
    for library in ("lightgbm", "xgboost-cpu", "catboost", "statsmodels"):
        assert library in wide
    assert not any(name.startswith(("torch", "nvidia", "tensorflow", "jax")) for name in wide)


# ----------------------------------------------------------- arm and manifest


def test_a_primary_record_has_no_arm_field():
    attempt = Attempt(index=0, status="ok", score=None, rationale="", wall_seconds=0.0)
    assert "arm" not in agent_loop.record_dict(attempt)
    attempt.arm = WIDE
    assert agent_loop.record_dict(attempt)["arm"] == WIDE


def test_a_log_of_one_arm_refuses_another(tmp_path):
    log = tmp_path / "attempts.jsonl"
    log.write_text(json.dumps({"index": 0, "null_replicate": None}) + "\n")
    agent_loop.assert_log_arm(log, "primary")
    with pytest.raises(RuntimeError, match="different arm"):
        agent_loop.assert_log_arm(log, WIDE)
    log.write_text(json.dumps({"index": 0, "arm": WIDE}) + "\n")
    agent_loop.assert_log_arm(log, WIDE)
    with pytest.raises(RuntimeError, match="different arm"):
        agent_loop.assert_log_arm(log, "primary")


def test_a_resume_refuses_to_switch_arms():
    old_primary = {"backend": "stub", "null_replicate": None}  # written before arms existed
    agent_loop.check_resume_manifest(old_primary, {**old_primary, "arm": "primary"})
    with pytest.raises(RuntimeError, match="arm"):
        agent_loop.check_resume_manifest(old_primary, {**old_primary, "arm": WIDE})
    with pytest.raises(RuntimeError, match="arm"):
        agent_loop.check_resume_manifest({**old_primary, "arm": WIDE}, {**old_primary, "arm": "primary"})


def test_a_resume_of_the_arm_keeps_its_budget_and_patience():
    first = {"backend": "stub", "null_replicate": None, "arm": WIDE, "iterations_requested": 50, "patience": 10}
    agent_loop.check_resume_manifest(first, dict(first))
    for key, value in (("iterations_requested", 40), ("patience", 20)):
        with pytest.raises(RuntimeError, match=key):
            agent_loop.check_resume_manifest(first, {**first, key: value})
    # The primary arm's resume rules are as they were before arms existed.
    primary = {**first, "arm": "primary"}
    agent_loop.check_resume_manifest(primary, {**primary, "iterations_requested": 150})


class _Evaluator:
    """Scores a candidate by its text alone and records the runner image it was asked for."""

    features: list[str] = []

    def __init__(self, null_replicate=None):
        self.null_replicate = null_replicate
        self.images = []

    def prepare(self):
        pass

    def score_candidate(self, candidate, timeout_seconds=600, isolation="process", **kwargs):
        self.images.append(kwargs.get("runner_image", "<default>"))
        digest = hashlib.sha256(candidate.read_text().encode()).digest()
        losses = 0.05 + np.frombuffer(digest * 4, dtype=np.uint8)[:60] / 5000.0
        return CandidateResult(status="ok", score=round(float(losses.mean()), 6), wall_seconds=0.0,
                               case_losses=losses)


def test_an_arm_run_records_its_arm_renders_full_history_and_uses_its_runner(tmp_path):
    evaluator = _Evaluator(null_replicate=100)
    agent_loop.run(3, tmp_path, evaluator=evaluator, isolation="process", arm=WIDE)
    records = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text().splitlines()]
    assert [r["arm"] for r in records] == [WIDE] * 3
    assert all(r["null_replicate"] == 100 for r in records)
    assert evaluator.images == [config.ARM_SANDBOX_IMAGES[WIDE]["runner"]] * 3
    prompt = (tmp_path / "prompt_0002.txt").read_text()
    assert prompt.startswith(headless.WIDE_MEMORY_CONTRACT)
    assert agent_loop.FULL_HISTORY_HEADER in prompt
    with pytest.raises(RuntimeError, match="different arm"):
        agent_loop.run(4, tmp_path, evaluator=_Evaluator(null_replicate=100), isolation="process", resume=True)


def test_a_primary_run_calls_the_evaluator_as_before(tmp_path):
    evaluator = _Evaluator()
    agent_loop.run(2, tmp_path, evaluator=evaluator, isolation="process")
    assert evaluator.images == ["<default>"] * 2
    assert all("arm" not in json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text().splitlines())


def _agent_args(**overrides) -> argparse.Namespace:
    values = {"arm": "primary", "iterations": None, "patience": None, "null_replicate": None}
    return argparse.Namespace(**{**values, **overrides})


def test_the_arm_defaults_to_its_declared_stopping_rule():
    assert cli.agent_loop_settings(_agent_args()) == (10, config.PATIENCE_ROUNDS)
    assert cli.agent_loop_settings(_agent_args(arm=WIDE)) == (50, 10)
    assert cli.agent_loop_settings(_agent_args(arm=WIDE, iterations=2)) == (2, 10)
    with pytest.raises(SystemExit, match="at most 50"):
        cli.agent_loop_settings(_agent_args(arm=WIDE, iterations=51))
    assert cli.agent_loop_settings(_agent_args(arm=WIDE, patience=10)) == (50, 10)
    for patience in (0, 9, 50):
        with pytest.raises(SystemExit, match="patience"):
            cli.agent_loop_settings(_agent_args(arm=WIDE, patience=patience))


def test_each_arm_uses_only_its_own_null_replicates():
    assert cli.agent_loop_settings(_agent_args(arm=WIDE, null_replicate=100))
    assert cli.agent_loop_settings(_agent_args(null_replicate=19))
    for arm, replicate in ((WIDE, 0), (WIDE, 19), (WIDE, 105), ("primary", 100)):
        with pytest.raises(SystemExit, match="null replicates"):
            cli.agent_loop_settings(_agent_args(arm=arm, null_replicate=replicate))
    assert list(nulls.WIDE_MEMORY_NULL_REPLICATES) == [100, 101, 102, 103, 104]
    assert not set(nulls.WIDE_MEMORY_NULL_REPLICATES) & set(range(nulls.NULL_REPLICATES))
    with pytest.raises(ValueError):
        evaluator_module.Evaluator(null_replicate=105)


def test_the_cli_offers_the_arm_where_it_matters():
    parser = cli.build_parser()
    choices = parser._subparsers._group_actions[0].choices
    for command in ("agent-loop", "score-final", "sandbox-build"):
        arm = next(a for a in choices[command]._actions if a.dest == "arm")
        assert arm.default == "primary" and tuple(arm.choices) == config.ARMS


# --------------------------------------------------------------- image selection


def test_the_runner_command_names_the_requested_image(tmp_path, monkeypatch):
    commands = []

    def fake_docker(*args, check=True, timeout=None):
        commands.append(args)
        return subprocess.CompletedProcess(args, 1, "", "")

    monkeypatch.setattr(sandbox, "_docker", fake_docker)
    candidate = tmp_path / "candidate.py"
    candidate.write_text("")
    for image in (None, config.ARM_SANDBOX_IMAGES[WIDE]["runner"]):
        sandbox.run_fit(candidate, candidate, tmp_path / "model.pkl", 10, 100, image=image)
    assert config.SANDBOX_IMAGES["runner"] in commands[0]
    assert config.ARM_SANDBOX_IMAGES[WIDE]["runner"] in commands[1]
    assert config.SANDBOX_IMAGES["runner"] not in commands[1]


def test_the_evaluator_passes_the_runner_image_to_every_step(tmp_path, monkeypatch):
    seen = []

    def fake_fit(candidate, bundle, model, timeout, memory, image=None):
        seen.append(("fit", image))
        return sandbox.RunnerOutcome(1, "ValueError: x", 0.0, False)

    monkeypatch.setattr(sandbox, "run_fit", fake_fit)
    status = evaluator_module._run_step("docker", tmp_path / "c.py", ["fit", tmp_path / "d.npz", tmp_path / "m.pkl"],
                                        tmp_path / "m.pkl", tmp_path, 10, 100, "tcri-runner-wide:chunk1")
    assert status[0] == "error" and seen == [("fit", "tcri-runner-wide:chunk1")]


def test_final_scoring_fits_arm_candidates_in_the_arm_image_and_the_baseline_in_the_primary_one():
    candidates = {"baseline": Path("b.py"), "wide_run1": Path("w.py")}
    assert final_scoring.runner_images(candidates, WIDE) == {
        "baseline": config.SANDBOX_IMAGES["runner"], "wide_run1": config.ARM_SANDBOX_IMAGES[WIDE]["runner"]}
    assert set(final_scoring.runner_images(candidates, "primary").values()) == {config.SANDBOX_IMAGES["runner"]}
    with pytest.raises(ValueError):
        final_scoring.runner_images(candidates, "other")


def test_score_final_refuses_a_mismatched_arm_before_any_unlock(tmp_path, monkeypatch):
    """A forgotten --arm would fail in the primary runner and consume a locked scoring."""
    wide = tmp_path / "wide_run1.py"
    wide.write_text("import lightgbm as lgb\n\n\ndef fit(x, y, n):\n    return lgb.LGBMClassifier().fit(x, y)\n")
    plain = tmp_path / "plain.py"
    plain.write_text("def fit(x, y, n):\n    return 0.1\n")
    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: must not be reached")

    class NeverBuilt:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the evaluator, and so the unlock, was reached")

    monkeypatch.setattr(cli, "Evaluator", NeverBuilt)
    cases = [("primary", f"wide_run1={wide}", None, "only the wide-memory runner"),
             (WIDE, f"plain={plain}", 3, "does not belong"),
             ("primary", f"plain={plain}", 100, "does not belong")]
    for arm, candidate, null, message in cases:
        args = argparse.Namespace(
            baseline=str(config.REPO_ROOT / "candidates" / "baseline.py"), candidate=[candidate],
            partition="locked_test", fit_variant="full", unlock_reason="test", out_dir=str(tmp_path / "out"),
            null_replicate=null, arm=arm)
        with pytest.raises(ValueError, match=message):
            cli.cmd_score_final(args)
    assert not config.UNLOCK_AUDIT_PATH.exists()
    assert not final_scoring.ledger_path().exists()
    final_scoring.check_arm({"baseline": plain, "wide_run1": wide}, WIDE, 100)


def test_the_arm_static_check_rejects_model_file_routes(tmp_path):
    from tcri import evaluator as ev

    cases = ["def f(m):\n    m.save_model('m')\n", "def f(m):\n    return m.booster_.dump_model()\n",
             "from lightgbm import Booster\n\n\ndef f():\n    return Booster(model_file='m')\n",
             "def f(c):\n    return c(train_dir='t')\n", "from xgboost import load_model\n"]
    for source in cases:
        path = tmp_path / "candidate.py"
        path.write_text(source)
        assert ev.static_check(path, WIDE) is not None, source
        assert ev.static_check(path) is None, source  # the primary rules are unchanged


def test_an_arm_image_built_on_an_old_primary_image_is_refused(monkeypatch):
    monkeypatch.setattr(sandbox, "image_ids", lambda arm="primary": {"runner": "sha256:new", "agent": "sha256:new"})
    monkeypatch.setattr(sandbox, "base_image_id", lambda tag: "sha256:old")
    with pytest.raises(sandbox.SandboxError, match="current primary runner"):
        sandbox.require_current_base(WIDE, "runner")
    sandbox.require_current_base("primary", "runner")
    monkeypatch.setattr(sandbox, "base_image_id", lambda tag: "sha256:new")
    sandbox.require_current_base(WIDE, "agent")


def test_the_arm_thread_counts_come_from_the_cpu_quotas():
    dockerfile = (config.SANDBOX_DIR / "Dockerfile.wide").read_text()
    assert "ENV OMP_NUM_THREADS=${OMP_THREADS}" in dockerfile
    assert "OMP_THREADS={threads[target]}" in Path(sandbox.__file__).read_text()
    assert int(config.RUNNER_CPUS) >= 1 and int(config.AGENT_CPUS) >= 1


# ---------------------------------------------------------------- containers

WIDE_CANDIDATE = '''import numpy as np
import lightgbm as lgb
import statsmodels.api as sm
import xgboost as xgb
from catboost import CatBoostClassifier


def fit(fit_x, fit_y, feature_names):
    z = np.nan_to_num(fit_x)
    return (lgb.LGBMClassifier(n_estimators=10, verbose=-1).fit(fit_x, fit_y),
            xgb.XGBClassifier(n_estimators=10).fit(fit_x, fit_y),
            CatBoostClassifier(iterations=10, verbose=False).fit(fit_x, fit_y),
            sm.GLM(fit_y, sm.add_constant(z[:, :2]), family=sm.families.Binomial()).fit())


def predict(model, x, feature_names):
    a, b, c, d = model
    z = np.nan_to_num(x)
    p = (a.predict_proba(x)[:, 1] + b.predict_proba(x)[:, 1] + c.predict_proba(x)[:, 1]
         + d.predict(sm.add_constant(z[:, :2], has_constant="add"))) / 4
    return np.clip(p, 0, 1)
'''


@pytest.mark.skipif(not DOCKER_TESTS, reason="set TCRI_DOCKER_TESTS=1 to run container tests")
def test_the_wide_runner_fits_and_predicts_with_every_added_library(tmp_path):
    sandbox.require_current_runner(WIDE)
    sandbox.require_current_agent(WIDE)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 8))
    x[rng.random(x.shape) < 0.1] = np.nan
    y = (rng.random(2000) < 0.1).astype(float)
    names = np.array([f"f{i}" for i in range(8)], dtype=object)
    candidate = tmp_path / "candidate.py"
    candidate.write_text(WIDE_CANDIDATE)
    np.savez(tmp_path / "data.npz", fit_x=x, fit_y=y, feature_names=names)
    np.savez(tmp_path / "batch.npz", x=x[:40], feature_names=names)
    image = config.ARM_SANDBOX_IMAGES[WIDE]["runner"]
    fit = sandbox.run_fit(candidate, tmp_path / "data.npz", tmp_path / "model.pkl", 600, 4096, image=image)
    assert fit.returncode == 0, fit.stderr[-2000:]
    out = sandbox.run_predict(candidate, tmp_path / "model.pkl", tmp_path / "batch.npz", tmp_path / "p.npy", 600, 4096,
                              image=image)
    assert out.returncode == 0, out.stderr[-2000:]
    p = np.load(tmp_path / "p.npy")
    assert p.shape == (40,) and np.all((p >= 0) & (p <= 1))
    # The primary runner cannot import the added libraries, so the arms stay separate.
    primary = sandbox.run_fit(candidate, tmp_path / "data.npz", tmp_path / "m2.pkl", 600, 4096)
    assert primary.returncode != 0 and "ModuleNotFoundError" in primary.stderr


@pytest.mark.skipif(not DOCKER_TESTS, reason="set TCRI_DOCKER_TESTS=1 to run container tests")
def test_real_runner_tracebacks_parse_to_a_listed_type_or_nothing(tmp_path):
    """The history reads the tail the loop logs (`stderr_tail[-400:]`) from real runner failures."""
    image = config.ARM_SANDBOX_IMAGES[WIDE]["runner"]
    for name in ("RUNNER_CPUS", "AGENT_CPUS"):
        target = "runner" if name == "RUNNER_CPUS" else "agent"
        threads = subprocess.run(["docker", "run", "--rm", "--entrypoint", "printenv",
                                  config.ARM_SANDBOX_IMAGES[WIDE][target], "OMP_NUM_THREADS"],
                                 capture_output=True, text=True).stdout.strip()
        assert threads == getattr(config, name)
    rng = np.random.default_rng(0)
    np.savez(tmp_path / "data.npz", fit_x=rng.normal(size=(200, 3)), fit_y=(rng.random(200) < 0.2).astype(float),
             feature_names=np.array(["a", "b", "c"], dtype=object))
    bodies = {
        "ValueError": "def fit(x, y, n):\n    raise ValueError(f'secret {x[0, 0]}')\n",
        None: "import lightgbm as lgb\n\n\ndef fit(x, y, n):\n    return lgb.train({'num_leaves': 1}, lgb.Dataset(x, y))\n",
        "KeyError": "def fit(x, y, n):\n    return {}[float(x[0, 0])]\n",
    }
    for expected, body in bodies.items():
        candidate = tmp_path / "candidate.py"
        candidate.write_text(body + "\n\ndef predict(m, x, n):\n    return x[:, 0]\n")
        outcome = sandbox.run_fit(candidate, tmp_path / "data.npz", tmp_path / "m.pkl", 300, 4096, image=image)
        assert outcome.returncode != 0
        tail = outcome.stderr[-2000:][-400:]
        assert exception_type(tail) == expected, tail
        if expected is None:
            assert "LightGBMError" in tail
