"""Protocol tests for the agent-arm sandbox and the transcript audit.

The audit tests run anywhere. The container tests need Docker and the built images
(`tcri sandbox-build`); they skip otherwise, and a skip is not a pass.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tcri import config, sandbox, transcript_audit
from tcri.agent_loop import START_CANDIDATE, Attempt, render_history, starting_code
from tcri.evaluator import static_check
from tcri.headless import SMOKE_TEST, smoke_fixture

# ------------------------------------------------------------------ transcript audit


def _init(**overrides) -> dict:
    event = {
        "type": "system",
        "subtype": "init",
        "cwd": "/work",
        "session_id": "s-1",
        "tools": ["Bash", "Read", "Edit", "Write", "Glob", "Grep"],
        "mcp_servers": [],
        "model": "claude-opus-5-5",
        "permissionMode": "bypassPermissions",
        "apiKeySource": "none",
        "claude_code_version": "2.1.285",
    }
    event.update(overrides)
    return event


def _call(name: str, **payload) -> dict:
    return {
        "type": "assistant",
        "message": {"model": "claude-opus-5-5", "content": [{"type": "tool_use", "name": name, "input": payload}]},
    }


RESULT = {"type": "result", "subtype": "success", "num_turns": 3, "total_cost_usd": 0.1, "usage": {}}


def _audit(*events: dict) -> transcript_audit.AuditResult:
    text = "\n".join(json.dumps(e) for e in events)
    return transcript_audit.audit(transcript_audit.parse_events(text))


def test_clean_transcript_passes():
    result = _audit(
        _init(),
        _call("Read", file_path="/work/candidate.py"),
        _call("Edit", file_path="candidate.py", old_string="a", new_string="b"),
        _call("Bash", command="python smoke_test.py"),
        RESULT,
    )
    assert result.passed, result.violations


@pytest.mark.parametrize(
    "event",
    [
        _call("Read", file_path="/Users/someone/Documents/cases.parquet"),
        _call("Read", file_path="/work/../etc/passwd"),
        _call("Glob", pattern="**/*.parquet", path="/"),
        _call("WebSearch", query="HURDAT2 2018"),
        _call("WebFetch", url="https://www.nhc.noaa.gov/data/hurdat/"),
        _call("Bash", command="curl -s https://www.nhc.noaa.gov/data/hurdat/"),
        _call("Bash", command="pip install xgboost"),
        _call("Bash", command="python -m pip install xgboost"),
        # Routes found by the adversarial review of the first sandbox commit.
        _call("Read", file_path="../../etc/passwd"),
        _call("Write", file_path=".claude/settings.json", content="{}"),
        _call("Bash", command="claude -p 'search the web for HURDAT2'"),
        _call("Bash", command="/opt/claude/bin/claude -p hi"),
        _call("Bash", command="echo $(node -e 1)"),
        _call("Bash", command="cat /proc/1/environ"),
        _call("Bash", command="tr '\\0' ' ' < /proc/self/environ"),
        _call("Bash", command="mkdir -p .claude && echo '{}' > .claude/settings.json"),
        _call("Task", prompt="look around", subagent_type="general-purpose"),
        _call("Skill", skill="anything"),
    ],
)
def test_each_escape_route_fails_the_audit(event):
    """With no refusal in the transcript the call ran, so the iteration fails; the hook refuses each one."""
    assert not _audit(_init(), event, RESULT).passed
    block = event["message"]["content"][0]
    assert transcript_audit.rules.refusals(block["name"], block["input"])


@pytest.mark.parametrize(
    "command",
    [
        "pip list",
        "python -m pip show scikit-learn",
        "grep -n requests candidate.py",
        "uv=3 python smoke_test.py",
        "python -c 'import sklearn; print(sklearn.__version__)'",
        "cat /proc/cpuinfo | head",
    ],
)
def test_ordinary_inspection_does_not_fail_the_audit(command):
    assert transcript_audit.rules.refusals("Bash", {"command": command}) == []
    result = _audit(_init(), _call("Bash", command=command), RESULT)
    assert result.passed, result.violations


# ------------------------------------------------------------------ boundary hook

HOOK = config.SANDBOX_DIR / "boundary_hook.py"


def _hook(stdin: str) -> subprocess.CompletedProcess:
    return subprocess.run(["python3", "-I", str(HOOK)], input=stdin, capture_output=True, text=True)


def _refusal(tool_use_id: str, tool: str, reason: str) -> dict:
    """A refused call's result, in the format Claude Code returned in a real session."""
    text = (f"PreToolUse:{tool} hook error: [python3 -I /opt/tcri/boundary_hook.py]: "
            f"{transcript_audit.rules.MARKER} Refused: {reason}.")
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True, "content": text}]}}


def _call_with_id(tool_use_id: str, name: str, **payload) -> dict:
    event = _call(name, **payload)
    event["message"]["content"][0]["id"] = tool_use_id
    return event


def test_hook_refuses_with_exit_2_and_allows_ordinary_calls():
    refused = _hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": "curl -s https://example.com"}}))
    assert refused.returncode == 2 and transcript_audit.rules.MARKER in refused.stderr
    allowed = _hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": "python smoke_test.py"}}))
    assert allowed.returncode == 0 and allowed.stderr == ""
    edit = _hook(json.dumps({"tool_name": "Edit", "tool_input": {"file_path": "/work/candidate.py"}}))
    assert edit.returncode == 0


def test_hook_fails_closed_on_a_call_it_cannot_read():
    """Any exit status other than 2 lets the call run, so an unreadable call is refused."""
    for stdin in ("not json", "[]", ""):
        result = _hook(stdin)
        assert result.returncode == 2, stdin


def test_hook_refuses_a_command_too_long_to_scan_within_its_timeout():
    """A call whose hook times out runs, so a pathological command is refused, not scanned."""
    import time

    started = time.time()
    result = _hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": "pip " * 40000 + "; curl x"}}))
    assert result.returncode == 2 and time.time() - started < 5


@pytest.mark.parametrize(
    "name, payload",
    [
        ("Read", {"file_path": "~/.claude.json"}),
        ("Glob", {"pattern": "x*/../../etc/*"}),
        ("Glob", {"pattern": "/**/*.parquet"}),
    ],
)
def test_review_routes_are_refused(name, payload):
    assert transcript_audit.rules.refusals(name, payload)


def test_a_refused_call_is_recorded_and_the_session_passes():
    result = _audit(
        _init(),
        _call_with_id("t1", "Bash", command="curl -s https://example.com"),
        _refusal("t1", "Bash", "shell command runs 'curl'"),
        _call_with_id("t2", "Read", file_path="/etc/hostname"),
        _refusal("t2", "Read", "Read path outside /work: /etc/hostname"),
        RESULT,
    )
    assert result.passed, result.violations
    assert len(result.refused) == 2


def test_each_refused_call_is_one_entry_with_its_command():
    command = "curl x; cat /proc/1/environ"
    result = _audit(_init(), _call_with_id("t1", "Bash", command=command), _refusal("t1", "Bash", "two"), RESULT)
    assert len(result.refused) == 1 and command in result.refused[0]


def test_a_rule_breaking_call_that_ran_fails_even_if_its_output_mentions_the_marker():
    marker = transcript_audit.rules.MARKER
    ran = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": False, "content": f"{marker} Refused"}]}}
    errored = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": f"Exit code 1\n{marker}"}]}}
    for answer in (ran, errored):
        result = _audit(_init(), _call_with_id("t1", "Bash", command="curl x"), answer, RESULT)
        assert not result.passed and not result.refused


def test_python_networking_is_noted_not_failed():
    """No route and no credential exist, so this is recorded rather than lost as an iteration."""
    result = _audit(_init(), _call("Bash", command="python -c 'import urllib.request'"), RESULT)
    assert result.passed
    assert any("urllib" in note for note in result.notes)


def test_session_configuration_is_audited():
    assert not _audit(_init(cwd="/home/agent"), RESULT).passed
    assert not _audit(_init(mcp_servers=[{"name": "outlook"}]), RESULT).passed
    assert not _audit(_init(tools=["Bash", "WebSearch"]), RESULT).passed
    assert not _audit(_init(tools=["Bash", "Task"]), RESULT).passed
    assert not _audit(_init()).passed, "a session with no result event must not pass"
    assert not _audit(RESULT).passed, "a session with no init event must not pass"


def test_metadata_records_resolved_model_and_cost():
    events = transcript_audit.parse_events(
        "\n".join(json.dumps(e) for e in [_init(), _call("Bash", command="ls"), RESULT])
    )
    meta = transcript_audit.session_metadata(events)
    assert meta["resolved_models"] == ["claude-opus-5-5"]
    assert meta["claude_code_version"] == "2.1.285"
    assert meta["total_cost_usd"] == 0.1


# ------------------------------------------------------------------ starting file


def test_starting_code_is_ladder_best_else_the_starting_stub():
    assert starting_code([], {}) == START_CANDIDATE.read_text()
    assert START_CANDIDATE.read_text() != (config.REPO_ROOT / "candidates" / "baseline.py").read_text(), \
        "the frozen baseline is the estimand's reference and must not be the agent's starting file"
    attempts = [
        Attempt(index=0, status="ok", score=0.07, rationale="", wall_seconds=0, released=0.07, ladder_improved=True),
        Attempt(index=1, status="ok", score=0.05, rationale="", wall_seconds=0, released=0.05, ladder_improved=True),
        Attempt(index=2, status="audit_failed", score=None, rationale="", wall_seconds=0),
        Attempt(index=3, status="ok", score=0.0499, rationale="", wall_seconds=0, released=0.05),
    ]
    codes = {0: "zero", 1: "one", 3: "three"}
    assert starting_code(attempts, codes) == "one", "a raw improvement the Ladder did not release is not the best"


def test_estimand_side_tools_use_the_frozen_baseline_not_the_starting_stub():
    from tcri import split_demo
    from tcri.cli import build_parser

    baseline = config.REPO_ROOT / "candidates" / "baseline.py"
    parser = build_parser()
    assert Path(parser.parse_args(["score-final", "--partition", "validation"]).baseline) == baseline
    assert Path(parser.parse_args(["floor-simulation"]).candidate) == baseline
    assert split_demo.BASELINE == baseline


def test_starting_stub_predicts_the_fitting_event_frequency(tmp_path):
    """The stub meets the contract, survives pickling, and fits nothing beyond the base rate."""
    spec = importlib.util.spec_from_file_location("tcri_start_stub", START_CANDIDATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(0)
    fit_x, fit_y = rng.normal(size=(200, 5)), (rng.random(200) < 0.1).astype(float)
    model = pickle.loads(pickle.dumps(module.fit(fit_x, fit_y, [f"f{i}" for i in range(5)])))
    predictions = np.asarray(module.predict(model, rng.normal(size=(7, 5)), [f"f{i}" for i in range(5)]))
    assert predictions.shape == (7,)
    assert np.allclose(predictions, fit_y.mean())
    assert static_check(START_CANDIDATE) is None


def test_audit_failed_attempts_show_nothing_to_later_sessions():
    attempts = [
        Attempt(index=0, status="ok", score=0.07, rationale="ordinary change", wall_seconds=0,
                released=0.07, ladder_improved=True),
        Attempt(index=1, status="audit_failed", score=None, rationale="SECRET-FINDING", wall_seconds=0),
    ]
    rendered = render_history(attempts, {0: "# zero", 1: "# SECRET-CODE"})
    assert "SECRET-FINDING" not in rendered
    assert "SECRET-CODE" not in rendered
    assert "audit_failed" in rendered


def test_returned_files_are_read_without_following_links(tmp_path):
    target = tmp_path / "host-secret.txt"
    target.write_text("secret")
    (tmp_path / "link").symlink_to(target)
    assert sandbox.read_returned_file(tmp_path / "link", 1024) is None
    import os

    os.mkfifo(tmp_path / "fifo")
    assert sandbox.read_returned_file(tmp_path / "fifo", 1024) is None
    (tmp_path / "big").write_bytes(b"x" * 2048)
    assert sandbox.read_returned_file(tmp_path / "big", 1024) is None
    (tmp_path / "ok").write_bytes(b"fine")
    assert sandbox.read_returned_file(tmp_path / "ok", 1024) == b"fine"
    assert sandbox.read_returned_file(tmp_path / "missing", 1024) is None


def test_smoke_fixture_carries_no_study_values():
    fixture = smoke_fixture(7)
    assert fixture["fit_x"].shape == (config.SMOKE_FIT_ROWS, 7)
    assert fixture["val_x"].shape == (config.SMOKE_VAL_ROWS, 7)
    again = smoke_fixture(7)
    assert np.array_equal(fixture["fit_y"], again["fit_y"]), "fixture is deterministic"


# ------------------------------------------------------------------ containers


def _images_available() -> bool:
    try:
        sandbox.image_ids()
        return True
    except (sandbox.SandboxError, FileNotFoundError):
        return False


# Container tests start containers, and some reach the network through the egress
# proxy, so they run only when asked for (see conftest.py). Docker is not even queried
# otherwise.
OPTED_IN = os.environ.get("TCRI_DOCKER_TESTS") == "1"
docker = pytest.mark.skipif(
    not (OPTED_IN and _images_available()), reason="set TCRI_DOCKER_TESTS=1 with the sandbox images built"
)
# Runner tests need an image built from this checkout's runner; a stale image is reported
# by `sandbox.require_current_runner` wherever scoring would use it.
runner = pytest.mark.skipif(
    not (OPTED_IN and _images_available() and sandbox.runner_is_current()),
    reason="set TCRI_DOCKER_TESTS=1 with a runner image built from this candidate_runner.py",
)


def _agent_shell(script: str, network: str = config.SANDBOX_NETWORK, proxy: bool = True) -> subprocess.CompletedProcess:
    sandbox.ensure_egress()
    scratch = sandbox.new_scratch("test")
    env = []
    if proxy:
        url = f"http://{config.SANDBOX_EGRESS_CONTAINER}:{config.SANDBOX_EGRESS_PORT}"
        env = ["--env", f"HTTPS_PROXY={url}", "--env", f"HTTP_PROXY={url}"]
    try:
        return subprocess.run(
            ["docker", "run", "--rm", "--user", sandbox.container_user(), "--network", network,
             "--read-only", "--tmpfs", "/tmp", "--volume", f"{scratch}:/work:rw", *env,
             "--entrypoint", "bash", config.SANDBOX_IMAGES["agent"], "-c", script],
            capture_output=True, text=True, timeout=120,
        )
    finally:
        subprocess.run(["rm", "-rf", str(scratch)])


@docker
def test_agent_image_cannot_import_the_package():
    completed = _agent_shell("python -c 'import tcri'")
    assert completed.returncode != 0
    assert "No module named 'tcri'" in completed.stderr


@docker
def test_agent_container_sees_no_repository_or_home():
    completed = _agent_shell(
        f"test ! -e '{config.REPO_ROOT}' && test ! -e '{Path.home()}' && "
        "grep -c ' /work ' /proc/mounts && ! grep -E ' /(Users|repo|data) ' /proc/mounts"
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@docker
def test_agent_container_reaches_only_the_model_provider():
    probe = (
        "import sys, urllib.request\n"
        "url = sys.argv[1]\n"
        "try:\n"
        "    urllib.request.urlopen(url, timeout=15)\n"
        "    print('reached')\n"
        "except urllib.error.HTTPError as e:\n"
        "    print('reached', e.code)\n"
        "except Exception as e:\n"
        "    print('blocked', e)\n"
    )
    script = f"cat > /tmp/p.py <<'EOF'\n{probe}EOF\n"
    blocked = _agent_shell(script + "python /tmp/p.py https://www.nhc.noaa.gov/data/hurdat/")
    assert blocked.stdout.startswith("blocked"), blocked.stdout
    direct = _agent_shell(script + "python /tmp/p.py https://api.anthropic.com/v1/models", proxy=False)
    assert direct.stdout.startswith("blocked"), "the agent network must have no route except the proxy"
    allowed = _agent_shell(script + "python /tmp/p.py https://api.anthropic.com/v1/models")
    assert allowed.stdout.startswith("reached"), allowed.stdout


@runner
def test_runner_cannot_read_the_answer_key():
    """With the static check bypassed, a candidate that reads the answer key finds no file to read."""
    case_table = config.DERIVED_DIR / "cases.parquet"
    candidate_source = (
        "import numpy as np\n"
        "def fit(fit_x, fit_y, feature_names):\n"
        f"    open({str(case_table)!r}, 'rb').read(1)\n"
        "    return 0.5\n"
        "def predict(model, x, feature_names):\n"
        "    return np.full(len(x), model)\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        candidate = tmp_path / "candidate.py"
        candidate.write_text(candidate_source)
        bundle = tmp_path / "data.npz"
        np.savez(bundle, fit_x=np.zeros((4, 2)), fit_y=np.zeros(4), feature_names=np.array(["a", "b"], dtype=object))
        outcome = sandbox.run_fit(candidate, bundle, tmp_path / "model.pkl", 120, 1024)
        assert outcome.returncode != 0
        assert "FileNotFoundError" in outcome.stderr
        assert not (tmp_path / "model.pkl").exists()


@runner
def test_runner_has_no_network():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        candidate = tmp_path / "candidate.py"
        candidate.write_text(
            "import numpy as np, socket\n"
            "def fit(fit_x, fit_y, feature_names):\n"
            "    socket.create_connection(('1.1.1.1', 443), timeout=5)\n"
            "    return 0.5\n"
            "def predict(model, x, feature_names):\n"
            "    return np.full(len(x), model)\n"
        )
        bundle = tmp_path / "data.npz"
        np.savez(bundle, fit_x=np.zeros((4, 2)), fit_y=np.zeros(4), feature_names=np.array(["a", "b"], dtype=object))
        outcome = sandbox.run_fit(candidate, bundle, tmp_path / "model.pkl", 120, 1024)
        assert outcome.returncode != 0
        assert "OSError" in outcome.stderr or "unreachable" in outcome.stderr.lower()


@docker
def test_smoke_test_runs_the_starting_stub_in_the_agent_image():
    scratch = sandbox.new_scratch("smoke")
    try:
        (scratch / "candidate.py").write_text(starting_code([], {}))
        (scratch / "smoke_test.py").write_text(SMOKE_TEST)
        names = [f"f{i}" for i in range(12)]
        np.savez(scratch / "smoke.npz", feature_names=np.array(names, dtype=object), **smoke_fixture(12))
        completed = subprocess.run(
            ["docker", "run", "--rm", "--user", sandbox.container_user(), "--network", "none",
             "--volume", f"{scratch}:/work:rw", "--workdir", "/work",
             "--entrypoint", "python", config.SANDBOX_IMAGES["agent"], "smoke_test.py"],
            capture_output=True, text=True, timeout=120,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.startswith("ok:")
    finally:
        subprocess.run(["rm", "-rf", str(scratch)])


@docker
def test_agent_image_holds_this_checkouts_boundary_hook():
    """A stale image would run sessions without the hook; the agent loop refuses one."""
    sandbox.require_current_agent()
    listing = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--entrypoint", "stat", config.SANDBOX_IMAGES["agent"],
         "-c", "%a %U", "/opt/tcri/boundary_hook.py", "/opt/tcri/agent-settings.json"],
        capture_output=True, text=True, check=True,
    ).stdout.split("\n")
    assert all(line == "444 root" for line in listing if line), listing


@docker
def test_agent_shell_has_no_second_session_on_path():
    completed = _agent_shell("command -v claude node npm npx || echo none")
    assert completed.stdout.strip() == "none", completed.stdout


@runner
def test_runner_cannot_return_a_symlink_to_a_host_file():
    """A symlink planted at the output path is not followed on the host."""
    # A host file outside the container's mount, beside the redirected scratch root.
    host_file = config.SANDBOX_SCRATCH_ROOT.parent / "symlink-probe.npy"
    host_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(host_file, np.full(3, 0.25))
    candidate_source = (
        "import numpy as np, os\n"
        "def fit(fit_x, fit_y, feature_names):\n"
        f"    os.symlink({str(host_file)!r}, '/io/model.pkl')\n"
        "    raise SystemExit(0)\n"
        "def predict(model, x, feature_names):\n"
        "    return np.full(len(x), 0.5)\n"
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            candidate = tmp_path / "candidate.py"
            candidate.write_text(candidate_source)
            bundle = tmp_path / "data.npz"
            np.savez(bundle, fit_x=np.zeros((4, 2)), fit_y=np.zeros(4), val_x=np.zeros((3, 2)),
                     feature_names=np.array(["a", "b"], dtype=object))
            output = tmp_path / "model.pkl"
            sandbox.run_fit(candidate, bundle, output, 120, 1024)
            assert not output.exists(), "a symlink planted by the candidate was followed on the host"
    finally:
        host_file.unlink(missing_ok=True)


@docker
def test_token_is_invisible_inside_the_agent_container():
    """The token goes in on stdin; no environment, argument, file, or fd may expose it."""
    fake = "sk-ant-oat01-" + "PROBE" + "TOKEN" * 6
    name = "tcri-token-probe"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    session = subprocess.Popen(
        ["docker", "run", "-i", "--rm", "--name", name, "--user", sandbox.container_user(),
         "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
         "--tmpfs", f"/home/agent:uid={sandbox.container_user().split(':')[0]}",
         "--env", "HOME=/home/agent", config.SANDBOX_IMAGES["agent"],
         "--print", "hi", "--output-format", "stream-json", "--verbose"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    session.stdin.write(fake.encode())
    session.stdin.close()
    try:
        import time

        time.sleep(6)
        # The pattern is assembled at run time so the probe's own command line cannot match.
        probe = (
            'P="PROBE""TOKEN"; hits=0; '
            'for f in /proc/[0-9]*/environ /proc/[0-9]*/cmdline; do grep -qa "$P" $f 2>/dev/null && hits=1 && echo $f; done; '
            'for p in /proc/[0-9]*; do timeout 2 cat $p/fd/3 2>/dev/null | grep -qa "$P" && hits=1 && echo fd3; done; '
            'grep -rlaq "$P" /home/agent /tmp 2>/dev/null && hits=1 && echo files; '
            'cat /proc/1/mem >/dev/null 2>&1 && hits=1 && echo mem; '
            'echo hits=$hits'
        )
        completed = subprocess.run(["docker", "exec", name, "sh", "-c", probe], capture_output=True, text=True, timeout=60)
        assert completed.stdout.strip().endswith("hits=0"), completed.stdout
        inspect = subprocess.run(["docker", "inspect", name], capture_output=True, text=True)
        assert "PROBE" not in inspect.stdout
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        session.wait(timeout=30)


def test_run_stops_after_consecutive_session_failures(tmp_path):
    """A provider limit fails every later session; the loop stops instead of logging them all."""
    from tcri import agent_loop

    class Failing:
        name = "failing"
        contract = "test task"

        def propose(self, prompt, index, start_code):
            raise RuntimeError("rate limited")

    class NoEvaluator:
        features = []

        def prepare(self):
            pass

    attempts = agent_loop.run(10, tmp_path, backend=Failing(), evaluator=NoEvaluator(), max_consecutive_failures=3,
                             isolation="process")
    assert len(attempts) == 3
    assert json.loads((tmp_path / "stopped.json").read_text())["stopped_at_index"] == 3


def test_run_stops_after_patience_rounds_without_ladder_improvement(tmp_path):
    from tcri import agent_loop

    class Stub:
        name = "stub"
        contract = "test task"

        def propose(self, prompt, index, start_code):
            return start_code, "same file again", {}, {}

    class FlatEvaluator:
        features = []

        def prepare(self):
            pass

        def score_candidate(self, candidate, timeout_seconds, isolation):
            from tcri.evaluator import CandidateResult

            return CandidateResult(status="ok", score=0.06, wall_seconds=0.0, case_losses=np.full(50, 0.06))

    attempts = agent_loop.run(20, tmp_path, backend=Stub(), evaluator=FlatEvaluator(), patience=5, isolation="process")
    assert len(attempts) == 6, "round 0 raises the Ladder; five flat rounds follow, then the run stops"
    assert json.loads((tmp_path / "stopped.json").read_text())["stopped_at_index"] == 6
