"""Protocol tests for the agent-arm sandbox and the transcript audit.

The audit tests run anywhere. The container tests need Docker and the built images
(`tcri sandbox-build`); they skip otherwise, and a skip is not a pass.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tcri import config, sandbox, transcript_audit
from tcri.agent_loop import Attempt, starting_code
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
        _call("Bash", command="python -c 'import urllib.request'"),
        _call("Bash", command="pip install xgboost"),
    ],
)
def test_each_escape_route_fails_the_audit(event):
    assert not _audit(_init(), event, RESULT).passed


def test_session_configuration_is_audited():
    assert not _audit(_init(cwd="/home/agent"), RESULT).passed
    assert not _audit(_init(mcp_servers=[{"name": "outlook"}]), RESULT).passed
    assert not _audit(_init(tools=["Bash", "WebSearch"]), RESULT).passed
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


def test_starting_code_is_best_so_far_else_baseline():
    assert "def fit_predict" in starting_code([], {})
    attempts = [
        Attempt(index=0, status="ok", score=0.07, rationale="", wall_seconds=0),
        Attempt(index=1, status="ok", score=0.05, rationale="", wall_seconds=0),
        Attempt(index=2, status="audit_failed", score=None, rationale="", wall_seconds=0),
        Attempt(index=3, status="ok", score=0.05, rationale="", wall_seconds=0),
    ]
    codes = {0: "zero", 1: "one", 3: "three"}
    assert starting_code(attempts, codes) == "one", "ties go to the earlier attempt"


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


docker = pytest.mark.skipif(not _images_available(), reason="docker or sandbox images unavailable")


def _agent_shell(script: str, network: str = config.SANDBOX_NETWORK, proxy: bool = True) -> subprocess.CompletedProcess:
    sandbox.ensure_egress()
    scratch = sandbox.new_scratch("test")
    env = []
    if proxy:
        url = f"http://{config.SANDBOX_EGRESS_CONTAINER}:{config.SANDBOX_EGRESS_PORT}"
        env = ["--env", f"HTTPS_PROXY={url}", "--env", f"HTTP_PROXY={url}"]
    try:
        return subprocess.run(
            ["docker", "run", "--rm", "--network", network, "--read-only", "--tmpfs", "/tmp",
             "--volume", f"{scratch}:/work:rw", *env, config.SANDBOX_IMAGES["agent"], "bash", "-c", script],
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


@docker
def test_runner_cannot_read_the_answer_key():
    """The pilot's exploit, with the static check bypassed: the file is simply not there."""
    case_table = config.DERIVED_DIR / "cases.parquet"
    candidate_source = (
        "import numpy as np\n"
        "def fit_predict(fit_x, fit_y, val_x, feature_names):\n"
        f"    open({str(case_table)!r}, 'rb').read(1)\n"
        "    return np.full(len(val_x), 0.5)\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        candidate = tmp_path / "candidate.py"
        candidate.write_text(candidate_source)
        bundle = tmp_path / "data.npz"
        np.savez(bundle, fit_x=np.zeros((4, 2)), fit_y=np.zeros(4), val_x=np.zeros((3, 2)),
                 feature_names=np.array(["a", "b"], dtype=object))
        outcome = sandbox.run_candidate(candidate, bundle, tmp_path / "out.npy", 120, 1024)
        assert outcome.returncode != 0
        assert "FileNotFoundError" in outcome.stderr
        assert not (tmp_path / "out.npy").exists()


@docker
def test_runner_has_no_network():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        candidate = tmp_path / "candidate.py"
        candidate.write_text(
            "import numpy as np, socket\n"
            "def fit_predict(fit_x, fit_y, val_x, feature_names):\n"
            "    socket.create_connection(('1.1.1.1', 443), timeout=5)\n"
            "    return np.full(len(val_x), 0.5)\n"
        )
        bundle = tmp_path / "data.npz"
        np.savez(bundle, fit_x=np.zeros((4, 2)), fit_y=np.zeros(4), val_x=np.zeros((3, 2)),
                 feature_names=np.array(["a", "b"], dtype=object))
        outcome = sandbox.run_candidate(candidate, bundle, tmp_path / "out.npy", 120, 1024)
        assert outcome.returncode != 0
        assert "OSError" in outcome.stderr or "unreachable" in outcome.stderr.lower()


@docker
def test_smoke_test_runs_the_baseline_in_the_agent_image():
    scratch = sandbox.new_scratch("smoke")
    try:
        (scratch / "candidate.py").write_text(starting_code([], {}))
        (scratch / "smoke_test.py").write_text(SMOKE_TEST)
        names = [f"f{i}" for i in range(12)]
        np.savez(scratch / "smoke.npz", feature_names=np.array(names, dtype=object), **smoke_fixture(12))
        completed = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--volume", f"{scratch}:/work:rw",
             config.SANDBOX_IMAGES["agent"], "python", "smoke_test.py"],
            capture_output=True, text=True, timeout=120,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.startswith("ok:")
    finally:
        subprocess.run(["rm", "-rf", str(scratch)])
