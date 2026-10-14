"""Container plumbing for the agent loop's two sandboxes.

The agent container runs one headless coding-agent session against a scratch
directory. The runner container executes one candidate against a label-free array
bundle. Both are built from `sandbox/Dockerfile`, neither contains the tcri package or
any study data, and each run mounts exactly one host directory that the harness
created for it, outside the repository.

The evaluator host is still the investigator's machine, which holds every partition.
What keeps the locked data out of reach is that no container can see the host
filesystem beyond its one mount, and the agent container can reach no network host
except the model provider, through an allowlisting proxy.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from tcri import config


class SandboxError(RuntimeError):
    pass


def _docker(*args: str, check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    completed = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and completed.returncode != 0:
        raise SandboxError(f"docker {' '.join(args[:2])} failed: {completed.stderr.strip()[-600:]}")
    return completed


def build_images() -> dict[str, str]:
    """Build all three images and return their image ids, for the run record."""
    with tempfile.TemporaryDirectory(prefix="tcri-build-") as context:
        context_dir = Path(context)
        for source in config.SANDBOX_DIR.iterdir():
            if source.is_file():
                shutil.copy2(source, context_dir / source.name)
        shutil.copy2(Path(__file__).with_name("candidate_runner.py"), context_dir / "candidate_runner.py")
        for target, tag in config.SANDBOX_IMAGES.items():
            _docker("build", "--quiet", "--target", target, "--tag", tag, str(context_dir), timeout=1800)
    return image_ids()


def image_ids() -> dict[str, str]:
    ids = {}
    for target, tag in config.SANDBOX_IMAGES.items():
        completed = _docker("image", "inspect", "--format", "{{.Id}}", tag, check=False)
        if completed.returncode != 0:
            raise SandboxError(f"image {tag} is not built; run `tcri sandbox-build`")
        ids[target] = completed.stdout.strip()
    return ids


def ensure_egress() -> None:
    """Create the internal network and start the allowlisting proxy, idempotently."""
    networks = _docker("network", "ls", "--format", "{{.Name}}").stdout.split()
    if config.SANDBOX_NETWORK not in networks:
        _docker("network", "create", "--internal", config.SANDBOX_NETWORK)
    inspect = _docker(
        "container", "inspect", "--format", "{{.State.Running}} {{.Image}}",
        config.SANDBOX_EGRESS_CONTAINER, check=False,
    )
    expected = image_ids()["egress"]
    if inspect.returncode == 0:
        running, image = inspect.stdout.split()
        if running == "true" and image == expected:
            return
        _docker("rm", "--force", config.SANDBOX_EGRESS_CONTAINER)
    _docker(
        "run", "--detach", "--name", config.SANDBOX_EGRESS_CONTAINER,
        "--network", "bridge", "--restart", "unless-stopped",
        config.SANDBOX_IMAGES["egress"],
    )
    _docker("network", "connect", config.SANDBOX_NETWORK, config.SANDBOX_EGRESS_CONTAINER)


def egress_log_tail(lines: int = 50) -> str:
    return _docker("logs", "--tail", str(lines), config.SANDBOX_EGRESS_CONTAINER, check=False).stderr


def new_scratch(prefix: str) -> Path:
    config.SANDBOX_SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    path = config.SANDBOX_SCRATCH_ROOT / f"{prefix}-{uuid.uuid4().hex[:12]}"
    path.mkdir(mode=0o777)
    path.chmod(0o777)  # the container user is not the host user
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------ runner


@dataclass
class RunnerOutcome:
    returncode: int | None
    stderr: str
    wall_seconds: float
    timed_out: bool


def run_candidate(
    candidate_path: Path, bundle_path: Path, output_path: Path, timeout_seconds: int, memory_limit_mb: int
) -> RunnerOutcome:
    """Execute one candidate in the runner container with no network.

    The container sees one directory holding a copy of the candidate and the bundle.
    The bundle carries fitting arrays and validation features only; validation labels
    never leave the evaluator process.
    """
    io_dir = new_scratch("score")
    name = f"tcri-runner-{io_dir.name}"
    try:
        shutil.copy2(candidate_path, io_dir / "candidate.py")
        shutil.copy2(bundle_path, io_dir / "data.npz")
        started = time.time()
        command = [
            "run", "--rm", "--name", name,
            "--network", "none",
            "--read-only", "--tmpfs", "/tmp:rw,size=1g",
            "--memory", f"{memory_limit_mb}m", "--memory-swap", f"{memory_limit_mb}m",
            "--cpus", config.RUNNER_CPUS, "--pids-limit", "512",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--volume", f"{io_dir}:/io:rw",
            config.SANDBOX_IMAGES["runner"],
            "/io/candidate.py", "/io/data.npz", "/io/predictions.npy", str(memory_limit_mb),
        ]
        try:
            completed = _docker(*command, check=False, timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _docker("kill", name, check=False)
            return RunnerOutcome(None, "", time.time() - started, True)
        wall = time.time() - started
        produced = io_dir / "predictions.npy"
        if produced.exists():
            shutil.copy2(produced, output_path)
        stderr = completed.stderr
        if completed.returncode == 137:
            stderr += "\nrunner container was killed (exit 137); the memory limit is the likely cause"
        return RunnerOutcome(completed.returncode, stderr, wall, False)
    finally:
        shutil.rmtree(io_dir, ignore_errors=True)


# ------------------------------------------------------------------- agent


@dataclass
class AgentSession:
    returncode: int | None
    stdout: str
    stderr: str
    wall_seconds: float
    timed_out: bool
    container: str


def run_agent_session(
    scratch: Path, instruction: str, model: str, token: str, timeout_seconds: int
) -> AgentSession:
    """Run one fresh headless session against `scratch`, mounted as /work.

    The container's root filesystem is read-only and its home directory is an empty
    tmpfs, so no setting, memory, skill, or note survives from one session to the
    next and nothing from the investigator's own configuration is present.
    """
    name = f"tcri-agent-{scratch.name}"
    proxy = f"http://{config.SANDBOX_EGRESS_CONTAINER}:{config.SANDBOX_EGRESS_PORT}"
    command = [
        "docker", "run", "--rm", "--name", name,
        "--network", config.SANDBOX_NETWORK,
        "--read-only",
        "--tmpfs", "/tmp:rw,size=1g",
        "--tmpfs", "/home/agent:rw,size=512m,uid=10001,gid=10001",
        "--memory", config.AGENT_MEMORY, "--cpus", config.AGENT_CPUS, "--pids-limit", "512",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--volume", f"{scratch}:/work:rw",
        "--env", f"HTTPS_PROXY={proxy}", "--env", f"HTTP_PROXY={proxy}",
        "--env", config.AGENT_TOKEN_ENV_VAR,
        config.SANDBOX_IMAGES["agent"],
        "claude", "--print", instruction,
        "--model", model,
        "--output-format", "stream-json", "--verbose",
        "--permission-mode", "bypassPermissions",
        "--disallowedTools", "WebFetch", "WebSearch",
        "--strict-mcp-config",
        "--setting-sources", "project",
        "--no-session-persistence",
    ]
    # A minimal environment: the docker CLI needs PATH and HOME to find its context,
    # and the session needs the subscription token. No API key is ever passed, even if
    # one happens to be set in the investigator's shell.
    env = {"PATH": _host_path(), "HOME": str(Path.home()), config.AGENT_TOKEN_ENV_VAR: token}
    started = time.time()
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds, env=env)
    except subprocess.TimeoutExpired as exc:
        _docker("kill", name, check=False)
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return AgentSession(None, stdout, "", time.time() - started, True, name)
    return AgentSession(
        completed.returncode, completed.stdout, completed.stderr, time.time() - started, False, name
    )


def _host_path() -> str:
    import os

    return os.environ.get("PATH", "/usr/bin:/bin:/opt/homebrew/bin")


def load_token() -> str:
    import os

    token = os.environ.get(config.AGENT_TOKEN_ENV_VAR, "").strip()
    if not token and config.AGENT_TOKEN_PATH.exists():
        token = config.AGENT_TOKEN_PATH.read_text().strip()
    if not token:
        raise SandboxError(
            f"no agent credential: set {config.AGENT_TOKEN_ENV_VAR} or write the token from "
            f"`claude setup-token` to {config.AGENT_TOKEN_PATH} (chmod 600)"
        )
    return token


def describe() -> dict:
    """Image ids and egress policy, for the run manifest."""
    return {
        "images": image_ids(),
        "tags": dict(config.SANDBOX_IMAGES),
        "egress_allowlist": (config.SANDBOX_DIR / "egress-allowlist.txt").read_text().split(),
        "network": config.SANDBOX_NETWORK,
        "dockerfile_sha256": sha256_file(config.SANDBOX_DIR / "Dockerfile"),
        "requirements_sha256": sha256_file(config.SANDBOX_DIR / "requirements.txt"),
    }


def dumps(obj: dict) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, default=str)
