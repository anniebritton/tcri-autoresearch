"""Container plumbing for the agent loop's two sandboxes.

The agent container runs one headless coding-agent session against a scratch
directory. The runner container executes one step of one candidate, a fit or the
prediction of one batch, against a label-free array bundle. Both are built from
`sandbox/Dockerfile`, neither contains the tcri package or any study data, and each
run mounts exactly one host directory that the harness created for it, outside the
repository.

The evaluator host is still the investigator's machine, which holds every partition.
What keeps the locked data out of reach is that no container can see the host
filesystem beyond its one mount, and the agent container can reach no network host
except the model provider, through an allowlisting proxy.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from tcri import config, transcript_audit
from tcri.provenance import sha256_file


class SandboxError(RuntimeError):
    pass


def _docker(*args: str, check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    completed = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and completed.returncode != 0:
        raise SandboxError(f"docker {' '.join(args[:2])} failed: {completed.stderr.strip()[-600:]}")
    return completed


# The wide-memory arm's images are the primary agent and runner images with more model
# libraries installed (sandbox/Dockerfile.wide), built from the primary images' tags.
WIDE_DOCKERFILE = "Dockerfile.wide"
WIDE_REQUIREMENTS = "requirements-wide.txt"


def build_images(arm: str = "primary") -> dict[str, str]:
    """Build one arm's images and return their image ids, for the run record.

    `primary` builds all three images from `sandbox/Dockerfile`. `wide-memory` builds
    only its runner and agent images, on top of the primary images as they are tagged
    now, and never rebuilds or retags a primary image; the egress image is shared.
    """
    with tempfile.TemporaryDirectory(prefix="tcri-build-") as context:
        context_dir = Path(context)
        for source in config.SANDBOX_DIR.iterdir():
            if source.is_file():
                shutil.copy2(source, context_dir / source.name)
        shutil.copy2(Path(__file__).with_name("candidate_runner.py"), context_dir / "candidate_runner.py")
        if arm == "primary":
            for target, tag in config.SANDBOX_IMAGES.items():
                _docker("build", "--quiet", "--target", target, "--tag", tag, str(context_dir), timeout=1800)
        elif arm == "wide-memory":
            base = image_ids()  # refuses when a primary image is missing
            threads = {"runner": config.RUNNER_CPUS, "agent": config.AGENT_CPUS}
            for target in ("runner", "agent"):
                _docker("build", "--quiet", "--file", str(context_dir / WIDE_DOCKERFILE), "--target", target,
                        "--build-arg", f"BASE_IMAGE={config.SANDBOX_IMAGES[target]}",
                        "--build-arg", f"BASE_IMAGE_ID={base[target]}",
                        "--build-arg", f"OMP_THREADS={threads[target]}",
                        "--tag", config.ARM_SANDBOX_IMAGES[arm][target], str(context_dir), timeout=1800)
        else:
            raise ValueError(f"unknown arm {arm!r}")
    return image_ids(arm)


def image_ids(arm: str = "primary") -> dict[str, str]:
    ids = {}
    for target, tag in config.ARM_SANDBOX_IMAGES[arm].items():
        completed = _docker("image", "inspect", "--format", "{{.Id}}", tag, check=False)
        if completed.returncode != 0:
            raise SandboxError(f"image {tag} is not built; run {build_hint(arm)}")
        ids[target] = completed.stdout.strip()
    return ids


def _image_holds(image: str, inside: str, source: Path) -> bool:
    """Whether `image` holds `source` at `inside`, byte for byte."""
    completed = _docker("run", "--rm", "--network", "none", "--entrypoint", "cat", image, inside, check=False)
    return completed.returncode == 0 and completed.stdout == source.read_text()


def runner_is_current(arm: str = "primary") -> bool:
    """Whether the arm's runner image holds this checkout's `candidate_runner.py`, byte for byte."""
    return _image_holds(config.ARM_SANDBOX_IMAGES[arm]["runner"], "/opt/runner/candidate_runner.py",
                        Path(__file__).with_name("candidate_runner.py"))


def build_hint(arm: str) -> str:
    return "`tcri sandbox-build`" if arm == "primary" else f"`tcri sandbox-build --arm {arm}`"


BASE_LABEL = "org.quantumrise.tcri.base-image-id"


def base_image_id(tag: str) -> str:
    """The primary image id an arm image records in its label as the image it was built on."""
    completed = _docker("image", "inspect", "--format", f'{{{{index .Config.Labels "{BASE_LABEL}"}}}}', tag,
                        check=False)
    return completed.stdout.strip() if completed.returncode == 0 else ""


def require_current_base(arm: str, target: str) -> None:
    """Refuse an arm image built on a primary image other than the current one.

    The arm's images are the primary images plus libraries, so a rebuilt primary image
    must be followed by a rebuilt arm image. The primary arm has no base to check.
    """
    if arm == "primary":
        return
    if base_image_id(config.ARM_SANDBOX_IMAGES[arm][target]) != image_ids()[target]:
        raise SandboxError(f"the {arm} {target} image was not built on the current primary {target} image; "
                           f"run {build_hint(arm)}")


def require_current_runner(arm: str = "primary") -> None:
    """Refuse to score in a runner image built from an older runner.

    A stale image fails every candidate, which in the agent loop wastes a run and on a
    locked partition would consume each candidate's one scoring.
    """
    if not runner_is_current(arm):
        raise SandboxError(f"the runner image does not hold this checkout's candidate_runner.py; run {build_hint(arm)}")
    require_current_base(arm, "runner")


# Files the agent image must hold byte for byte; a stale image would run sessions
# without the boundary hook, and every refusable call would then fail its iteration.
AGENT_IMAGE_FILES = {
    "/opt/tcri/boundary_hook.py": config.SANDBOX_DIR / "boundary_hook.py",
    "/opt/tcri/agent-settings.json": config.SANDBOX_DIR / "agent-settings.json",
}


def require_current_agent(arm: str = "primary") -> None:
    """Refuse to start agent sessions in an image built from older hook files."""
    for inside, source in AGENT_IMAGE_FILES.items():
        if not _image_holds(config.ARM_SANDBOX_IMAGES[arm]["agent"], inside, source):
            raise SandboxError(f"the agent image does not hold this checkout's {source.name}; run {build_hint(arm)}")
    require_current_base(arm, "agent")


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


def new_scratch(prefix: str) -> Path:
    """A private directory for one container run. Each run gets its own; none is reused."""
    config.SANDBOX_SCRATCH_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = config.SANDBOX_SCRATCH_ROOT / f"{prefix}-{uuid.uuid4().hex[:12]}"
    path.mkdir(mode=0o700)
    return path


def container_user() -> str:
    """Containers run as the host user, so scratch directories can stay owner-only."""
    return f"{os.getuid()}:{os.getgid()}"


def read_returned_file(path: Path, max_bytes: int) -> bytes | None:
    """Read a file a container left behind, without following anything it planted.

    The container controls its mount, so a returned name can be a symlink to a host
    path, a FIFO that blocks, or a device. Only a regular file, opened without
    following a final symlink and below `max_bytes`, is read. The directory itself was
    created by the harness, so no parent component can be a planted link.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (FileNotFoundError, OSError):
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(max_bytes + 1)
        return data if len(data) <= max_bytes else None
    finally:
        os.close(fd)


# ------------------------------------------------------------------ runner


@dataclass
class RunnerOutcome:
    returncode: int | None
    stderr: str
    wall_seconds: float
    timed_out: bool


# A pickled model is the one large thing a fit container returns. Anything above this
# is refused rather than copied to the host.
MODEL_MAX_BYTES = 1024 * 1024 * 1024


def run_fit(
    candidate_path: Path, bundle_path: Path, model_path: Path, timeout_seconds: int, memory_limit_mb: int,
    image: str | None = None,
) -> RunnerOutcome:
    """Fit one candidate in the runner container and return its pickled model.

    The container sees one directory holding a copy of the candidate and the fitting
    bundle: fitting features, fitting labels, and feature names. The host copies the
    pickle back as bytes and never loads it.
    """
    return _run_runner(
        "fit", candidate_path, {"data.npz": bundle_path}, ["/io/data.npz", "/io/model.pkl"],
        ("model.pkl", model_path, MODEL_MAX_BYTES), timeout_seconds, memory_limit_mb, image,
    )


def run_predict(
    candidate_path: Path, model_path: Path, bundle_path: Path, output_path: Path,
    timeout_seconds: int, memory_limit_mb: int, image: str | None = None,
) -> RunnerOutcome:
    """Predict one batch in a fresh runner container.

    The mount holds the candidate, the model, and this batch's features only. No other
    batch's rows exist anywhere the container can see, and the container is discarded
    afterwards, so nothing carries from one batch to the next.
    """
    return _run_runner(
        "predict", candidate_path, {"model.pkl": model_path, "batch.npz": bundle_path},
        ["/io/model.pkl", "/io/batch.npz", "/io/predictions.npy"],
        # One float64 per row plus the .npy header; anything larger is not a prediction array.
        ("predictions.npy", output_path, 64 * 1024 * 1024), timeout_seconds, memory_limit_mb, image,
    )


def _run_runner(
    mode: str, candidate_path: Path, inputs: dict[str, Path], args: list[str],
    returned: tuple[str, Path, int], timeout_seconds: int, memory_limit_mb: int, image: str | None = None,
) -> RunnerOutcome:
    """Run one runner step in its own container with no network and one private mount.

    `image` is the runner image tag; the default is the primary arm's.
    """
    io_dir = new_scratch(mode)
    name = f"tcri-runner-{io_dir.name}"
    try:
        shutil.copy2(candidate_path, io_dir / "candidate.py")
        for filename, source in inputs.items():
            shutil.copy2(source, io_dir / filename)
        started = time.time()
        command = [
            "run", "--rm", "--name", name,
            "--user", container_user(),
            "--network", "none",
            "--read-only", "--tmpfs", "/tmp:rw,size=1g",
            "--memory", f"{memory_limit_mb}m", "--memory-swap", f"{memory_limit_mb}m",
            "--cpus", config.RUNNER_CPUS, "--pids-limit", "512",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--volume", f"{io_dir}:/io:rw",
            image or config.SANDBOX_IMAGES["runner"],
            mode, "/io/candidate.py", *args, str(memory_limit_mb),
        ]
        try:
            completed = _docker(*command, check=False, timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _docker("kill", name, check=False)
            return RunnerOutcome(None, "", time.time() - started, True)
        wall = time.time() - started
        filename, output_path, max_bytes = returned
        produced = read_returned_file(io_dir / filename, max_bytes=max_bytes)
        if completed.returncode == 0 and produced is not None:
            output_path.write_bytes(produced)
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


AGENT_TOOLS = tuple(sorted(transcript_audit.ALLOWED_TOOLS))  # the hook's rule set
AGENT_SETTINGS = "/opt/tcri/agent-settings.json"  # inside the agent image


def run_agent_session(
    scratch: Path, instruction: str, model: str, token: str, timeout_seconds: int, image: str | None = None
) -> AgentSession:
    """Run one fresh headless session against `scratch`, mounted as /work.

    The container's root filesystem is read-only and its home directory is an empty
    tmpfs, so no setting, memory, skill, or note survives from one session to the
    next and nothing from the investigator's own configuration is present.

    The subscription token goes in on stdin, which the image's entry point hands to
    the CLI as a file descriptor. It is never in an environment variable or argument,
    on the host or in the container, so the agent's shell commands cannot read it and
    cannot start a second, unrestricted session. No API key is ever passed.
    """
    name = f"tcri-agent-{scratch.name}"
    proxy = f"http://{config.SANDBOX_EGRESS_CONTAINER}:{config.SANDBOX_EGRESS_PORT}"
    uid, gid = container_user().split(":")
    command = [
        "docker", "run", "--rm", "--interactive", "--name", name,
        "--user", container_user(),
        "--network", config.SANDBOX_NETWORK,
        "--read-only",
        "--tmpfs", "/tmp:rw,size=1g",
        "--tmpfs", f"/home/agent:rw,size=512m,uid={uid},gid={gid},mode=0700",
        "--env", "HOME=/home/agent",
        "--memory", config.AGENT_MEMORY, "--cpus", config.AGENT_CPUS, "--pids-limit", "512",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--volume", f"{scratch}:/work:rw",
        "--env", f"HTTPS_PROXY={proxy}", "--env", f"HTTP_PROXY={proxy}",
        image or config.SANDBOX_IMAGES["agent"],
        "--print", instruction,
        "--model", model,
        "--output-format", "stream-json", "--verbose",
        "--permission-mode", "bypassPermissions",
        "--tools", *AGENT_TOOLS,
        "--disallowedTools", "WebFetch", "WebSearch",
        "--strict-mcp-config",
        "--setting-sources", "",
        # The one settings file loaded: it registers the boundary hook (sandbox/boundary_hook.py).
        "--settings", AGENT_SETTINGS,
        "--no-session-persistence",
    ]
    # The docker CLI needs PATH and HOME to find its context; nothing else from the
    # investigator's shell, including any API key that happens to be set, is passed.
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin:/opt/homebrew/bin"), "HOME": str(Path.home())}
    started = time.time()
    try:
        completed = subprocess.run(
            command, input=token, capture_output=True, text=True, timeout=timeout_seconds, env=env
        )
    except subprocess.TimeoutExpired as exc:
        _docker("kill", name, check=False)
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return AgentSession(None, redact(stdout, token), "", time.time() - started, True, name)
    return AgentSession(
        completed.returncode,
        redact(completed.stdout, token),
        redact(completed.stderr, token),
        time.time() - started,
        False,
        name,
    )


def redact(text: str, token: str) -> str:
    """Belt and braces: the token should never reach a transcript, but never write it."""
    return text.replace(token, "[REDACTED]") if token else text


def load_token() -> str:
    token = os.environ.get(config.AGENT_TOKEN_ENV_VAR, "").strip()
    if not token and config.AGENT_TOKEN_PATH.exists():
        token = config.AGENT_TOKEN_PATH.read_text()
    # A token contains no whitespace. Copying one out of a terminal can insert a line
    # break where the display wrapped it, which the provider rejects.
    token = "".join(token.split())
    if not token:
        raise SandboxError(
            f"no agent credential: set {config.AGENT_TOKEN_ENV_VAR} or write the token from "
            f"`claude setup-token` to {config.AGENT_TOKEN_PATH} (chmod 600)"
        )
    return token


def vm_ptrace_scope() -> str:
    """Yama ptrace scope in the Docker VM.

    At 1 or above, the agent's shell commands, which are descendants of the CLI, cannot
    read the CLI's memory, where the token lives after startup. Recorded per run
    because it is a property of the VM, not of the image.
    """
    completed = _docker(
        "run", "--rm", "--network", "none", "--entrypoint", "cat",
        config.SANDBOX_IMAGES["runner"], "/proc/sys/kernel/yama/ptrace_scope", check=False,
    )
    return completed.stdout.strip() or "unknown"


def describe(arm: str = "primary") -> dict:
    """Image ids and egress policy, for the run manifest.

    A primary run's description is the same as before other arms existed. Another
    arm's adds the primary images its own were built on and its build files' hashes.
    """
    description = {
        "vm_ptrace_scope": vm_ptrace_scope(),
        "agent_tools": list(AGENT_TOOLS),
        "images": image_ids(arm),
        "tags": dict(config.ARM_SANDBOX_IMAGES[arm]),
        "egress_allowlist": (config.SANDBOX_DIR / "egress-allowlist.txt").read_text().split(),
        "network": config.SANDBOX_NETWORK,
        "dockerfile_sha256": sha256_file(config.SANDBOX_DIR / "Dockerfile"),
        "requirements_sha256": sha256_file(config.SANDBOX_DIR / "requirements.txt"),
    }
    if arm != "primary":
        description["base_images"] = {target: base_image_id(config.ARM_SANDBOX_IMAGES[arm][target])
                                      for target in ("runner", "agent")}
        description["wide_dockerfile_sha256"] = sha256_file(config.SANDBOX_DIR / WIDE_DOCKERFILE)
        description["wide_requirements_sha256"] = sha256_file(config.SANDBOX_DIR / WIDE_REQUIREMENTS)
    return description


def dumps(obj: dict) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, default=str)
