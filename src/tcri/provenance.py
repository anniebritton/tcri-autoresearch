"""Provenance recording for retrieved source bytes.

The protocol requires that every retained file carry its source URL, UTC retrieval
time, byte count, and SHA-256. `tcri.capture` writes those records with the hash and
clock here. They record what was retrieved; they do not prove the source and cannot
recover absent bytes.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Return the SHA-256 of a file, streamed so large payloads stay off the heap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    """Every record of an append-only JSONL log, or none if the log does not exist."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_version(repository: Path = REPOSITORY) -> dict:
    """The study code's Git commit and whether the working tree had uncommitted changes.

    Recorded in each run's manifest so a result can be traced to the code that produced
    it; with the freeze tag, this identifies the configuration. Untracked files count as
    changes. Outside a Git checkout both values are None.
    """
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(repository), *args], capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return done.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {"git_commit": commit, "git_uncommitted_changes": None if status is None else bool(status)}

