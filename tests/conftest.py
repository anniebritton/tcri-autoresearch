"""Keep every test away from the real protocol records, containers, and network.

The audit and ledger are protocol records under `~/.tcri`. A test that unlocks a
synthetic evaluator would otherwise append to the real audit, which is how two stray
`test` unlock records were written during development. The final-scoring ledger and
output directory are derived from the audit path, so redirecting it moves all three.

Container scratch directories are redirected too. Tests that start containers or
reach the network run only when `TCRI_DOCKER_TESTS=1`; a plain `uv run pytest` starts
no container and makes no network call. Colima shares only the home directory with
its VM, so an opted-in run puts its scratch root in a fresh directory under `$HOME`,
never under `~/.tcri`, and removes it afterwards.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

from tcri import config

DOCKER_TESTS = os.environ.get("TCRI_DOCKER_TESTS") == "1"


@pytest.fixture(autouse=True)
def isolated_protocol_records(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UNLOCK_AUDIT_PATH", tmp_path / ".tcri" / "unlock-audit.jsonl")
    monkeypatch.delenv(config.UNLOCK_ENV_VAR, raising=False)
    if DOCKER_TESTS:
        scratch = Path(tempfile.mkdtemp(prefix=".tcri-test-", dir=Path.home()))
        monkeypatch.setattr(config, "SANDBOX_SCRATCH_ROOT", scratch / "scratch")
        yield
        shutil.rmtree(scratch, ignore_errors=True)
    else:
        monkeypatch.setattr(config, "SANDBOX_SCRATCH_ROOT", tmp_path / "scratch")
        yield
