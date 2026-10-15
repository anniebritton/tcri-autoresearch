"""Keep every test away from the real unlock audit and final-scoring ledger.

The audit and ledger are protocol records under `~/.tcri`. A test that unlocks a
synthetic evaluator would otherwise append to the real audit, which is how two stray
`test` unlock records were written during development. The final-scoring ledger and
output directory are derived from the audit path, so redirecting it moves all three.
"""

from __future__ import annotations

import pytest

from tcri import config


@pytest.fixture(autouse=True)
def isolated_protocol_records(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UNLOCK_AUDIT_PATH", tmp_path / ".tcri" / "unlock-audit.jsonl")
    monkeypatch.delenv(config.UNLOCK_ENV_VAR, raising=False)
