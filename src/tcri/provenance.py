"""Provenance recording for retrieved source bytes.

The protocol requires that every retained file carry its source URL, UTC retrieval
time, byte count, and SHA-256. `tcri.capture` writes those records with the hash and
clock here. They record what was retrieved; they do not prove the source and cannot
recover absent bytes.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path



def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Return the SHA-256 of a file, streamed so large payloads stay off the heap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
