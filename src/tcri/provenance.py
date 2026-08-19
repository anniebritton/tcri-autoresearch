"""Provenance recording for retrieved source bytes.

The protocol requires that every retained file carry its source URL, UTC retrieval
time, byte count, and SHA-256. This module writes those records and the companion
`files.sha256` manifests. It records what was retrieved; it does not prove the source
and it cannot recover absent bytes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

PROVENANCE_FILENAME = "provenance.json"
MANIFEST_FILENAME = "files.sha256"


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Return the SHA-256 of a file, streamed so large payloads stay off the heap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def describe_file(path: Path, url: str, retrieved_utc: str) -> dict:
    return {
        "filename": path.name,
        "url": url,
        "retrieved_utc": retrieved_utc,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def write_provenance(directory: Path, collection: str, records: list[dict], notes: str) -> Path:
    """Write or merge a collection's provenance record.

    Existing entries for the same filename are replaced, and any entry whose bytes
    changed is preserved under `superseded` rather than discarded.
    """
    target = directory / PROVENANCE_FILENAME
    existing: dict = {}
    if target.exists():
        existing = json.loads(target.read_text())

    prior = {entry["filename"]: entry for entry in existing.get("files", [])}
    superseded = list(existing.get("superseded", []))

    for record in records:
        old = prior.get(record["filename"])
        if old and old.get("sha256") != record["sha256"]:
            superseded.append(old)
        prior[record["filename"]] = record

    payload = {
        "collection": collection,
        "notes": notes,
        "files": sorted(prior.values(), key=lambda entry: entry["filename"]),
        "superseded": superseded,
    }
    target.write_text(json.dumps(payload, indent=2) + "\n")
    return target


def write_manifest(directory: Path, paths: Iterable[Path]) -> Path:
    """Write a `shasum -a 256 -c` compatible manifest with paths relative to `directory`."""
    lines = []
    for path in sorted(paths, key=lambda item: str(item)):
        relative = path.relative_to(directory)
        lines.append(f"{sha256_file(path)}  ./{relative}")
    target = directory / MANIFEST_FILENAME
    target.write_text("\n".join(lines) + "\n")
    return target
