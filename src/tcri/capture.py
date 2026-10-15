"""Versioned capture of the four NHC ATCF real-time sources for the 2026 season.

The protocol needs to show which bytes were available at a given time. NHC corrects
files in place: a-decks and b-decks are cumulative and revised as the season runs, and
`lsdiag` or `stext` files can be replaced before the annual archive is assembled. A
capture that keeps only the newest copy cannot establish what was known earlier, so
every run re-fetches every listed file and keeps each distinct version.

Storage rules:

* A version is stored at `versions/<source>/<filename>/<sha256>`. The name is the
  content hash, so an unchanged file adds nothing and a changed file can never land on
  an earlier version's path. Writes go through a hard link that fails if the target
  exists; retained bytes are never overwritten.
* `latest.json` maps each `<source>/<filename>` to its newest sha256. It is a pointer
  and is replaced each run; it holds no bytes.
* `manifest.jsonl` is append-only. Every run appends one record per index page and per
  file (URL, UTC retrieval time, HTTP status and headers, bytes, sha256, and whether
  the file was new, changed, unchanged, failed, or no longer listed) and one run
  summary.

A failed index or file fetch is recorded and makes the run exit non-zero, so a
scheduled job can alert on it. There is no retry: a transient failure is cheaper to
see and re-run than to hide.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from tcri import config
from tcri.provenance import sha256_file, utc_now

USER_AGENT = "tcri-capture/1 (Quantum Rise AGU 2026 research archive)"
WORKERS = 4
TIMEOUT_SECONDS = 60

MANIFEST = "manifest.jsonl"
LATEST = "latest.json"
VERSIONS = "versions"

_HREF = re.compile(r'href="([^"]+)"')


@dataclass
class Fetched:
    url: str
    retrieved_utc: str
    status: int | None
    headers: dict = field(default_factory=dict)
    body: bytes | None = None
    error: str | None = None


def fetch(url: str) -> Fetched:
    """GET one URL, returning the body or the failure; never raises for HTTP errors."""
    retrieved = utc_now()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            body = response.read()
            headers = {
                key: response.headers.get(key)
                for key in ("Last-Modified", "ETag", "Content-Length")
                if response.headers.get(key) is not None
            }
            return Fetched(url, retrieved, response.status, headers, body)
    except urllib.error.HTTPError as exc:
        return Fetched(url, retrieved, exc.code, error=f"HTTP {exc.code}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return Fetched(url, retrieved, None, error=f"{type(exc).__name__}: {exc}")


def parse_index(html: str, pattern: str) -> list[str]:
    """Filenames in an Apache directory listing that match the source's pattern."""
    wanted = re.compile(pattern)
    return sorted({name for name in _HREF.findall(html) if wanted.match(name)})


def _retain(root: Path, source: str, filename: str, body: bytes) -> tuple[str, str]:
    """Store one version without overwriting anything; return (sha256, relative path)."""
    sha = hashlib.sha256(body).hexdigest()
    relative = Path(VERSIONS) / source / filename / sha
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".partial-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(body)
        try:
            os.link(temporary, target)
        except FileExistsError:
            # The same content was retained earlier. Its name is its hash, so a
            # mismatch here means the stored copy has been damaged; say so loudly.
            if sha256_file(target) != sha:
                raise RuntimeError(f"retained version {relative} no longer matches its hash")
    finally:
        os.unlink(temporary)
    return sha, str(relative)


def _load_latest(root: Path) -> dict[str, str]:
    path = root / LATEST
    return json.loads(path.read_text()) if path.exists() else {}


def _write_json_atomically(path: Path, payload) -> None:
    # Resolve first so a symlinked pointer is updated in place, not replaced by a file.
    path = path.resolve()
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _http_fields(item: Fetched) -> dict:
    return {
        "url": item.url,
        "retrieved_utc": item.retrieved_utc,
        "http_status": item.status,
        "last_modified": item.headers.get("Last-Modified"),
        "etag": item.headers.get("ETag"),
        "content_length": item.headers.get("Content-Length"),
    }


def run(
    root: Path | None = None,
    fetcher=fetch,
    sources: dict[str, str] | None = None,
    base_url: str = config.CAPTURE_BASE_URL,
    workers: int = WORKERS,
) -> dict:
    """Fetch every listed file from every source, retain new versions, append the manifest."""
    root = root or config.CAPTURE2026_DIR
    sources = sources or config.CAPTURE_SOURCES
    root.mkdir(parents=True, exist_ok=True)
    run_id = utc_now()
    latest = _load_latest(root)
    records: list[dict] = []

    for source, pattern in sources.items():
        index = fetcher(f"{base_url}{source}/")
        index_record = {"kind": "index", "run_id": run_id, "source": source, **_http_fields(index)}
        if index.body is None or index.status != 200:
            records.append({**index_record, "status": "failed", "error": index.error})
            continue
        sha, relative = _retain(root, source, "_index.html", index.body)
        names = parse_index(index.body.decode("utf-8", errors="replace"), pattern)
        records.append(
            {**index_record, "status": "ok", "bytes": len(index.body), "sha256": sha,
             "version": relative, "files_listed": len(names)}
        )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(fetcher, [f"{base_url}{source}/{name}" for name in names]))

        for name, item in zip(names, results):
            key = f"{source}/{name}"
            record = {"kind": "file", "run_id": run_id, "source": source, "filename": name, **_http_fields(item)}
            if item.body is None or item.status != 200:
                records.append({**record, "status": "failed", "error": item.error})
                continue
            sha, relative = _retain(root, source, name, item.body)
            previous = latest.get(key)
            status = "new" if previous is None else ("unchanged" if previous == sha else "changed")
            latest[key] = sha
            records.append({**record, "status": status, "bytes": len(item.body), "sha256": sha, "version": relative})

        # A file that drops off the live listing keeps its retained versions; the
        # disappearance itself is provenance (invest b-decks are removed upstream).
        listed = set(names)
        for key in sorted(k for k in latest if k.startswith(f"{source}/") and k.split("/", 1)[1] not in listed):
            records.append(
                {"kind": "file", "run_id": run_id, "source": source, "filename": key.split("/", 1)[1],
                 "status": "absent_upstream", "sha256": latest[key]}
            )

    counts: dict[str, int] = {}
    for record in records:
        if record["kind"] == "file":
            counts[record["status"]] = counts.get(record["status"], 0) + 1
    failures = sum(1 for record in records if record["status"] == "failed")
    summary = {
        "kind": "run",
        "run_id": run_id,
        "finished_utc": utc_now(),
        "base_url": base_url,
        "counts": counts,
        "failures": failures,
        "ok": failures == 0,
    }

    with (root / MANIFEST).open("a") as handle:
        for record in records + [summary]:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    _write_json_atomically(root / LATEST, latest)
    _write_indexes(root)
    return summary


def _manifest_records(root: Path) -> list[dict]:
    path = root / MANIFEST
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_indexes(root: Path) -> None:
    """Regenerate `files.sha256` and `provenance.json` from the manifest.

    Both are derived views. The manifest is the record; these exist so the collection
    follows the repository's convention and so `shasum -a 256 -c files.sha256` works.
    """
    records = _manifest_records(root)
    versions = sorted({(r["version"], r["sha256"]) for r in records if r.get("version")})
    (root / "files.sha256").write_text("".join(f"{sha}  ./{path}\n" for path, sha in versions))
    runs = [r for r in records if r["kind"] == "run"]
    _write_json_atomically(
        root / "provenance.json",
        {
            "collection": "capture2026",
            "base_url": config.CAPTURE_BASE_URL,
            "sources": config.CAPTURE_SOURCES,
            "record": MANIFEST,
            "versions_retained": len(versions),
            "runs": [{key: run[key] for key in ("run_id", "finished_utc", "counts", "failures", "ok")} for run in runs],
            "verifications": [r for r in records if r["kind"] == "verify"],
        },
    )


def verify(root: Path | None = None) -> dict:
    """Re-hash every retained version against the manifest; append the result.

    Run against a restored copy (`--root`) this is the restoration check the protocol
    requires after each dated archive.
    """
    root = root or config.CAPTURE2026_DIR
    records = _manifest_records(root)
    expected = {r["version"]: r["sha256"] for r in records if r.get("version")}
    missing, mismatched = [], []
    for relative, sha in sorted(expected.items()):
        path = root / relative
        if not path.exists():
            missing.append(relative)
        elif sha256_file(path) != sha:
            mismatched.append(relative)
    unresolved = [
        key for key, sha in _load_latest(root).items()
        if not (root / VERSIONS / key / sha).exists()
    ]
    result = {
        "kind": "verify",
        "verified_utc": utc_now(),
        "root": str(root),
        "versions_checked": len(expected),
        "missing": missing,
        "mismatched": mismatched,
        "latest_unresolved": unresolved,
        "ok": not (missing or mismatched or unresolved),
    }
    with (root / MANIFEST).open("a") as handle:
        handle.write(json.dumps(result, sort_keys=True) + "\n")
    _write_indexes(root)
    return result


def version_paths(source: str, root: Path | None = None, as_of: str | None = None) -> dict[str, Path]:
    """Filename -> retained path for one source, newest version at or before `as_of`.

    `as_of` (ISO UTC) reproduces what a past capture held: the prospective test is
    scored first against the frozen working b-deck capture, then against final best
    track, and the two must stay separately recoverable.
    """
    root = root or config.CAPTURE2026_DIR
    chosen: dict[str, tuple[str, str]] = {}
    for record in _manifest_records(root):
        if record["kind"] != "file" or record.get("source") != source or not record.get("version"):
            continue
        if as_of is not None and record["retrieved_utc"] > as_of:
            continue
        previous = chosen.get(record["filename"])
        if previous is None or record["retrieved_utc"] >= previous[0]:
            chosen[record["filename"]] = (record["retrieved_utc"], record["version"])
    return {name: root / relative for name, (_, relative) in sorted(chosen.items())}
