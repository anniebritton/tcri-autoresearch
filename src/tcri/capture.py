"""Versioned capture of the four NHC ATCF real-time sources for the 2026 season.

The protocol needs to show which bytes were available at a given time. NHC corrects
files in place: a-decks and b-decks are cumulative and revised as the season runs, and
`lsdiag` or `stext` files can be replaced before the annual archive is assembled. A
capture that keeps only the newest copy cannot establish what was known earlier, so
every run re-fetches every listed file and keeps each distinct version.

Storage rules:

* A version is stored at `versions/<source>/<filename>/<sha256>`, read-only. The name
  is the content hash, so an unchanged file adds nothing and a changed file can never
  land on an earlier version's path. Writes go through a hard link that fails if the
  target exists; retained bytes are never overwritten.
* `latest.json` maps each `<source>/<filename>` to its newest sha256. It is a pointer
  and is replaced each run; it holds no bytes.
* `manifest.jsonl` is append-only. Each record is written and flushed as soon as its
  file is retained, so an interrupted run still accounts for every byte it kept: one
  record per index page and per file (URL, final URL, UTC retrieval time, HTTP status
  and headers, bytes, sha256, and whether the file was new, changed, unchanged,
  failed, or no longer listed), then one run summary.

A failed fetch, a short body, a damaged earlier copy, or a listing that comes back
empty or far shorter than the files already retained is recorded as a failure and
makes the run exit non-zero, so a scheduled job can alert on it. There is no retry: a
transient failure is cheaper to see and re-run than to hide.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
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

# A listing shorter than this fraction of the files already retained for a source is
# treated as a truncated or maintenance page, not as NHC removing most of a season.
MIN_LISTED_FRACTION = 0.5

MANIFEST = "manifest.jsonl"
LATEST = "latest.json"
VERSIONS = "versions"
VERIFICATIONS = "verifications.jsonl"

_HREF = re.compile(r'href="([^"]+)"')


@dataclass
class Fetched:
    url: str
    retrieved_utc: str
    status: int | None
    headers: dict = field(default_factory=dict)
    body: bytes | None = None
    error: str | None = None
    final_url: str | None = None


def fetch(url: str) -> Fetched:
    """GET one URL, returning the body or the failure. Never raises."""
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
            return Fetched(url, retrieved, response.status, headers, body, final_url=response.geturl())
    except urllib.error.HTTPError as exc:
        return Fetched(url, retrieved, exc.code, error=f"HTTP {exc.code}")
    except Exception as exc:  # a truncated transfer raises http.client.IncompleteRead
        return Fetched(url, retrieved, None, error=f"{type(exc).__name__}: {exc}")


def parse_index(html: str, pattern: str) -> list[str]:
    """Filenames in an Apache directory listing that match the source's pattern."""
    wanted = re.compile(pattern)
    return sorted({name for name in _HREF.findall(html) if wanted.match(name)})


def _retain(root: Path, source: str, filename: str, body: bytes) -> tuple[str, str]:
    """Store one version read-only without overwriting anything; return (sha256, relative path).

    Raises RuntimeError when an earlier copy with this hash no longer matches it.
    """
    sha = hashlib.sha256(body).hexdigest()
    relative = Path(VERSIONS) / source / filename / sha
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".partial-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(body)
        os.chmod(temporary, stat.S_IRUSR)
        try:
            os.link(temporary, target)
        except FileExistsError:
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
        "final_url": item.final_url,
        "retrieved_utc": item.retrieved_utc,
        "http_status": item.status,
        "last_modified": item.headers.get("Last-Modified"),
        "etag": item.headers.get("ETag"),
        "content_length": item.headers.get("Content-Length"),
    }


def _body_problem(item: Fetched) -> str | None:
    """Why a response cannot be retained as a version, or None."""
    if item.body is None or item.status != 200:
        return item.error or f"HTTP {item.status}"
    declared = item.headers.get("Content-Length")
    if declared is not None and declared.isdigit() and int(declared) != len(item.body):
        return f"received {len(item.body)} bytes, Content-Length {declared}"
    return None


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
    counts: dict[str, int] = {}
    failures = 0

    with (root / MANIFEST).open("a") as manifest:

        def emit(record: dict) -> None:
            nonlocal failures
            if record["kind"] == "file":
                counts[record["status"]] = counts.get(record["status"], 0) + 1
            failures += record.get("status") == "failed"
            manifest.write(json.dumps(record, sort_keys=True) + "\n")
            manifest.flush()

        for source, pattern in sources.items():
            index = fetcher(f"{base_url}{source}/")
            index_record = {"kind": "index", "run_id": run_id, "source": source, **_http_fields(index)}
            problem = _body_problem(index)
            names: list[str] = []
            if problem is None:
                names = parse_index(index.body.decode("utf-8", errors="replace"), pattern)
                retained = sum(1 for key in latest if key.startswith(f"{source}/"))
                if not names or len(names) < MIN_LISTED_FRACTION * retained:
                    problem = f"listing has {len(names)} files against {retained} retained"
            if problem is not None:
                emit({**index_record, "status": "failed", "error": problem})
                continue
            sha, relative = _retain(root, source, "_index.html", index.body)
            emit({**index_record, "status": "ok", "bytes": len(index.body), "sha256": sha,
                  "version": relative, "files_listed": len(names)})

            urls = [f"{base_url}{source}/{name}" for name in names]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for name, item in zip(names, pool.map(fetcher, urls)):
                    key = f"{source}/{name}"
                    record = {"kind": "file", "run_id": run_id, "source": source, "filename": name,
                              **_http_fields(item)}
                    problem = _body_problem(item)
                    if problem is None:
                        try:
                            sha, relative = _retain(root, source, name, item.body)
                        except RuntimeError as exc:
                            problem = str(exc)
                    if problem is not None:
                        emit({**record, "status": "failed", "error": problem})
                        continue
                    previous = latest.get(key)
                    status = "new" if previous is None else ("unchanged" if previous == sha else "changed")
                    latest[key] = sha
                    emit({**record, "status": status, "bytes": len(item.body), "sha256": sha, "version": relative})

            # A file that drops off the live listing keeps its retained versions; the
            # disappearance itself is provenance (invest b-decks are removed upstream).
            listed = set(names)
            for key in sorted(k for k in latest if k.startswith(f"{source}/") and k.split("/", 1)[1] not in listed):
                emit({"kind": "file", "run_id": run_id, "source": source, "filename": key.split("/", 1)[1],
                      "status": "absent_upstream", "sha256": latest[key]})
            _write_json_atomically(root / LATEST, latest)

        summary = {
            "kind": "run",
            "run_id": run_id,
            "finished_utc": utc_now(),
            "base_url": base_url,
            "counts": counts,
            "failures": failures,
            "ok": failures == 0,
        }
        emit(summary)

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
    log = root / VERIFICATIONS
    checks = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    _write_json_atomically(
        root / "provenance.json",
        {
            "collection": "capture2026",
            "base_url": config.CAPTURE_BASE_URL,
            "sources": config.CAPTURE_SOURCES,
            "record": MANIFEST,
            "versions_retained": len(versions),
            "runs": [{key: run[key] for key in ("run_id", "finished_utc", "counts", "failures", "ok")} for run in runs],
            "verifications": [{k: v for k, v in c.items() if not isinstance(v, list)} for c in checks],
        },
    )


def verify(root: Path | None = None, log: Path | None = None) -> dict:
    """Re-hash every retained version against the manifest, without writing to `root`.

    Reports versions the manifest names that are missing or damaged, `latest.json`
    pointers that resolve to nothing, and files under `versions/` that no manifest
    record names (left by an interrupted run or added by hand). The result is appended
    to `log`, by default the primary collection's `verifications.jsonl`, so a restored
    copy on read-only media can be checked. Run against such a copy (`--root`), this
    is the restoration check the protocol requires after each dated archive.
    """
    root = root or config.CAPTURE2026_DIR
    log = log or config.CAPTURE2026_DIR / VERIFICATIONS
    records = _manifest_records(root)
    expected = {r["version"]: r["sha256"] for r in records if r.get("version")}
    missing, mismatched = [], []
    for relative, sha in sorted(expected.items()):
        path = root / relative
        if not path.exists():
            missing.append(relative)
        elif sha256_file(path) != sha:
            mismatched.append(relative)
    versions_dir = root / VERSIONS
    on_disk = (
        {str(path.relative_to(root)) for path in versions_dir.rglob("*") if path.is_file()}
        if versions_dir.exists() else set()
    )
    unrecorded = sorted(on_disk - set(expected))
    unresolved = [key for key, sha in _load_latest(root).items() if not (versions_dir / key / sha).exists()]
    result = {
        "kind": "verify",
        "verified_utc": utc_now(),
        "root": str(root),
        "versions_checked": len(expected),
        "missing": missing,
        "mismatched": mismatched,
        "unrecorded": unrecorded,
        "latest_unresolved": unresolved,
        "ok": not (missing or mismatched or unrecorded or unresolved),
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write(json.dumps(result, sort_keys=True) + "\n")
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
