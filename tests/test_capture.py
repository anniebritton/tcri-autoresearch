"""Tests for the versioned NHC capture.

The claims: a changed upstream file is kept as a new version and never overwrites the
old bytes; every retrieval is in the append-only manifest; a failed fetch makes the
command exit non-zero; `--verify` catches damaged or missing versions; and a past
capture state can be reproduced. No test touches the network.
"""

from __future__ import annotations

import argparse
import http.client
import json
import stat
from pathlib import Path

import pytest

from tcri import capture, cli, config
from tcri.capture import Fetched


@pytest.fixture(autouse=True)
def isolated_collection(tmp_path_factory, monkeypatch):
    """No test may write to the real capture collection, including its verification log."""
    monkeypatch.setattr(config, "CAPTURE2026_DIR", tmp_path_factory.mktemp("primary"))

BASE = "https://example.invalid/atcf/"
SOURCES = {"btk": r"^b(al|ep|cp)\d{2}2026\.dat$"}


class FakeServer:
    """Serves an Apache-style index plus files from a dict; `None` content means HTTP 500."""

    def __init__(self, files: dict[str, bytes | None]):
        self.files = dict(files)
        self.calls: list[str] = []

    def __call__(self, url: str) -> Fetched:
        self.calls.append(url)
        name = url.rsplit("/", 1)[1]
        if name == "":
            listing = "".join(f'<a href="{n}">{n}</a>\n' for n in self.files)
            listing += '<a href="?C=N;O=D">Name</a><a href="bal012025.dat">old</a>'
            return Fetched(url, capture.utc_now(), 200, {"Last-Modified": "x"}, listing.encode())
        body = self.files[name]
        if body is None:
            return Fetched(url, capture.utc_now(), 500, error="HTTP 500")
        return Fetched(url, capture.utc_now(), 200, {"ETag": '"e"', "Content-Length": str(len(body))}, body)


def _run(root: Path, server: FakeServer) -> dict:
    return capture.run(root, fetcher=server, sources=SOURCES, base_url=BASE, workers=2)


def _records(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / capture.MANIFEST).read_text().splitlines()]


def test_index_parsing_keeps_only_the_season_and_basins():
    html = '<a href="bal012026.dat">x</a><a href="bwp012026.dat">x</a><a href="bal012025.dat">x</a><a href="/atcf/">p</a>'
    assert capture.parse_index(html, SOURCES["btk"]) == ["bal012026.dat"]


def test_changed_upstream_file_is_a_new_version_and_old_bytes_survive(tmp_path):
    server = FakeServer({"bal012026.dat": b"first\n"})
    assert _run(tmp_path, server)["counts"] == {"new": 1}
    assert _run(tmp_path, server)["counts"] == {"unchanged": 1}

    server.files["bal012026.dat"] = b"corrected in place\n"
    assert _run(tmp_path, server)["counts"] == {"changed": 1}

    versions = sorted((tmp_path / "versions" / "btk" / "bal012026.dat").iterdir())
    assert sorted(p.read_bytes() for p in versions) == [b"corrected in place\n", b"first\n"]
    statuses = [r["status"] for r in _records(tmp_path) if r["kind"] == "file"]
    assert statuses == ["new", "unchanged", "changed"]


def test_manifest_is_append_only_and_records_http_metadata(tmp_path):
    server = FakeServer({"bal012026.dat": b"a\n"})
    _run(tmp_path, server)
    first = (tmp_path / capture.MANIFEST).read_text()
    _run(tmp_path, server)
    assert (tmp_path / capture.MANIFEST).read_text().startswith(first)

    record = next(r for r in _records(tmp_path) if r["kind"] == "file")
    for key in ("url", "retrieved_utc", "http_status", "etag", "content_length", "bytes", "sha256"):
        assert record[key] is not None
    assert record["url"] == BASE + "btk/bal012026.dat"


def test_retained_version_is_read_only_and_never_overwritten(tmp_path):
    sha, relative = capture._retain(tmp_path, "btk", "bal012026.dat", b"x")
    target = tmp_path / relative
    assert stat.S_IMODE(target.stat().st_mode) == 0o400
    target.chmod(0o600)
    target.write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="no longer matches"):
        capture._retain(tmp_path, "btk", "bal012026.dat", b"x")
    assert target.read_bytes() == b"damaged"


def test_damaged_earlier_copy_is_a_recorded_failure_not_an_abort(tmp_path):
    server = FakeServer({"bal012026.dat": b"a\n", "bal022026.dat": b"b\n"})
    _run(tmp_path, server)
    damaged = next((tmp_path / "versions" / "btk" / "bal012026.dat").iterdir())
    damaged.chmod(0o600)
    damaged.write_bytes(b"rot")
    summary = _run(tmp_path, server)
    assert summary["failures"] == 1 and summary["counts"] == {"failed": 1, "unchanged": 1}


def test_fetch_never_raises_on_a_truncated_transfer(monkeypatch):
    def truncated(*args, **kwargs):
        raise http.client.IncompleteRead(b"par", 10)

    monkeypatch.setattr(capture.urllib.request, "urlopen", truncated)
    result = capture.fetch(BASE + "btk/bal012026.dat")
    assert result.body is None and "IncompleteRead" in result.error


def test_short_body_against_content_length_is_a_failure(tmp_path):
    class Short(FakeServer):
        def __call__(self, url):
            item = super().__call__(url)
            if url.endswith(".dat"):
                item.headers["Content-Length"] = "999"
            return item

    summary = _run(tmp_path, Short({"bal012026.dat": b"x"}))
    assert summary["counts"] == {"failed": 1}
    assert not (tmp_path / "versions" / "btk" / "bal012026.dat").exists()


def test_empty_or_collapsed_listing_fails_the_source(tmp_path):
    server = FakeServer({f"bal{n:02d}2026.dat": b"x" for n in range(1, 5)})
    _run(tmp_path, server)
    server.files = {"bal012026.dat": b"x"}  # one of four: a truncated page, not a removal
    summary = _run(tmp_path, server)
    assert not summary["ok"]
    index = [r for r in _records(tmp_path) if r["kind"] == "index"][-1]
    assert index["status"] == "failed" and "1 files against 4" in index["error"]
    server.files = {}
    assert not _run(tmp_path, server)["ok"]


def test_records_already_written_survive_an_interrupted_run(tmp_path):
    class Dies(FakeServer):
        def __call__(self, url):
            if url.endswith("bal022026.dat"):
                raise KeyboardInterrupt
            return super().__call__(url)

    with pytest.raises(KeyboardInterrupt):
        capture.run(tmp_path, fetcher=Dies({"bal012026.dat": b"a", "bal022026.dat": b"b"}),
                    sources=SOURCES, base_url=BASE, workers=1)
    kinds = [(r["kind"], r.get("filename")) for r in _records(tmp_path)]
    assert kinds == [("index", None), ("file", "bal012026.dat")]
    # Nothing was retained without a record.
    assert capture.verify(tmp_path, tmp_path / "log.jsonl")["unrecorded"] == []


def test_failed_fetch_is_logged_and_exits_nonzero(tmp_path):
    server = FakeServer({"bal012026.dat": b"ok\n", "bal022026.dat": None})
    summary = _run(tmp_path, server)
    assert not summary["ok"] and summary["failures"] == 1
    failed = [r for r in _records(tmp_path) if r.get("status") == "failed"]
    assert failed[0]["filename"] == "bal022026.dat" and failed[0]["http_status"] == 500


def test_cli_exits_nonzero_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "run", lambda root: {"ok": False, "failures": 1})
    with pytest.raises(SystemExit) as raised:
        cli.cmd_capture(argparse.Namespace(root=str(tmp_path), verify=False))
    assert raised.value.code == 1


def test_file_removed_upstream_is_recorded_not_deleted(tmp_path):
    server = FakeServer({"bep152026.dat": b"storm\n", "bep902026.dat": b"invest\n"})
    _run(tmp_path, server)
    del server.files["bep902026.dat"]
    assert _run(tmp_path, server)["ok"]
    statuses = [(r["filename"], r["status"]) for r in _records(tmp_path) if r["kind"] == "file"]
    assert statuses[-1] == ("bep902026.dat", "absent_upstream")
    assert any((tmp_path / "versions" / "btk" / "bep902026.dat").iterdir())


def test_verify_detects_damage_and_missing_versions(tmp_path):
    _run(tmp_path, FakeServer({"bal012026.dat": b"a\n", "bal022026.dat": b"b\n"}))
    log = tmp_path.parent / f"{tmp_path.name}-verify.jsonl"
    assert capture.verify(tmp_path, log)["ok"]

    one, two = sorted((tmp_path / "versions" / "btk").glob("bal*/*"))
    one.chmod(0o600)
    one.write_bytes(b"tampered")
    two.unlink()
    (tmp_path / "versions" / "btk" / "bal032026.dat").mkdir()
    (tmp_path / "versions" / "btk" / "bal032026.dat" / "stray").write_bytes(b"no record")
    result = capture.verify(tmp_path, log)
    assert not result["ok"]
    assert len(result["mismatched"]) == 1 and len(result["missing"]) == 1
    assert result["unrecorded"] == ["versions/btk/bal032026.dat/stray"]
    assert len(log.read_text().splitlines()) == 2


def test_verify_writes_nothing_into_the_root_it_checks(tmp_path):
    root = tmp_path / "copy"
    _run(root, FakeServer({"bal012026.dat": b"a\n"}))
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    capture.verify(root, tmp_path / "log.jsonl")
    after = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert before == after


def test_files_sha256_lists_every_retained_version(tmp_path):
    server = FakeServer({"bal012026.dat": b"v1\n"})
    _run(tmp_path, server)
    server.files["bal012026.dat"] = b"v2\n"
    _run(tmp_path, server)
    lines = (tmp_path / "files.sha256").read_text().splitlines()
    assert sum("bal012026.dat/" in line for line in lines) == 2


def test_as_of_reproduces_an_earlier_capture(tmp_path):
    server = FakeServer({"bal012026.dat": b"working\n"})
    _run(tmp_path, server)
    frozen = _records(tmp_path)[-1]["finished_utc"]
    server.files["bal012026.dat"] = b"revised\n"
    # Retrieval times have one-second resolution; force the second run to be later.
    original = capture.utc_now
    capture.utc_now = lambda: "2999-01-01T00:00:00Z"
    try:
        _run(tmp_path, server)
    finally:
        capture.utc_now = original

    assert capture.version_paths("btk", tmp_path, as_of=frozen)["bal012026.dat"].read_bytes() == b"working\n"
    assert capture.version_paths("btk", tmp_path)["bal012026.dat"].read_bytes() == b"revised\n"
