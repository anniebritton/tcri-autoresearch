"""Tests for the versioned NHC capture.

The claims: a changed upstream file is kept as a new version and never overwrites the
old bytes; every retrieval is in the append-only manifest; a failed fetch makes the
command exit non-zero; `--verify` catches damaged or missing versions; and a past
capture state can be reproduced. No test touches the network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from tcri import capture, cli
from tcri.capture import Fetched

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


def test_retained_version_is_never_overwritten(tmp_path):
    sha, relative = capture._retain(tmp_path, "btk", "bal012026.dat", b"x")
    target = tmp_path / relative
    target.write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="no longer matches"):
        capture._retain(tmp_path, "btk", "bal012026.dat", b"x")
    assert target.read_bytes() == b"damaged"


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
    server = FakeServer({"bep902026.dat": b"invest\n"})
    _run(tmp_path, server)
    server.files.clear()
    _run(tmp_path, server)
    assert [r["status"] for r in _records(tmp_path) if r["kind"] == "file"] == ["new", "absent_upstream"]
    assert any((tmp_path / "versions" / "btk" / "bep902026.dat").iterdir())


def test_verify_detects_damage_and_missing_versions(tmp_path):
    _run(tmp_path, FakeServer({"bal012026.dat": b"a\n", "bal022026.dat": b"b\n"}))
    assert capture.verify(tmp_path)["ok"]

    one, two = sorted((tmp_path / "versions" / "btk").glob("bal*/*"))
    one.write_bytes(b"tampered")
    two.unlink()
    result = capture.verify(tmp_path)
    assert not result["ok"]
    assert len(result["mismatched"]) == 1 and len(result["missing"]) == 1
    assert _records(tmp_path)[-1]["kind"] == "verify"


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
