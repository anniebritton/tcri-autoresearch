# 2026 Versioned Capture

Versioned retrievals of the four NHC ATCF real-time sources the protocol requires for 2026: `lsdiag`, `stext`, public a-decks (`aid_public`), and working b-decks (`btk`).
Only 2026 Atlantic (`AL`), eastern-Pacific (`EP`), and central-Pacific (`CP`) files are kept.
Written by `uv run tcri capture` (`src/tcri/capture.py`).

| Item | Value |
|---|---|
| Source | [NHC ATCF server](https://ftp.nhc.noaa.gov/atcf/): `lsdiag/`, `stext/`, `aid_public/`, `btk/` |
| First run | 2026-10-15 02:31 UTC, 2,370 files, all new, no failures |
| First restoration check | 2026-10-15 02:33 UTC, 2,374 versions re-hashed, all matched |
| Integrity manifest | [`files.sha256`](files.sha256), every retained version |
| Run summaries | [`provenance.json`](provenance.json) |

Coverage follows the files NHC lists at each run.
An audit date is not a data date: a run that finds nothing new does not extend coverage.

## Layout

* `versions/<source>/<filename>/<sha256>` holds the bytes of each distinct version of a file, mode `0400`.
  The name is the content hash, so an unchanged file adds nothing and a corrected file is kept beside the earlier one.
  Writes use a hard link that fails if the target exists; retained bytes are never overwritten.
  Each source's index page is kept the same way under `_index.html`, so the listing a run saw, with its upstream modification times, is recoverable.
* `manifest.jsonl` is append-only.
  Each run adds one record per index and per file, written and flushed as the file is retained: URL, final URL, UTC retrieval time, HTTP status, `Last-Modified`, `ETag`, `Content-Length`, bytes, sha256, the version path, and one of `new`, `changed`, `unchanged`, `failed`, or `absent_upstream`; then one run summary.
* `latest.json` points each `<source>/<filename>` at its newest sha256.
  It is a pointer, rewritten each run, and holds no bytes.
* `verifications.jsonl` receives every `--verify` result, whichever copy was checked.
* `files.sha256` and `provenance.json` are regenerated from the manifest after each run.

A run records a failure, and exits non-zero, for a failed or truncated fetch, a body shorter than its `Content-Length`, a damaged earlier copy, or a listing that is empty or under half the files already retained for that source.

`versions/`, `manifest.jsonl`, `latest.json`, and `verifications.jsonl` are the payload and are gitignored; they travel together.
`README.md`, `files.sha256`, and `provenance.json` are tracked.
A checksum commit is an index and integrity check, not proof that the bytes came from NHC.

`gzip` a-decks are stored as served and never decompressed in place.
NHC removes invest b-decks after an invest is renumbered or dropped; the capture records that as `absent_upstream` and keeps every earlier version.

## Relation To `rt2026`

[`../rt2026/`](../rt2026/) is the pre-existing manual `lsdiag` and `stext` capture, from 2026-08-03 through 2026-10-14, and remains the baseline for those two sources.
It is not moved or rewritten.
On the first run all 2,277 `rt2026` files were listed upstream and byte-identical to their retained copies; four new files (`26101500EP20` and `26101500EP21`, both types) had been posted since.
From this run on, `lsdiag` and `stext` changes are versioned here; a-decks and b-decks exist only here.

## Commands

```sh
uv run tcri capture            # fetch, retain new and changed versions, append the manifest
uv run tcri capture --verify   # re-hash every retained version; list unrecorded files
```

Both exit non-zero on any failed fetch or any missing, damaged, unrecorded, or unresolved version.
`--root DIR` points either command at another copy of the collection; `--verify` never writes into the root it checks.

## Restoration Test

The protocol requires at least two storage locations and a recorded restoration check after each dated archive.
Only one location exists today; choosing the second is the study lead's decision.

1. Copy the payload and its manifest to the second location, for example `rsync -a agu-26/data/capture2026/ /Volumes/<backup>/capture2026/`.
2. Run `uv run tcri capture --verify --root /Volumes/<backup>/capture2026`; the copy may be read-only.
3. Confirm `"ok": true` and that `versions_checked` equals the count in the primary's latest verification.
   The record lands in the primary's `verifications.jsonl` and in `provenance.json` after the next run.

## Scheduling

The protocol calls for a capture at least weekly and once more after the last eligible outcome (30 November 18 UTC).
[`scripts/com.quantumrise.tcri-capture.plist.template`](../../../scripts/com.quantumrise.tcri-capture.plist.template) is a launchd template that runs [`scripts/run-capture.sh`](../../../scripts/run-capture.sh) every Monday at 12:00 local time and on 1 December.
The script runs the capture and then `--verify`, appends both to `~/Library/Logs/tcri-capture/capture.log` with a `FAILED` line on any non-zero exit, and exits with that status, which launchd records.
That log is the alert; someone has to read it after each scheduled run.

The job is not installed.
To install it, from the main checkout on the default branch:

```sh
mkdir -p ~/Library/Logs/tcri-capture
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" scripts/com.quantumrise.tcri-capture.plist.template \
  > ~/Library/LaunchAgents/com.quantumrise.tcri-capture.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.quantumrise.tcri-capture.plist
launchctl kickstart gui/$(id -u)/com.quantumrise.tcri-capture   # one immediate run to confirm
```

launchd runs a missed calendar job when the machine wakes, but not while it is off, and a job that never starts writes nothing: check that the log gained an entry each week.
The December entry recurs yearly, so unload the job after the season with `launchctl bootout gui/$(id -u)/com.quantumrise.tcri-capture`.

## Cautions

NOAA describes these as automated real-time products that may be revised and may differ from official NHC products; see the [NHC ATCF README](https://ftp.nhc.noaa.gov/atcf/README).
B-decks are working best track, not final HURDAT2, and are revised during and after the season.
They hold the 2026 outcome labels; keep this collection off any filesystem an agent can reach.
