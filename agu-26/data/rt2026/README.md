# 2026 real-time SHIPS capture manifest

Sources: https://ftp.nhc.noaa.gov/atcf/lsdiag/ and https://ftp.nhc.noaa.gov/atcf/stext/
Fetched: 2026-08-03 UTC
Coverage: 2026-03-06 through 2026-08-02, Atlantic, eastern Pacific, and central Pacific.

The payload is gitignored. NHC later retains `lsdiag` and `stext` in its annual
[`archive/MESSAGES/`](https://ftp.nhc.noaa.gov/atcf/archive/MESSAGES/) tree, but files can be corrected or replaced
before that archive is assembled. This in-season capture preserves the version retrieved on the stated date. The
checksum manifest verifies retained bytes; by itself it does not prove their source or make missing bytes
recoverable.

Verify with: shasum -a 256 -c files.sha256

* lsdiag files: 314
* stext files: 308
* total bytes: 8271713

The two `.filelist` retrieval aids are not data files and are not included in these counts or checksums.

Future captures must also retain versioned public a-decks and working b-decks, plus source URLs, UTC retrieval
times, byte counts, and checksums. Append manifest entries when an upstream file changes; do not replace the
record of an earlier version.
