# NHC MESSAGES `stext` Archive, 2016-2023

Operational SHIPS `stext` files from the NHC ATCF annual MESSAGES archive, one directory per archive year.
This collection is the source of the SHIPS-RII secondary reference only: the operational 30 kt / 24 h rapid-intensification probability, matched exactly to eligible cases by `tcri rii-coverage`.
No label, candidate predictor, or partition depends on it.

| Item | Value |
|---|---|
| Source | `https://ftp.nhc.noaa.gov/atcf/archive/MESSAGES/<YEAR>/stext/`; 2020 is one level deeper, at `2020/stext/2020/` |
| Retrieved | 2026-10-15 01:41 to 01:49 UTC |
| Files | 7,261 `*_ships.txt` across eight year directories, 62,639,588 bytes; 38 are zero bytes on the server |
| Integrity manifest | [`files.sha256`](files.sha256), covering every file, the directory-index snapshots and file lists, the base URLs, and the retrieval timestamps; per-year URL, counts, and bytes in [`provenance.json`](provenance.json) |
| Coverage audit | [`../../reports/rii-coverage.md`](../../reports/rii-coverage.md) |

The payload (year directories, `index/` snapshots of each directory listing, `fetch.log`) is gitignored and refetchable.
To refetch, request each year's `base_url` plus each filename in `index/<YEAR>-files.txt`; the index snapshots pin which files the directory listed, and `files.sha256` pins their bytes.
Server modification times were preserved on disk.

## Layout

Filenames follow `YYMMDDCC<basin><storm-number><season-year>_ships.txt`, the same 14-character stem convention (`YYMMDDHH`, basin, storm number, two-digit season) as the [2026 capture](../rt2026/README.md#file-layout-and-identity).
Field meanings are in the [`stext` data dictionary](../rt2026/stext-data-dictionary.md).

## Reading Cautions

* A year directory is not a season: the 2017 directory holds three empty 2016 files and the 2023 directory holds 23 files from early 2024.
  Take the season from the stem.
* One stem appears in two year directories.
* Two RI layouts occur.
  Most files carry the `Matrix of RI probabilities`; 39 off-season January 2016 files carry only the legacy `Prob of RI for 30 kt RI threshold=` line at whole-percent precision.
* `999.0%` and `999%` are missing-value sentinels, not probabilities.
* Some 2023 files print a `DTOPS` matrix row wider than the header; read matrix rows by column position, not token order.
* The annual archive is assembled after the season.
  It records historical guidance, not what was available at issuance time.
