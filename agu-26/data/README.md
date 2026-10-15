# Data guide

This directory contains data retained for the AGU 2026 research workstream. Start with the README for the
specific collection; field-level interpretation belongs in that collection's data dictionaries, not in analysis
code or filenames.

## Collections

| Collection | Contents | Coverage | Raw data in Git? | Documentation |
|---|---|---|---|---|
| [`dev-ships/`](dev-ships/) | CIRA SHIPS developmental predictors; the source of every candidate-visible feature | 1982 through 2023 | No; provenance and checksums only | [`dev-ships/README.md`](dev-ships/README.md) |
| [`hurdat2/`](hurdat2/) | NHC HURDAT2 final best track; the single source of outcome labels | Through the 2025 season | No; provenance and checksums only | [`hurdat2/README.md`](hurdat2/README.md) |
| [`ibtracs/`](ibtracs/) | IBTrACS v04r01 storm identifiers; a cross-check on the physical-cyclone mapping only | Through 2026-10-13 upstream | No; provenance and checksums only | [`ibtracs/README.md`](ibtracs/README.md) |
| [`landmask/`](landmask/) | Natural Earth 1:10m land, v5.1.1; the land mask for the position-only eligibility rule | n/a | No; provenance and checksums only | [`landmask/README.md`](landmask/README.md) |
| [`rt2026/`](rt2026/) | Real-time NHC SHIPS regression inputs (`lsdiag`) and diagnostic/model output (`stext`) | 2026-03-06 through 2026-10-14 | No; checksums and documentation only | [`rt2026/README.md`](rt2026/README.md), [`lsdiag` dictionary](rt2026/lsdiag-data-dictionary.md), [`stext` dictionary](rt2026/stext-data-dictionary.md) |
| [`nhc-archive-stext/`](nhc-archive-stext/) | NHC MESSAGES archive SHIPS `stext`; the source of the SHIPS-RII secondary reference only | 2016 through 2023 archive years | No; provenance and checksums only | [`nhc-archive-stext/README.md`](nhc-archive-stext/README.md) |
| [`capture2026/`](capture2026/) | Versioned weekly capture of NHC `lsdiag`, `stext`, public a-decks, and working b-decks; the source of the 2026 real-time path | Files listed upstream at each run; first run 2026-10-15 | No; README, `provenance.json`, and `files.sha256` only | [`capture2026/README.md`](capture2026/README.md) |
| [`docs/`](docs/) | Format and predictor documentation for the two historical collections | n/a | No; checksums only | pinned in `docs/provenance.json` |
| `derived/` | Rebuildable parquet tables and the physical-cyclone mapping | n/a | No; regenerate with the CLI | n/a |

## Important distinction

The two RT2026 file types are related but are not interchangeable:

* `lsdiag` is the machine-oriented input to the SHIPS regression model. It contains storm-centered environmental
  predictors and a forecast-time grid.
* `stext` is human-readable diagnostic/model guidance. It contains SHIPS, decay-SHIPS, and LGEM intensity
  forecasts, predictor summaries, rapid-intensification guidance, and optional diagnostic blocks.

NOAA describes these feeds as real-time automated data that may contain errors, may be revised, and may differ
from official NHC products. Quality-control them before scientific use. See the
[NHC ATCF README](https://ftp.nhc.noaa.gov/atcf/README) and the collection README for the capture-specific
limitations.

## Historical versus real-time predictors

`dev-ships` and `rt2026` both hold SHIPS predictor records, and they are not interchangeable.

* Positive-lead columns in the developmental files are post-initialization analyses along the best track.
* Positive-lead columns in the real-time files describe forecast conditions along an operational track.

Treating them as the same field injects future information historically and mismatches provenance
prospectively. Both are excluded from every candidate-visible feature.

## Repository behavior

Every raw payload is intentionally ignored by Git. A fresh clone includes each collection's documentation,
`provenance.json`, and `files.sha256`, but not the files those manifests verify. Do not interpret a successful
clone as a complete data delivery.

Derived tables under `derived/` are also ignored. Rebuild them with `uv run tcri build-dataset` and
`uv run tcri resolve-identity`; the manifests, not the derived tables, are the integrity record.

The derived case table holds outcome labels for every partition, including the locked test. It must not be on
a filesystem an agent can reach; see [`../reports/agent-isolation.md`](../reports/agent-isolation.md).
