# Data guide

This directory contains data retained for the AGU 2026 research workstream. Start with the README for the
specific collection; field-level interpretation belongs in that collection's data dictionaries, not in analysis
code or filenames.

## Collections

| Collection | Contents | Coverage | Raw data in Git? | Documentation |
|---|---|---|---|---|
| [`rt2026/`](rt2026/) | Real-time NHC SHIPS regression inputs (`lsdiag`) and diagnostic/model output (`stext`) | 2026-03-06 through 2026-08-02 | No; checksums and documentation only | [`rt2026/README.md`](rt2026/README.md), [`lsdiag` dictionary](rt2026/lsdiag-data-dictionary.md), [`stext` dictionary](rt2026/stext-data-dictionary.md) |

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

## Repository behavior

The raw payload is intentionally ignored by Git. A fresh clone therefore includes the documentation and
`files.sha256`, but not the files that the manifest verifies. Do not interpret a successful clone as a complete
data delivery.
