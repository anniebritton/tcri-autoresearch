# HURDAT2 final best track

NHC post-storm best-track reanalysis for the Atlantic and the eastern/central North Pacific.
This is the study's single source of outcome labels.

## Snapshot Manifest

| Item | Value |
|---|---|
| Source index | [NHC HURDAT2 directory](https://www.nhc.noaa.gov/data/hurdat/) |
| Atlantic | `hurdat2-1851-2025-02272026.txt`, 7,082,381 bytes |
| Eastern/central Pacific | `hurdat2-nepac-1949-2025-02272026.txt`, 4,083,231 bytes |
| Retrieved | 2026-08-19 UTC |
| Coverage | Through the 2025 season |
| Provenance | [`provenance.json`](provenance.json) |
| Integrity manifest | [`files.sha256`](files.sha256) |

The payload is gitignored; documentation, provenance, and checksums stay tracked.

## Format

* A header line gives the ATCF identifier, storm name, and the number of data rows that follow.
* Each data row gives date, UTC time, record identifier, status, latitude and longitude with hemisphere
  letters, maximum sustained wind in knots, minimum pressure, and wind radii.
* `-999` marks a missing value.

`tcri.parse.hurdat2` verifies each header's promised row count against the rows actually read, so a truncated
or misaligned file fails loudly rather than silently shortening a storm.

## Label Use

The outcome is the change in best-track maximum wind between an initialization and the point 24 hours later,
matched on the same ATCF identifier. Status at initialization drives the tropical-stage eligibility test:
`TD`, `TS`, and `HU` are tropical; `SD`, `SS`, `EX`, `LO`, `DB`, and `WV` are not.

## Revision Caution

Best track is a post-storm reanalysis and a label can change in a later revision. The filename embeds a
revision date and the provenance record pins the content hash, so a future refresh can be compared against
this one rather than silently replacing it.

The join must also check whether a later HURDAT2 revision changed an intensity or position that CIRA used when
building the developmental record. That audit is not yet done.
