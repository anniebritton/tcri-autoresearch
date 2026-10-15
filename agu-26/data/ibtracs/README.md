# IBTrACS

International Best Track Archive for Climate Stewardship, version 04r01, North Atlantic and eastern Pacific basin files.

This collection is a cross-check, not a data source.
It is used only by `tcri check-identity`, which compares the physical-cyclone mapping built from HURDAT2 and the developmental files against IBTrACS storm identifiers (`SID`).
No label, predictor, or partition depends on it.

| Item | Value |
|---|---|
| Source | [NCEI IBTrACS v04r01 CSV access](https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/) |
| Retrieved | 2026-10-15 00:28 UTC |
| Upstream last modified | 2026-10-13 |
| Files | `ibtracs.NA.list.v04r01.csv`, `ibtracs.EP.list.v04r01.csv` |
| Integrity manifest | [`files.sha256`](files.sha256); retrieval details in [`provenance.json`](provenance.json) |

The CSV payload is gitignored and refetchable; the version name is fixed while the content is updated in place, so the content hash pins the bytes.

## Reading Cautions

* Use only rows whose `USA_AGENCY` begins `hurdat`.
  Rows sourced from JTWC reuse NHC ATCF numbers for unrelated or pre-genesis tracks: two JTWC fixes on Henriette (1989) carry `EP121989`, which in HURDAT2 is Ismael, and several 1982 JTWC-only tracks carry the numbers of named NHC storms.
* `USA_ATCF_ID` can hold several identifiers joined by a colon.
* Since 2016, NHC keeps a storm's Atlantic number through a crossing into the eastern Pacific, so IBTrACS never carries the eastern-Pacific number the operational SHIPS files assign to that leg.
* The second CSV row holds units, not data.

## Citation

Knapp, K. R., M. C. Kruk, D. H. Levinson, H. J. Diamond, and C. J. Neumann, 2010: The International Best Track Archive for Climate Stewardship (IBTrACS). *Bull. Amer. Meteor. Soc.*, 91, 363-376, doi:10.1175/2009BAMS2755.1.

Gahtan, J., and Coauthors, 2024: International Best Track Archive for Climate Stewardship (IBTrACS) project, version 4r01. NOAA NCEI, doi:10.25921/82ty-9e16.
