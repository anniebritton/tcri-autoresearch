# SHIPS-RII Matched Coverage, 2016-2023

Measurement for the protocol-freeze gate "SHIPS-RII `stext` probability coverage and exact matching are measured for 2016–2023".
Reproduce with `uv run python -m tcri.cli rii-coverage`, which also writes the case-level match to `agu-26/data/derived/shipsrii_matched.parquet`.

Inputs are the NHC MESSAGES `stext` archive retrieved 2026-10-15 (pinned in [`../data/nhc-archive-stext/provenance.json`](../data/nhc-archive-stext/provenance.json)) and the evaluator's eligible case table under the position-only land rule.
Code: `src/tcri/parse/stext.py` (parser), `src/tcri/shipsrii.py` (matching and coverage), `tests/test_stext.py`.

This audit reads case identifiers only.
No outcome label is joined, and no Brier score, event rate, or skill is computed for any season.
The matching function refuses a case table carrying any column beyond the identifiers.

## Result

Of 5,266 eligible cases in 2016-2023, 4,908 (93.2 percent) have an exactly matched operational SHIPS-RII 30 kt / 24 h probability.

| Period | Eligible | Matched file | Usable probability | Coverage |
| --- | --- | --- | --- | --- |
| Validation, 2016-2020 | 3,491 | 3,319 | 3,216 | 0.921 |
| Locked test, 2021-2023 | 1,775 | 1,692 | 1,692 | 0.953 |
| All | 5,266 | 5,011 | 4,908 | 0.932 |

"Matched file" counts non-empty matched files; a zero-byte file is not guidance.
Coverage counts guidance availability only.
The locked-test rows are case counts, the same identifiers the evaluator already holds; no locked outcome was read.

### By Season And Basin

| Season | Basin | Eligible | Matched file | Usable probability | Via physical cyclone | Coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | AL | 329 | 311 | 280 | 2 | 0.851 |
| 2016 | EP | 450 | 434 | 429 | 0 | 0.953 |
| 2017 | AL | 318 | 296 | 267 | 0 | 0.840 |
| 2017 | EP | 322 | 298 | 286 | 0 | 0.888 |
| 2018 | AL | 297 | 287 | 287 | 0 | 0.966 |
| 2018 | EP | 533 | 516 | 494 | 0 | 0.927 |
| 2019 | AL | 260 | 248 | 244 | 0 | 0.938 |
| 2019 | EP | 295 | 280 | 280 | 0 | 0.949 |
| 2020 | AL | 410 | 389 | 389 | 0 | 0.949 |
| 2020 | EP | 277 | 260 | 260 | 0 | 0.939 |
| 2021 | AL | 261 | 249 | 249 | 0 | 0.954 |
| 2021 | EP | 276 | 265 | 265 | 0 | 0.960 |
| 2022 | AL | 209 | 198 | 198 | 27 | 0.947 |
| 2022 | EP | 316 | 301 | 301 | 0 | 0.953 |
| 2023 | AL | 402 | 381 | 381 | 0 | 0.948 |
| 2023 | EP | 311 | 298 | 298 | 0 | 0.958 |

Coverage is lowest in 2016-2017, driven by all-9 sentinel tables (2016 Atlantic, 2017 both basins).
Only 6 of the 38 zero-byte files fall on eligible cases, all in 2017.
From 2018 every season-basin cell is between 0.927 and 0.966.

## Archive Files

7,261 files were retrieved from the eight year directories; one stem appears in two directories as byte-identical copies, leaving 7,260 distinct stems.
Copies of one stem that differed would fail the audit.
The 2020 files sit one level deeper on the server, under `2020/stext/2020/`.

| Season of file | Probability parsed | Sentinel, no probability | Zero-byte |
| --- | --- | --- | --- |
| 2016 | 936 | 63 | 3 |
| 2017 | 755 | 90 | 35 |
| 2018 | 1,061 | 43 | 0 |
| 2019 | 741 | 6 | 0 |
| 2020 | 987 | 3 | 0 |
| 2021 | 854 | 1 | 0 |
| 2022 | 722 | 5 | 0 |
| 2023 | 928 | 4 | 0 |
| 2024 | 15 | 8 | 0 |

The season is the file's own (from its stem), not its directory: the 2017 directory holds three empty 2016 files and the 2023 directory holds 23 files from early 2024.

* **Failed parses: 0.**
  The parser fails a file whose banner identifier or time disagrees with its filename, whose matrix lacks a `SHIPS-RII` row or `30/24` cell, whose reference cell cannot be placed under a header column, or whose matrix value disagrees with the separate whole-percent `SHIPS Prob RI for 30kt/ 24hr` line.
  None did.
* **Sentinel, no probability: 223** (222 `999.0%` matrix cells, one `999%` legacy line).
  These are missing guidance, recorded as such, never a value.
* **SHIPS-RII 30/24 of exactly 0.0% as issued: 2,694 of the 6,999 files with a probability.**
  These zero forecasts dominate the matched-subset comparison: any candidate is scored against a reference that is exactly zero on a large share of cases.
* **Zero-byte: 38**, empty on the server as well (the directory index lists them at 0 bytes).
* No `LOST`, `DIS`, `xx.x`, `xxx.x`, or `N/A` token occurs in any SHIPS-RII cell.
  Those tokens occur elsewhere in the files; the parser treats each as missing if it ever appears in the reference cell.

### Layouts

* **Matrix (7,183 files).**
  `Matrix of RI probabilities` with `SHIPS-RII`, `Logistic`, `Bayesian`, and `Consensus` rows, and `DTOPS` and `SDCON` rows in later files, at one decimal.
  978 files, including every 2016 matrix file, print seven thresholds and stop at 55/48; the rest add 65/72.
  The value used is the `SHIPS-RII` row at `30/24`, never `Consensus`.
  Fifty 2023 files print a `DTOPS` row wider than the matrix header; only the reference row is read by column position, so that defect does not affect the reference.
* **Legacy (39 files).**
  Off-season January 2016 runs for Alex (`AL012016`) and Pali (`CP012016`) used the 2013 RI index, which prints `Prob of RI for 30 kt RI threshold=` as a whole percent with no matrix.
  That index is the SHIPS-RII of its day; the coarser precision is recorded with each value.

The RI index itself is the operational version of each year: 2016 files carry the "2015" Atlantic and eastern-Pacific RI indices, and the version changes across the period.
The secondary reference is therefore operational guidance as issued, not one fixed model.

## Matching

A case matches a file only when the case's ATCF identifier and initialization time equal the file's stem: basin, storm number, season, and cycle.
Storm number alone is never a key.
When a case's own identifier has no file at that time, it may match a file under another ATCF identifier of the same physical cyclone, only if exactly one such file exists; otherwise matching stops with an error.
That route matched 29 cases: Bonnie 2022 (27) and Otto 2016 (2).
In both, the case's basin field is `AL` while the matched SHIPS-RII file is an eastern-Pacific (`EP`) run, issued after the storm crossed Central America.
The match table carries the file's own basin as `file_basin` beside the case's `basin`.
Basin-separate scoring of the reference must decide which stratum these cases count in; that decision belongs with the deduplication review and is not made here.

### Eligible Cases Without A Probability

* 249 eligible cases have no file at all.
  They are spread across seasons (23 to 40 per season) and storms (at most five per storm), with no single gap dominating.
* 103 eligible cases have a file whose probability is a sentinel.
* 6 eligible cases have a zero-byte file.

### Files Without An Eligible Case

| Reason | Files |
| --- | --- |
| Numbered storm, no eligible case at this time | 2,071 |
| Central Pacific basin | 105 |
| Training identifier 80-89 | 37 |
| Other non-storm identifier above 30 | 24 |
| Invest identifier 90-99 | 6 |

Of the 2,071 numbered-storm files, 1,125 correspond to a case in the developmental record removed by the eligibility rules (for example, subtropical or over land at initialization, or a missing outcome wind) or by physical-time deduplication, and 946 fall at times the developmental record does not carry, such as pre-genesis or post-tropical runs.

## Population Mismatch

The matched subset is a homogeneous comparison over identical forecast cycles, the NHC verification convention ([`methods-basis.md`](methods-basis.md), change 8).
It is not like for like in two respects, both fixed in the protocol:

* The operational RII averages shear, humidity, divergence, and ocean heat content over t=0 to t+24 h from forecast fields (Kaplan et al. 2010), information the candidate allowlist forbids.
* The RII development sample includes subtropical cases, which the primary population excludes at initialization.
  The matched subset inherits the primary population, so subtropical RII cases never enter it, but the RII coefficients were fitted with them.

Later analysis reports the matched subset's event rate beside the full population's; that comparison is not made here.

## Use In Final Scoring

`tcri score-final` on `validation` or `locked_test` with real labels reads this match table through `shipsrii.aligned` and reports, at 30 kt only:

* each candidate's and the baseline's paired Brier difference against SHIPS-RII on the cases with status `ok`, pooled and by case basin, with cyclone-cluster intervals (`vs_shipsrii`);
* the matched subset's case, cyclone, and event counts and event rate beside the full partition's, coverage overall and by basin and season, and the reference's own Brier score on the subset (`shipsrii_reference`).

Event rates come from the labels the evaluator releases, so the locked-test rates exist only in an unlocked session's output.
A match table that does not hold exactly the scored partition's cases is refused before any candidate is scored.
The Bonnie 2022 and Otto 2016 cases matched to eastern-Pacific files are listed in `shipsrii_reference.cross_basin_cases` and flagged case by case in the `.npz`; until their stratum is decided they count under the case basin (`AL`) and in the pooled result.
Otto's two validation cases have sentinel probabilities, so they are listed but are not in the matched subset.
This path is tested on synthetic data, and its alignment with the real validation cases (3,216 usable of 3,491) was checked without reading any label.

## 2026 Capture

The same parser reads all 1,133 files of the 2026 real-time capture: 1,124 with a probability, 9 sentinel, 0 failed.
No 2026 case table exists yet, so no 2026 matching is attempted.

## Limits

* The annual archive is assembled after the season and can differ from what was available in real time; it establishes historical guidance, not issuance-time availability.
* Matching is exact on cycle time.
  A file issued for an off-synoptic time (one in the archive) can never match.
* The parser recognizes only the two layouts observed in 2016-2023 and 2026; any other layout fails loudly rather than being read.
