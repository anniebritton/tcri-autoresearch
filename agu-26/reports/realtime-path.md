# The 2026 Real-Time Data Path

Built 2026-10-15 to close two protocol-freeze gates: the versioned capture of all four NHC real-time sources, and a 2026 case table built through the same rules as the historical record.
No 2026 label, event count, event rate, or score was computed, printed, or written outside the locked label table.
Every count below is of files, records, cases, or cyclones.

## Capture

`tcri capture` (`src/tcri/capture.py`) fetches the live NHC index for `lsdiag/`, `stext/`, `aid_public/`, and `btk/`, keeps 2026 `AL`, `EP`, and `CP` files, and re-fetches every listed file on every run.
Each distinct version is stored under its sha256, so a file corrected in place upstream is kept beside its earlier bytes and nothing is overwritten.
An append-only JSONL manifest records URL, UTC retrieval time, HTTP status, `Last-Modified`, `ETag`, `Content-Length`, bytes, sha256, and whether each file was new, changed, unchanged, failed, or no longer listed.
Any failed fetch makes the command exit non-zero.
`tcri capture --verify` re-hashes every retained version against the manifest and is the restoration check.
Details, the restoration procedure, and the launchd template are in [`../data/capture2026/README.md`](../data/capture2026/README.md).

### First Run, 2026-10-15 02:31 UTC

| Source | Files listed and retained | Index bytes |
|---|---|---|
| `lsdiag` | 1,146 | 105,814 |
| `stext` | 1,135 | 103,665 |
| `aid_public` | 56 | 4,870 |
| `btk` | 33 | 2,986 |

All 2,370 fetches succeeded in 104 s with four concurrent requests.
The retained payload is 63 MB.
`--verify` re-hashed all 2,374 versions (the files plus four index pages) with no mismatch.
Every one of the 2,277 files in the earlier manual `rt2026` capture was still listed upstream and byte-identical.

Upstream `btk/` holds one invest b-deck (`bep932026.dat`); NHC has already removed the others.
Invest b-decks before today are therefore not recoverable, which does not affect the primary population, since invest identifiers are excluded.

The schedule is written but not installed, and a second storage location is not set up.
The freeze gate asks for several successful runs and one restoration test from a second location; one run and one same-location verification exist.

## Case Construction

`tcri build-realtime` (`src/tcri/realtime.py`) reads the newest captured version of each file, or the capture as it stood at `--as-of`.

* **Predictors.** Each `lsdiag` file is cut by `tcri.parse.dev_ships`, the parser used for the developmental files, so blank leading slots stay blank and `9999` becomes missing.
  Only allowlisted rows at t=0 and the allowed lags survive; positive leads, which in real time describe the operational forecast track, are never stored.
* **Join.** A file's identifier and time come from its stem (`26091400EP1526` gives `EP152026` at 2026-09-14 00 UTC) and must agree with its `HEAD` line, or the file is rejected.
  Cases join to the b-deck on identifier and time, never on storm number.
  The stem is 14 characters, not the 16 stated in `CLAUDE.md`.
* **Working best track.** B-decks follow the ATCF a/b-deck record documented by NRL (<https://science.nrlmry.navy.mil/atcf/docs/database/new/abrdeck.html>, linked from the NHC ATCF README).
  Only `BEST` lines are read; the repeated lines for 34, 50, and 64 kt radii collapse to one point per time.
  Non-positive wind or pressure is missing, as for HURDAT2.
  `TD`, `TS`, and `HU` are tropical, the same set as `config.TROPICAL_STATUS`; `DB`, `LO`, `EX`, and subtropical codes are not.
* **Labels.** `dataset.attach_labels` with the working b-deck in place of HURDAT2: the change in maximum wind from initialization to exactly 24 h later on the same identifier.
* **Identity.** `identity.resolve` over numbered b-decks (storm numbers below 80), then `identity.deduplicate_physical_time`.
* **Eligibility.** `landmask.land_flags` on b-deck positions, followed by physical cyclone, and `cases.apply_eligibility`, unchanged.
* **Flags.** `full_season_2026` marks every eligible 2026 case.
  `prospective` marks cases initialized after `config.PROSPECTIVE_FREEZE_UTC`, which is `None` until the freeze, so no case is prospective now.

### Counts, 2026-10-15 Build

| Step | Count |
|---|---|
| `lsdiag` files parsed | 1,146 of 1,146 |
| Files rejected for a `HEAD`/filename mismatch | 0 |
| B-deck files, working best-track points | 33, 1,151 |
| Excluded: central-Pacific identifier | 139 |
| Excluded: `80`-`89` identifier | 11 |
| Excluded: `90`-`99` identifier | 279 |
| Excluded: not tropical at initialization | 60 |
| Excluded: no b-deck wind at t+24 h | 86 |
| Excluded: center over land at t=0 | 2 |
| Excluded: over land more than one hour in the window | 17 |
| **Eligible cases** | **552** (`AL` 69, `EP` 483) |
| **Eligible physical cyclones** | **29** (`AL` 8, `EP` 21) |
| Prospective cases | 0; freeze not set |

The 86 cases without a t+24 h wind include the end of each track and storms still active at the capture.
The build must be rerun after the last eligible outcome; the case count will grow.

Identity found 32 numbered identifiers and 32 physical cyclones, with no basin crossing.
One same-basin pair, `EP092026` and `EP102026`, came within 313 km on 2026-08-25 18 UTC; by the standing rule it is not merged and joins the domain-review list.

### Storage And The Lock

The build writes three files under `agu-26/data/derived/`: `rt2026_cases.parquet` (identity, initialization fields, predictors, eligibility flags), `rt2026_labels.parquet` (the outcome fields only), and `rt2026_identity.parquet`.
Keeping outcomes in their own file lets the case table be inspected without touching a label.

`full_season_2026` and `prospective` are in `config.LOCKED_PARTITIONS`.
`Evaluator.matrices` and `Evaluator.labels_at` refuse both without the recorded unlock, and `realtime.read_locked`, the only reader of the label table, refuses any evaluator not built through that unlock.
The evaluator returns 2026 features in the fitted feature order, with any developmental column absent in real time as missing.
The lock is a code path, not a permission: the parquet files are as readable on disk as the historical case table, and the same rule applies to both, that `derived/` is never on a filesystem an agent can reach.

## Field Provenance

The evaluator's feature list has 123 SHIPS columns and six derived fields.
Every SHIPS column below shares its descriptor, units, and scale with the developmental record per CIRA's predictor document; the difference that applies to all of them is centering.
Developmental t=0 values are analyses at the final best-track position; real-time t=0 values are the operational GFS analysis at the operational initial position.

| Field or group | Developmental | Real-time 2026 | Consequence |
|---|---|---|---|
| The 102 t=0 rows present in both sources | Analysis at final best-track position | Operational analysis at operational position | Same definition and time index; centering and analysis system differ |
| `CD20`, `CD26`, `COHC`, `CSST`, `DSST`, `DSTA`, `RSST` at -6 and -12 h (14 columns) | Populated | Blank in every 2026 file; rows begin at hour 0 | Missing for every 2026 case |
| `NAGE`, `OAGE` at 0, -6, -12 h (6 columns) | Present | Row absent from the 2026 schema; ages appear only as trailing text on `RSST` and the ocean rows, which is not a value | Missing for every 2026 case |
| `XO20_h+000` | Present | Row absent from the 2026 schema | Missing for every 2026 case |
| `RSST_h+000` | Populated in most years | `9999` in all 1,144 files checked | Missing for every 2026 case |
| `ND30`, `ND28`, `ND26` at t=0 | Populated where the isotherm exists | Present in 139, 586, and 989 of 1,144 files | Isotherm absent in cooler water; the developmental missingness pattern has not been compared |
| `YDST`, `YNST`, `YOHC`, the `S*` ocean family | Not present | Present, undocumented | Excluded by the allowlist (`UNDOCUMENTED_REALTIME_ROWS`) |
| `init_intensity_kt` | HURDAT2 final best track at t=0 | Working b-deck at t=0, as captured | Revisable until the final HURDAT2 release; the operational `HEAD` intensity is kept evaluator-side as `head_vmax_kt` for comparison and is not exposed |
| `init_lat`, `init_lon` | HURDAT2 position | Working b-deck position | Revisable as above |
| `day_of_year`, `basin_is_al` | From the initialization time and identifier | Same | None |
| `distance_to_land_km` | `DTL_h+000`, at best-track position | `DTL_h+000`, at operational position | Centering only |

As a scale check, medians of every shared t=0 row were compared between developmental 2016-2020 cases and real-time 2026 cases, predictors only.
All agree within a factor of two except rows whose median is near zero (`G150`, `G200`, `U200`, `U20C`, `V300`, `Z000`, `EPSS`, `PW19`), where a ratio is not informative.
No factor-of-ten scale mismatch appears.
This rules out a gross scaling error only; the field-level comparison the protocol requires waits for a 2026 developmental release.

## Known Limits

* Labels are working best track and will be revised; the prospective test is scored first against the frozen capture (`--as-of`) and later against final HURDAT2, as the protocol states.
* Twenty-two developmental feature columns are missing for every 2026 case: 21 absent or blank, and `RSST_h+000` always `9999`.
  Candidates already meet era-dependent missingness, but a candidate that leans on the ocean lags meets a population it never saw with them missing everywhere.
  This is a provenance difference the prospective result cannot separate from overfitting.
* Invest-stage files of systems later numbered are excluded, as they are historically, because invest identifiers are excluded.
* A-decks are retained but not parsed; no 2026 analysis reads them.
  The SHIPS-RII comparison for 2026 needs an `stext` parser for the matched subset, which is not built.
* `config.PARTITIONS` still maps season 2026 to `prospective` for the developmental table, which has no 2026 rows; the 2026 partitions come only from this path.
* The capture is a local launchd job, not a workflow on the default branch with a monitored alert; installing it, and choosing the second storage location, is the study lead's decision.
