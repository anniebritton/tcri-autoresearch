# The 2026 Real-Time Data Path

Built 2026-10-15 to close two protocol-freeze gates: the versioned capture of all four NHC real-time sources, and a 2026 case table built through the same rules as the historical record.
No 2026 label, event count, event rate, or score was computed or printed, and no intensity or outcome value was written outside the locked table.
Every count below is of files, records, cases, or cyclones.

## Capture

`tcri capture` (`src/tcri/capture.py`) fetches the live NHC index for `lsdiag/`, `stext/`, `aid_public/`, and `btk/`, keeps 2026 `AL`, `EP`, and `CP` files, and re-fetches every listed file on every run.
Each distinct version is stored read-only under its sha256, so a file corrected in place upstream is kept beside its earlier bytes and nothing is overwritten.
An append-only JSONL manifest records URL, final URL, UTC retrieval time, HTTP status, `Last-Modified`, `ETag`, `Content-Length`, bytes, sha256, and whether each file was new, changed, unchanged, failed, or no longer listed.
Each record is flushed as its file is retained, so an interrupted run leaves no unrecorded bytes.
A failed or truncated fetch (body shorter than `Content-Length`), a damaged earlier copy, and a listing that is empty or under half the files already retained for that source are each recorded as failures and make the command exit non-zero.
`tcri capture --verify` re-hashes every retained version against the manifest, reports files under `versions/` that no record names, and writes its result to the primary collection's `verifications.jsonl` rather than to the copy it checks, so a read-only backup can be verified.
It is the restoration check.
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
* **Last initialization.** Cases initialized after `config.LAST_ELIGIBLE_INIT_UTC`, 2026-11-29 18 UTC, are excluded and counted, so every outcome falls by 30 November 18 UTC.
* **Flags.** `full_season_2026` marks every eligible 2026 case.
  `prospective` is decided per physical cyclone, not per case: a cyclone is prospective only if its genesis, the first working-best-track fix of any of its identifiers (disturbance stage included) or of an invest b-deck sharing its basin and NHC genesis number, is after `config.PROSPECTIVE_FREEZE_UTC`.
  All eligible cases of such a cyclone are prospective; a cyclone that formed before the freeze stays in `full_season_2026` only, even for its post-freeze cases.
  This follows the plan's rule against using storms that occurred before the protocol was complete and its rule that one cyclone belongs to one partition; the build asserts that no cyclone is split.
  The freeze is `None` until the protocol is frozen, so no case is prospective now, and reading the prospective partition is refused until it is set.
  A case whose cyclone has no visible b-deck genesis is not prospective.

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
| Excluded: after the last eligible initialization | 0 |
| **Eligible cases** | **552** (`AL` 69, `EP` 483) |
| **Eligible physical cyclones** | **29** (`AL` 8, `EP` 21) |
| Prospective cases | 0; freeze not set |

The 86 cases without a t+24 h wind include the end of each track and storms still active at the capture.
The build must be rerun after the last eligible outcome; the case count will grow.

Identity found 32 numbered identifiers and 32 physical cyclones, with no basin crossing.
One same-basin pair, `EP092026` and `EP102026`, came within 313 km on 2026-08-25 18 UTC; by the standing rule it is not merged and joins the domain-review list.

### Storage And The Lock

Any table that holds the t=0 wind of consecutive cases holds the labels: the t+24 h wind of one case is the t=0 wind of the case 24 h later.
A review of the first build, counting identifiers and times only, found 434 of the 552 cases with that later case present, so a table of intensities and predictors is as label-bearing as the outcome columns themselves.
Each build therefore writes a new directory, `agu-26/data/derived/rt2026/<build UTC>/`, holding:

* `index.parquet`: identifiers, times, basin, storm number, genesis time, and the two partition flags, with no intensity, position, predictor, or outcome column;
* `locked.parquet`: every other column, predictors and intensities included, read only through the lock;
* `identity.parquet`: the 2026 physical-cyclone mapping;
* `build.json`: build time, `as_of`, the freeze and last-initialization values, counts, and the sha256 of every input `lsdiag` and b-deck version.

A build directory is never overwritten.
`full_season_2026` and `prospective` are in `config.LOCKED_PARTITIONS`.
`Evaluator.matrices` and `Evaluator.labels_at` refuse both without the unlock, and `realtime.read_locked`, the only reader of `locked.parquet`, refuses an evaluator whose `allow_locked` flag is unset and a build whose recorded freeze differs from the current configuration.
The check is a flag that the evaluator sets only through the recorded unlock, but any code can set the attribute.
The evaluator returns 2026 features in the fitted feature order, with any developmental column absent in real time as missing.
The protection is keeping `derived/` and the captured b-decks off any filesystem an agent can reach, the same rule as for the historical case table.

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
| `RSST_h+000` | Populated in most years | `9999` in all 1,146 files | Missing for every 2026 case |
| `ND30`, `ND28`, `ND26` at t=0 | Populated where the isotherm exists | Present in 139, 586, and 989 of the 1,144 files in the `rt2026` baseline | Isotherm absent in cooler water; the developmental missingness pattern has not been compared |
| `YDST`, `YNST`, `YOHC`, the `S*` ocean family | Not present | Present, undocumented | Excluded by the allowlist (`UNDOCUMENTED_REALTIME_ROWS`) |
| `init_intensity_kt` | HURDAT2 final best track at t=0 | Working b-deck at t=0, as captured | Revisable until the final HURDAT2 release; the operational `HEAD` intensity is kept evaluator-side as `head_vmax_kt` for comparison and is not exposed |
| `init_lat`, `init_lon` | HURDAT2 position | Working b-deck position | Revisable as above |
| `day_of_year`, `basin_is_al` | From the initialization time and identifier | Same | None |
| `distance_to_land_km` | `DTL_h+000`, at best-track position | `DTL_h+000`, at operational position | Centering only |

As a scale check, medians of every shared t=0 row were compared between developmental 2016-2020 cases and the 2026 `lsdiag` files, parsed directly; no intensity or outcome was read.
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
  The `stext` parser exists (`src/tcri/parse/stext.py`, used for 2016-2023); the 2026 matched SHIPS-RII comparison that would apply it to the capture is not built.
* The 2026 partitions come only from this path; `config.PARTITIONS` holds the three developmental season ranges and no 2026 entry.
* The seeded-defect checks that read no outcome (wind units, outcome interval timing, and position alignment) run at build time.
  Real-time files carry no header position or `LAT`/`LON` rows, so alignment compares `TLAT`/`TLON` at hour 0 with the working best track at a 0.5 degree tolerance, against the 0.1 degree developmental tolerance: operational initial positions differ from the later working best track by a median of 0.3 degrees in the capture as of 2026-10-15.
  Label provenance and label identity read outcomes, so they run on every locked read, against the build's `track.parquet`.
  Builds made before 2026-10-15 lack that table and are refused by `score-final` until rebuilt.
* The capture is a local launchd job, not a workflow on the default branch; its alert is a non-zero exit and a durable log line, which someone has to watch, and a run that never starts leaves no trace.
  Installing it, and choosing the second storage location, is the study lead's decision.
* The manifest is append-only by convention; `verify` catches damaged, missing, and unrecorded versions, but a coordinated edit of bytes and manifest is caught only by the committed `files.sha256` history.
* The per-cyclone `prospective` rule is the implementation's reading of the plan's two sentences on the prospective boundary and should be confirmed in the plan when the freeze is recorded.
* `Evaluator.reference_score` does not route through the 2026 tables or the lock; that is being fixed separately.
