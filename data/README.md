# Data

Every data collection the study reads, its provenance, and what to know before parsing it.
Field-level meanings are in the two data dictionaries, [`lsdiag`](dictionaries/lsdiag.md) and
[`stext`](dictionaries/stext.md), not in analysis code or filenames.

Every raw payload is gitignored.
Each collection keeps `files.sha256` tracked, and every one except `rt2026/` also keeps `provenance.json`, so a
fresh clone carries the pinned URLs, retrieval times, sizes, and checksums but not the bytes; a successful clone is
not a complete data delivery.
`derived/` is rebuilt rather than tracked.
Refetch from the pinned URLs, then verify from inside the collection directory:

```sh
shasum -a 256 -c files.sha256
```

The derived case table and the 2026 capture hold outcome labels for every partition, including the locked ones.
Neither may be on a filesystem an agent can reach.

## Collections

| Collection | Role |
| --- | --- |
| [`dev-ships/`](dev-ships/) | CIRA SHIPS developmental predictors, 1982-2023; every candidate-visible feature |
| [`hurdat2/`](hurdat2/) | NHC HURDAT2 final best track; the single source of historical labels |
| [`format-docs/`](format-docs/) | CIRA predictor document and HURDAT2 format document |
| [`landmask/`](landmask/) | Natural Earth 1:10m land, v5.1.1; the land rule's mask |
| [`ibtracs/`](ibtracs/) | IBTrACS v04r01 identifiers; a cross-check on cyclone identity only |
| [`nhc-archive-stext/`](nhc-archive-stext/) | Archived operational SHIPS `stext`, 2016-2023; the SHIPS-RII reference only |
| [`capture2026/`](capture2026/) | Versioned NHC real-time `lsdiag`, `stext`, a-decks, and b-decks; the 2026 path |
| [`rt2026/`](rt2026/) | Earlier manual `lsdiag` and `stext` snapshot, superseded by the capture |
| [`dictionaries/`](dictionaries/) | Field-level data dictionaries for `lsdiag` and `stext`, and the per-field table of every candidate-visible predictor (`predictor-table.csv`) |
| `derived/` | Rebuildable tables and the physical-cyclone mapping |

Rebuild `derived/` with `tcri build-dataset`, `tcri resolve-identity`, `tcri rii-coverage`, and
`tcri build-realtime`; the manifests, not the derived tables, are the integrity record.

## Historical Versus Real-Time Predictors

`dev-ships` and the real-time `lsdiag` files both hold SHIPS predictor records, and they are not interchangeable.
SHIPS uses a perfect-prog approach: predictors are computed from analyses along the best track in the
developmental sample and from the global model along a forecast track in real time (DeMaria et al. 2005).
Positive-lead developmental columns are therefore future information, and positive-lead real-time columns are a
different quantity.
Both are excluded from every candidate-visible feature.

## SHIPS Developmental Predictors

`lsdiaga_1982_2023_sat_ts_7day.txt` (Atlantic) and `lsdiage_1982_2023_sat_ts_7day.txt` (eastern Pacific), from the
[CIRA SHIPS development data page](https://rammb2.cira.colostate.edu/research/tropical-cyclones/ships/development_data/).
The record ends in 2023.

* **Layout.**
  ASCII fixed-width, one case per `HEAD`...`LAST` block, 31 five-character value slots per row covering leads -12
  through +168 h, with the row descriptor at column 156.
  `9999` marks unavailable values, and blank leading slots mean the row does not cover those leads.
* **Never tokenize on whitespace.**
  Rows that begin at hour 0 leave the -12 and -6 slots blank, so splitting on spaces shifts values onto the wrong
  lead; `tcri.parse.dev_ships` cuts slots by character offset.
* **Lags barely exist.**
  Only the track and ocean-analysis rows carry any -6 or -12 h value (`LAT`, `LON`, `DTL`, `VMAX`, `MSLP`, `DELV`, `INCV`, `TYPE`, `CSST`, `CD20`, `CD26`, `COHC`, `DSST`, `DSTA`,
  `RSST`, `NAGE`, `OAGE`).
  Every atmospheric predictor exists at initialization only.
  The 2026 real-time files leave the -6 and -12 h slots of these rows blank or missing, so no lagged value is exposed
  to candidate models (`docs/decision-log.md`, 2026-10-27).
  Packed rows hold positions, not lead times, in their slots.
* **Stored scale.**
  Many values are the physical value times a stated power of ten, and the pipeline does not rescale:
  `SHRD_h+000 = 379` is 37.9 kt and `CSST = 288` is 28.8 °C.
* **Changing record.**
  Predictor definitions and upstream analyses change through the record, notably the switch from CFSR to
  operational GFS analyses in 2001, so missingness is time-dependent; `NOHC`, for instance, is absent before NCODA
  analyses begin partway through the record.
* **Eastern-Pacific 2023 vintage.**
  That block was built from a preliminary best track, so some of its cases differ from the retrieved HURDAT2
  revision in intensity or position; no other basin-season differs.
* **No invests.**
  The developmental files contain no `90`-`99` invests and no `80`-`89` training systems; that problem is
  real-time only.

## HURDAT2 Final Best Track

`hurdat2-1851-2025-02272026.txt` (Atlantic) and `hurdat2-nepac-1949-2025-02272026.txt` (eastern and central
Pacific), from the [NHC HURDAT2 directory](https://www.nhc.noaa.gov/data/hurdat/).

* The outcome is the change in maximum wind from initialization to exactly 24 h later on the same ATCF identifier.
* `TD`, `TS`, and `HU` are tropical; `SD`, `SS`, `EX`, `LO`, `DB`, and `WV` are not.
* `-999` is the documented missing value, but `-99` also occurs, so any non-positive wind or pressure is missing.
* `tcri.parse.hurdat2` checks each header's row count against the rows read, so a truncated file fails loudly.
* The filename embeds a revision date and the content hash is pinned, so a later revision can be compared rather
  than silently substituted.
* Comparing the developmental record with this revision finds disagreement only in the eastern-Pacific 2023 block
  above.

## Land Mask

Natural Earth 1:10m physical land, v5.1.1, public domain, from
[Natural Earth](https://www.naturalearthdata.com/downloads/10m-physical-vectors/); unzip `ne_10m_land.zip` in place to
restore the shapefile.
Positions between best-track fixes are interpolated linearly every 10 minutes using every HURDAT2 fix, including
non-synoptic landfall entries.
The mask includes small islands: at about 18 km/h, a straight pass over a 25 km island such as Barbados takes about
100 minutes and excludes the case.

## IBTrACS

The North Atlantic and eastern Pacific CSV files of
[IBTrACS v04r01](https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/),
read only by `tcri check-identity` (Knapp et al. 2010; Gahtan et al. 2024).
The version name is fixed while the content is updated in place, so the content hash pins the bytes.

* Use only rows whose `USA_AGENCY` begins `hurdat`; JTWC-sourced rows reuse NHC numbers for unrelated tracks.
* `USA_ATCF_ID` can hold several identifiers joined by a colon.
* Since 2016 NHC keeps a storm's Atlantic number through a crossing, so IBTrACS never carries the eastern-Pacific
  number the operational SHIPS files give that leg.
* The second CSV row holds units, not data.

## Archived SHIPS `stext`, 2016-2023

The `*_ships.txt` files, some of them empty on the server, from
`https://ftp.nhc.noaa.gov/atcf/archive/MESSAGES/<YEAR>/stext/`; 2020 sits one level deeper, at
`2020/stext/2020/`.
`index/<YEAR>-files.txt` pins which files each directory listed.
The archived `lsdiag` files for the same years were verified remotely but not retrieved, because the developmental
files are the historical predictor source.

* A year directory is not a season: take the season from the 14-character stem.
* Most files carry the `Matrix of RI probabilities`; some off-season January 2016 files carry only the legacy
  whole-percent `Prob of RI for 30 kt RI threshold=` line.
* `999.0%` and `999%` are sentinels, not probabilities.
* Some 2023 files print a `DTOPS` row wider than the header, so matrix rows are read by column position.
* The ATCF `RI30` aid does not expose the probability needed for a Brier score, so the probability is taken from
  `stext`.
* The archive is assembled after the season, so it records historical guidance, not issuance-time availability.

## Real-Time Files And Their Identity

NHC names real-time files `YYMMDDCC<basin><storm-number><season-year>_<type>`, where `CC` is the 00, 06, 12, or 18
UTC cycle (see the [NHC ATCF README](https://ftp.nhc.noaa.gov/atcf/README)).
For example, `26071912AL0226_lsdiag.dat` and `26071912AL0226_ships.txt` are the 2026-07-19 12 UTC cycle of Atlantic
system 02.

* Numbered storms use `01`-`30`, invests reuse `90`-`99`, and `80`-`89` are training systems NOAA says to ignore.
* Join `lsdiag` and `stext` on the 14-character stem, never on storm number alone, because invest numbers are
  reused and a file can exist in one directory without its mate.
* `lsdiag` follows the same fixed-width contract as the developmental files; preserve blank leading columns.
* `stext` also uses `LOST`, `DIS`, `xx.x`, `xxx.x`, and `N/A`; parse them as missing or status values.
* The 2026 real-time schema differs from CIRA's public predictor schema; the dictionaries mark capture-observed and
  inferred fields.
* NOAA warns that these are automated real-time products that may contain errors, may be revised, and may differ
  from official NHC products.

## 2026 Versioned Capture

`tcri capture` (`src/tcri/capture.py`) fetches the live NHC index for `lsdiag/`, `stext/`, `aid_public/`, and
`btk/`, keeps 2026 `AL`, `EP`, and `CP` files, and re-fetches every listed file on every run.

* `versions/<source>/<filename>/<sha256>` holds each distinct version, mode `0400`, written through a hard link that
  fails if the target exists, so retained bytes are never overwritten and a corrected file sits beside the earlier
  one.
  Each source's index page is kept the same way under `_index.html`.
* `manifest.jsonl` is append-only, one record per index and per file, flushed as each file is retained: URL, final
  URL, UTC retrieval time, HTTP status, `Last-Modified`, `ETag`, `Content-Length`, bytes, SHA-256, version path, and
  one of `new`, `changed`, `unchanged`, `failed`, or `absent_upstream`.
* `latest.json` points each file at its newest version; `verifications.jsonl` receives every `--verify` result.
* A failed or truncated fetch, a damaged earlier copy, or a listing that is empty or under half the files already
  retained for that source is recorded as a failure, and the command exits non-zero.
* NHC removes invest b-decks after an invest is renumbered or dropped; the capture records `absent_upstream` and
  keeps every earlier version.
* B-decks are working best track, not final HURDAT2; they are revised during and after the season and hold the
  2026 outcome labels.
* Gzip a-decks are stored as served and never decompressed in place.
* The manifest is append-only by convention: `--verify` catches damaged, missing, and unrecorded versions, but a
  coordinated edit of bytes and manifest is caught only by the committed `files.sha256` history.
* `--verify` never writes into the root it checks, so a read-only backup can be verified.

An audit date is not a data date: a run that finds nothing new does not extend coverage.

```sh
uv run tcri capture                    # fetch, retain new and changed versions, append the manifest
uv run tcri capture --verify           # re-hash every retained version; list unrecorded files
uv run tcri capture --verify --root D  # verify another copy, which may be read-only
```

### Restoration Test

The protocol requires two storage locations and a recorded restoration check after each dated archive; only one
location exists today.

1. Copy the collection to the second location, for example
   `rsync -a data/capture2026/ /Volumes/<backup>/capture2026/`.
2. Run `uv run tcri capture --verify --root /Volumes/<backup>/capture2026`.
3. Confirm `"ok": true` and that `versions_checked` equals the primary's latest count; the record lands in the
   primary's `verifications.jsonl`.

### Scheduling

[`scripts/com.quantumrise.tcri-capture.plist.template`](../scripts/com.quantumrise.tcri-capture.plist.template)
runs [`scripts/run-capture.sh`](../scripts/run-capture.sh) every Monday at 12:00 local time and on 1 December.
The script runs the capture and then `--verify`, appends both to `~/Library/Logs/tcri-capture/capture.log` with a
`FAILED` line on any non-zero exit, and exits with that status.
That log is the alert, so someone has to read it after each scheduled run.
The job is not installed; to install it from the main checkout on the default branch:

```sh
mkdir -p ~/Library/Logs/tcri-capture
sed -e "s|__REPO__|$PWD|g" -e "s|__HOME__|$HOME|g" scripts/com.quantumrise.tcri-capture.plist.template \
  > ~/Library/LaunchAgents/com.quantumrise.tcri-capture.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.quantumrise.tcri-capture.plist
launchctl kickstart gui/$(id -u)/com.quantumrise.tcri-capture   # one immediate run to confirm
```

launchd runs a missed job when the machine wakes but not while it is off, and a job that never starts writes
nothing, so check that the log gains an entry each week.
The December entry recurs yearly; unload the job after the season with
`launchctl bootout gui/$(id -u)/com.quantumrise.tcri-capture`.

## Manual 2026 Snapshot

`rt2026/` holds the `lsdiag` and `stext` files fetched by hand from
[NHC `lsdiag`](https://ftp.nhc.noaa.gov/atcf/lsdiag/) and [NHC `stext`](https://ftp.nhc.noaa.gov/atcf/stext/) between
2026-08-03 and 2026-10-14, before the versioned capture existed.
Each refresh diffed the live indexes, fetched only new stems, and re-downloaded every retained file to confirm it
was byte-identical upstream, and the first versioned capture found every file still listed and unchanged.
No scored path reads this snapshot; it is the baseline the capture was checked against.
Its `files.sha256` lists every file and excludes the two `.filelist` retrieval aids; it has no `provenance.json`.
Some stems have only an `lsdiag` file or only an `stext` file, which a join on the stem reports.
