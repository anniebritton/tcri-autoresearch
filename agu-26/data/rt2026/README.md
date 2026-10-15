# 2026 real-time SHIPS capture

In-season snapshot of NOAA/NHC Statistical Hurricane Intensity Prediction Scheme (SHIPS) inputs and diagnostic
output. Use the [`lsdiag` data dictionary](lsdiag-data-dictionary.md) for model-input fields and the
[`stext` data dictionary](stext-data-dictionary.md) for the human-readable guidance.

## Snapshot manifest

| Item | Value |
|---|---|
| Sources | [NHC `lsdiag`](https://ftp.nhc.noaa.gov/atcf/lsdiag/) and [NHC `stext`](https://ftp.nhc.noaa.gov/atcf/stext/) |
| Initial fetch | 2026-08-03 UTC |
| Most recent fetch | 2026-10-14 22:55 UTC |
| Data coverage | 2026-03-06 through 2026-10-14 |
| Basins | North Atlantic (`AL`), eastern North Pacific (`EP`), central North Pacific (`CP`) |
| `lsdiag` files | 1,144 |
| `stext` files | 1,133 |
| Matched initialization stems | 1,128 |
| Total bytes | 30,408,834 |
| Integrity manifest | [`files.sha256`](files.sha256) |

The raw payload under `lsdiag/` and `stext/` is gitignored. The two local `.filelist` retrieval aids are not data
files and are excluded from the counts and checksums.

## Refresh history

| Audit date | Result |
|---|---|
| 2026-08-05 | Compared both live NHC indexes and all 622 live files with the retained snapshot. No new filenames or byte changes; coverage therefore remains through 2026-08-02. |
| 2026-08-19 | Re-fetched both live indexes and retrieved 89 new `lsdiag` and 85 new `stext` files, extending coverage to the 2026-08-18 18 UTC cycle. Re-downloaded all 622 previously retained files and confirmed they are byte-identical upstream; no retained filename disappeared. |
| 2026-09-09 | Re-fetched both live indexes and retrieved 307 new `lsdiag` and 305 new `stext` files, extending coverage to the 2026-09-09 18 UTC cycle. Re-downloaded all 796 previously retained files and confirmed they are byte-identical upstream; no retained filename disappeared. |
| 2026-10-14 | Re-fetched both live indexes and retrieved 434 new `lsdiag` and 435 new `stext` files, extending coverage to the 2026-10-14 18 UTC cycle. Re-downloaded all 1,408 previously retained files and confirmed they are byte-identical upstream; no retained filename disappeared. |

An audit date is not a data date. If NHC posts no later file, do not extend the coverage endpoint merely because
the live directories were checked later.

## File layout and identity

NOAA specifies both filename templates as
`YYMMDDCC<basin><storm-number><season-year>_<type>`, where `CC` is the 00, 06, 12, or 18 UTC cycle. Numbered
storms use `01`-`30`; invests use reusable `90`-`99`; `80`-`89` are internal training systems and NOAA says to
ignore them. See the [NHC ATCF README](https://ftp.nhc.noaa.gov/atcf/README) for the authoritative convention.

Example: `26071912AL0226_lsdiag.dat` and `26071912AL0226_ships.txt` refer to the 2026-07-19 12 UTC cycle for
North Atlantic system 02 in the 2026 season.

Join the two directories on the 14-character stem before `_lsdiag.dat` or `_ships.txt`. Do not join on storm
number alone: invest identifiers are reused, and a file can exist in one directory without a mate in the other.
This capture has sixteen `lsdiag`-only stems and five `stext`-only stems.

* `lsdiag`-only: `26062306EP9426`, `26071700EP0526`, `26072100AL0226`, `26072300AL0226`, `26072306EP9826`,
  `26072318EP0626`, `26072400AL0226`, `26081212AL0326`, `26081312AL9426`, `26081312EP0826`, `26081400AL9226`,
  `26082206EP9126`, `26082418EP1026`, `26082506EP1026`, `26091306EP1426`, `26101012EP1826`
* `stext`-only: `26071100CP9026`, `26082006EP9026`, `26091806EP9826`, `26091918EP9926`, `26100100EP1526`

## Interpretation cautions

* These are forecast/model-guidance artifacts, not final best-track observations. Positive-lead `lsdiag` columns
  are values along the forecast track available to that real-time run, and must not be silently treated as
  post-storm truth.
* `lsdiag` is fixed-width. Preserve blank leading columns when parsing; whitespace tokenization shifts fields that
  begin at forecast hour 0 onto the wrong `TIME` values.
* `9999` is the documented `lsdiag` missing-value sentinel. `stext` also uses display tokens such as `LOST`,
  `DIS`, `xx.x`, `xxx.x`, `N/A`, and occasionally numeric sentinels. Parse them as missing/status values, not as
  measurements.
* The current 2026 real-time schema is not identical to CIRA's public 2022 retrospective predictor schema. The
  dictionaries mark capture-observed or structurally inferred fields explicitly.
* NOAA warns that ATCF real-time data are automated, require user quality control, are subject to revision, and
  may differ from official NHC products. See the [ATCF notice](https://ftp.nhc.noaa.gov/atcf/README).

## Integrity and preservation

From this directory, verify retained bytes with:

```sh
shasum -a 256 -c files.sha256
```

NHC later retains these products in its annual
[`archive/MESSAGES/`](https://ftp.nhc.noaa.gov/atcf/archive/MESSAGES/) tree, but live files can be corrected or
replaced before that archive is assembled. This capture preserves the version retrieved on the initial-fetch
date. The checksum manifest verifies retained bytes; by itself it neither proves their source nor makes absent
bytes recoverable.

Future captures should also retain versioned public a-decks and working b-decks, source URLs, UTC retrieval
times, byte counts, and checksums. If an upstream filename changes in place, preserve the old bytes under a
versioned name and append a manifest entry; do not erase the earlier version.
