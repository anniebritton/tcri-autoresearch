# CIRA SHIPS developmental predictors

Fixed-width SHIPS developmental predictor files for the Atlantic and eastern North Pacific, 1982-2023.
These supply every candidate-visible predictor for the fitting, validation, and locked-test partitions.

## Snapshot Manifest

| Item | Value |
|---|---|
| Source index | [SHIPS development data](https://rammb2.cira.colostate.edu/research/tropical-cyclones/ships/development_data/) |
| Atlantic | `lsdiaga_1982_2023_sat_ts_7day.txt`, 358,758,792 bytes |
| Eastern Pacific | `lsdiage_1982_2023_sat_ts_7day.txt`, 438,633,202 bytes |
| Retrieved | 2026-08-19 UTC |
| Record ends | 2023 |
| Provenance | [`provenance.json`](provenance.json) |
| Integrity manifest | [`files.sha256`](files.sha256) |

The payload is gitignored. A fresh clone has the documentation, provenance record, and checksum manifest but
not the bytes. Refetch from the pinned URLs and verify against the manifest.

## Parsing Contract

The layout matches the `lsdiag` contract documented for the real-time capture, with a longer forecast grid.
Verified against the retrieved files:

* ASCII fixed-width; one case per `HEAD`...`LAST` block.
* 31 five-character value slots per row, covering leads -12 through +168 h.
* The row descriptor sits at column 156; rows are space-padded past it.
* `9999` marks unavailable values.
* Blank leading slots mean the row does not cover those lead positions.

Whitespace tokenization is unsafe. Rows that begin at hour 0 leave the -12 and -6 slots blank, so splitting on
spaces shifts values onto the wrong lead. `tcri.parse.dev_ships` cuts slots by character offset.

## Lag Availability

Most rows carry values at hour 0 only. Of 127 descriptors, 17 carry any -6 or -12 h value, and they are the
track and ocean-analysis rows: `LAT`, `LON`, `DTL`, `VMAX`, `MSLP`, `DELV`, `INCV`, `TYPE`, `CSST`, `CD20`,
`CD26`, `COHC`, `DSST`, `DSTA`, `RSST`, `NAGE`, and `OAGE`.

Every atmospheric predictor exists at initialization only. A protocol that assumes documented lags such as
`t=-6` and `t=-12` are broadly available from this source is mistaken; that assumption holds for ocean and
track fields and fails for the shear, humidity, and thermodynamic families.

## Interpretation Cautions

* Positive-lead columns hold post-initialization analyses along the best track. They are future information
  and are excluded from every candidate-visible field.
* Predictor definitions and upstream analysis systems changed across the 1982-2023 record. Missingness is
  therefore time-dependent: `NOHC`, for example, is present for about 63 percent of cases because NCODA
  analyses begin partway through the record.
* Many values are stored as the physical value times a stated power of ten. Apply the documented scale rather
  than inferring it from magnitude.
* The paired predictor document retrieved with these files is in [`../docs/`](../docs/).
