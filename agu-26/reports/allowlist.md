# Provisional Predictor Allowlist

**Status: provisional and unapproved.** The research plan requires a tropical-cyclone scientist to approve the
predictor allowlist and case rules before the protocol is frozen. Nothing here has that approval. This document
exists so the pilot runs against a concrete, auditable predictor set, and so the review has something specific
to mark up.

Implemented in `src/tcri/allowlist.py`. Regenerate the counts with `uv run python -m tcri.cli prepare`.

## Governing Rule

Candidate code may receive only information available at forecast issuance.

## Composition

129 features reach candidate code.

| Group | Count |
|---|---|
| Environmental rows at t=0 | 105 |
| Ocean and track-analysis rows at t=-6 | 9 |
| The same rows at t=-12 | 9 |
| Evaluator-derived fields | 6 |

The nine rows with usable lags are `CSST`, `CD20`, `CD26`, `COHC`, `DSST`, `DSTA`, `RSST`, `NAGE`, and `OAGE`.

The six derived fields are `init_intensity_kt`, `init_lat`, `init_lon`, `day_of_year`, `basin_is_al`, and
`distance_to_land_km`.

## Exclusions

### Every Positive-Lead Column

In the developmental files, positive-lead columns hold post-initialization analyses along the best track, so
using them injects future information. In real-time `lsdiag` the same columns describe an operational forecast
track, so they are also a provenance mismatch prospectively. The two are not interchangeable, and the default
rule excludes both.

### Outcome-Bearing Rows At Every Lead

`VMAX`, `DELV`, `INCV`, and `MSLP` are excluded at all leads. `DELV` is the intensity change itself. `VMAX` at
t=0 combined with the outcome definition reconstructs the label whenever an outcome value is known.

Initial intensity is nonetheless a standard SHIPS predictor and is genuinely available at issuance, so it is
exposed through the separately named `init_intensity_kt` field taken from best track. Routing it that way means
no positive-lead `VMAX` slot can reach candidate code by accident.

### Rows With No Confirmed Source

A field whose meaning is inferred from row order cannot be audited, so any row undefined in both the retained
data dictionary and the CIRA predictor document is excluded.

The first version of this rule listed only `YDST`, `YNST`, `YOHC` and the `S*` profile family. Review showed
those names **do not occur anywhere in the developmental record** — they exist only in the 2026 real-time
capture — so the rule excluded nothing from the historical build while appearing to be one of its four load-
bearing exclusions.

Meanwhile thirteen rows that *do* occur were reaching candidate code unexamined: `XD16`, `XD18`, `XD20`,
`XD22`, `XD24`, `XD26`, `XD28`, `XD30`, `XDFR`, `XDML`, `XDTX`, `XTFR`, and `XTMX`. They are structurally
parallel to the documented NCODA depth and temperature family, which is precisely the inference the rule
forbids relying on. All thirteen are now excluded, taking the feature count from 142 to 129.

Note that `XDST`, `XNST`, `XOHC`, `XO20`, and `SDDC` **are** documented and remain allowed. The `Y*`/`S*` list
is retained for the prospective real-time path, where those rows do appear.

### Packed Rows

`PSLV`, `MTPW`, the IR records (`IR00`, `IRM1`, `IRM3`, `IRXX`), and the principal-component rows (`PC00`,
`PCM1`, `PCM3`) pack non-time diagnostics into the value slots. A slot index is a position in a packed record,
not a lead time, and `PSLV` mixes scales across positions. Each position needs its own field-level review
before exposure.

This is the largest deliberate omission. The IR records carry the satellite-derived predictors that matter most
for rapid intensification, so admitting them is likely the highest-value single change the review can make.

### Direct Case Identifiers

Absolute date, year, ATCF identifier, row number, and partition label are never exposed. Basin and day of year
*are* exposed: both are known at issuance and carry a physical climatological interpretation. That choice is
frozen here rather than left implicit.

## Structured Missingness

Missingness is time-dependent because satellite and ocean predictors entered the record at different dates.
`NOHC` is present for about 63 percent of cases because NCODA analyses begin partway through the record.
Missing-value indicators are permitted, but the report must show performance by era and repeat the primary
analysis on a modern-era subset chosen before the locked test is opened. That subset is not yet chosen.

## Empty Columns Are Dropped

Applying the lead rule to the developmental record produced 192 columns with no observed value at all: the
-6 and -12 h slots for every atmospheric row, which the source leaves blank by construction.

The evaluator drops features with no observed value in the **fitting** partition and records the count. Using
the fitting partition alone means the decision never inspects validation or locked data.

This is not cosmetic. Handing a candidate 218 all-missing columns wastes the search, and it breaks model
families whose binning step cannot fit an empty column. During the pilot that defect appeared as a total
failure of the gradient-boosting arm while the logistic arm ran normally, because an imputation step silently
removed the empty columns for one and not the other.

## This Is Not The Table The Protocol Requires

The research plan requires the published allowlist to give, for every predictor: source record and field name,
permitted time index, units and scaling, missing-value representation, historical and real-time definitions,
and the reason the value was available at initialization.

What exists here is group counts and exclusion rules. No per-field table has been produced, and no scale
factors are applied anywhere in the pipeline even though many values are stored as the physical value times a
power of ten. **That requirement is unmet**, and it is a freeze-gate item rather than a documentation nicety:
the per-field review is where a domain scientist would catch what group-level reasoning misses, as the
thirteen `X*` rows above demonstrate.

## Open Items For Review

1. Approve or revise the exclusion of the packed IR and principal-component records.
2. Rule on the thirteen `X*` rows: exclude permanently, or restore them if CIRA can confirm their definitions.
3. Rule on `NAGE` and `OAGE`, which are analysis-age metadata rather than geophysical predictors.
4. Confirm that exposing basin and day of year is acceptable.
5. Choose the modern-era subset before the locked test opens.
6. Confirm the initial-over-water test, and supply the land mask for the major-land-crossing rule, which is
   currently **not implemented** in `src/tcri/cases.py`.
7. Produce the per-field table above.
