"""Provisional field-level predictor allowlist.

**Status: provisional.** The protocol requires the allowlist and the case rules to be
reviewed before the protocol is frozen. Nothing here is
approved. This file exists so the pilot has a concrete, auditable predictor set; it is
not a scientific endorsement of any field.

Governing rule: candidate code may receive only information available at forecast
issuance. That yields three hard exclusions.

* **Every positive-lead column is excluded.** In the developmental files those columns
  hold post-initialization analyses along the best track, so using them injects future
  information. In real-time `lsdiag` the same columns describe an operational forecast
  track, so they are also a provenance mismatch prospectively.
* **Outcome-bearing rows are excluded at all leads** (`VMAX`, `DELV`, `INCV`, `MSLP`).
  `DELV` is the intensity change itself, and `VMAX` at t=0 with the outcome definition
  reconstructs the label whenever the outcome value is known.
* **Direct case identifiers are excluded**: absolute date, year, ATCF identifier, row
  number, and partition label.

`VMAX` at t=0 deserves a note. Initial intensity is available at issuance and is a
standard SHIPS predictor, so excluding it is conservative. It is exposed here through
the separate, explicitly named `init_intensity` field rather than through the `VMAX`
row, so that no positive-lead `VMAX` slot can reach candidate code by accident.
The best-track intensities 6 and 12 h before initialization are exposed the same way
(`intensity_6h_before_kt`, `intensity_12h_before_kt`); a candidate can form the prior
12 h intensity change used by SHIPS-RII from them. The real-time `lsdiag` files carry no
`VMAX` or `INCV` row and leave the earlier `DELV` slots blank, so the best track is the
one source available for both the historical and the 2026 cases.

Basin and day of year are allowed: both are known at issuance and carry a physical
climatological interpretation. That choice is frozen here and recorded for review.
"""

from __future__ import annotations

from dataclasses import dataclass

from tcri.parse import dev_ships

# Lead times a candidate may observe. The developmental files also carry -6 and -12 h
# values for a few rows, but the 2026 real-time files leave those slots blank or
# missing, so a model using them could not be applied to 2026 cases. Decided
# 2026-10-27 (docs/decision-log.md).
ALLOWED_LEADS = (0,)

# Rows the 2026 real-time files never supply, excluded for the same reason: `NAGE` and
# `OAGE` are absent, and `RSST` is present with every value missing. Decided 2026-10-27.
ROWS_MISSING_IN_REALTIME = frozenset({"NAGE", "OAGE", "RSST"})

# Rows excluded at every lead because they carry or reconstruct the outcome.
OUTCOME_ROWS = frozenset({"VMAX", "DELV", "INCV", "MSLP"})

# Rows excluded because they are track bookkeeping rather than environment, or because
# their meaning is undocumented in the public predictor file.
NON_PREDICTOR_ROWS = frozenset(
    {
        "TIME",
        "HEAD",
        "LAST",
        "TYPE",  # system-type bookkeeping; eligibility uses best-track status instead
        "HIST",  # intensity history, outcome-adjacent
    }
)

# Excluded source rows, in two groups.
#
# The `X*` NCODA climatology rows: the CIRA predictor document defines them as a range
# ("XNST-XO20: Climatological values of the NCODA variables"), so they are documented,
# but they are climatological values rather than observations of the storm environment,
# and they do not appear in the real-time files, so a model using them could not be run
# on 2026 cases. `XDST`, `XNST`, and `XOHC` are also climatological but do appear in the
# real-time files, so they stay. Decided 2026-10-27 (docs/decision-log.md).
#
# The `Y*`/`S*` group appears only in the 2026 real-time capture, is defined in neither
# source document, and is listed here for the prospective path; it excludes nothing from
# the historical build.
CLIMATOLOGY_ROWS_ABSENT_IN_REALTIME = frozenset(
    {
        "XD16", "XD18", "XD20", "XD22", "XD24", "XD26", "XD28", "XD30",
        "XDFR", "XDML", "XDTX", "XTFR", "XTMX", "XO20",
    }
)

UNDOCUMENTED_REALTIME_ROWS = frozenset(
    {
        "YDST", "YNST", "YOHC",
        "SSST", "SSTA", "STMX", "SDTX", "SDML",
        "SD30", "SD28", "SD26", "SD24", "SD22", "SD20", "SD18", "SD16",
        "SDFR", "STFR", "SOHC", "SO20",
    }
)

UNCONFIRMED_SOURCE_ROWS = CLIMATOLOGY_ROWS_ABSENT_IN_REALTIME | UNDOCUMENTED_REALTIME_ROWS

# Packed rows hold positions in a record rather than lead times, so they are excluded
# unless a position is admitted below. `PSLV` packs motion and constraint diagnostics
# whose scales differ by position.
EXCLUDED_PACKED_ROWS = dev_ships.PACKED_ROWS

# Admitted 2026-10-27 (docs/decision-log.md): the GOES infrared records `IRM1` and
# `IRM3`, nominally 1.5 and 3 h before initialization, positions 2-17 as numbered in the
# CIRA predictor document (brightness-temperature means, spreads, cold-cloud area
# fractions, extremes, and their radii). Position 1 is the image time and is used only
# to withhold a record whose image is not at or before t=0 (`cases.withhold_unverified_images`).
# Not admitted: `IR00`, whose developmental image is often taken after initialization
# while the real-time image is not; positions 18-20, which the document does not define;
# `IRXX`, generated from predictors the document does not name; and the principal-
# component rows, whose components the document does not specify.
ADMITTED_PACKED_RECORDS = {"IRM1": -1.5, "IRM3": -3.0}  # nominal image time, hours
ADMITTED_PACKED_POSITIONS = range(2, 18)
IMAGE_TIME_POSITION = 1


def admitted_packed_columns(record: str) -> list[str]:
    return [f"{record}_p{position:02d}" for position in ADMITTED_PACKED_POSITIONS]


_ADMITTED_PACKED_COLUMNS = {
    column: record for record in ADMITTED_PACKED_RECORDS for column in admitted_packed_columns(record)
}


@dataclass(frozen=True)
class AllowedField:
    column: str
    row: str
    lead_hours: float
    rationale: str


def is_allowed_row(row: str) -> bool:
    return not (
        row in OUTCOME_ROWS
        or row in NON_PREDICTOR_ROWS
        or row in UNCONFIRMED_SOURCE_ROWS
        or row in ROWS_MISSING_IN_REALTIME
        or row in EXCLUDED_PACKED_ROWS
        or row in {"LAT", "LON", "DTL"}  # geometry is exposed through derived fields
    )


def lead_hours(column: str) -> int | None:
    """Lead time encoded in a `ROW_h+NNN` column name, or None when there is none."""
    row, sep, lead_token = column.partition("_h")
    if not sep or not row:
        return None
    try:
        return int(lead_token)
    except ValueError:
        return None


def build(available_columns: list[str]) -> list[AllowedField]:
    """Select the allowlisted subset of a case table's columns."""
    allowed: list[AllowedField] = []
    for column in available_columns:
        if column in _ADMITTED_PACKED_COLUMNS:
            record = _ADMITTED_PACKED_COLUMNS[column]
            allowed.append(
                AllowedField(
                    column=column,
                    row=record,
                    lead_hours=ADMITTED_PACKED_RECORDS[record],
                    rationale="GOES infrared record before initialization",
                )
            )
            continue
        lead = lead_hours(column)
        if lead is None:
            continue
        row = column.partition("_h")[0]
        if lead > 0:
            continue
        if lead not in ALLOWED_LEADS:
            continue
        if not is_allowed_row(row):
            continue
        allowed.append(
            AllowedField(
                column=column,
                row=row,
                lead_hours=lead,
                rationale="environmental predictor available at issuance",
            )
        )
    return sorted(allowed, key=lambda field: (field.row, -field.lead_hours))


# Derived fields computed by the evaluator and exposed alongside the allowlisted rows.
DERIVED_FIELDS = {
    "init_intensity_kt": "best-track maximum wind at initialization, available at issuance",
    "intensity_6h_before_kt": "best-track maximum wind 6 h before initialization",
    "intensity_12h_before_kt": "best-track maximum wind 12 h before initialization",
    "init_lat": "storm latitude at initialization",
    "init_lon": "storm longitude at initialization",
    "day_of_year": "seasonal position; climatological meaning, known at issuance",
    "basin_is_al": "basin indicator; known at issuance",
    "distance_to_land_km": "SHIPS distance to major land at initialization",
}


class TemporalLeakageError(AssertionError):
    """Raised when a candidate-visible feature is not known at initialization."""


def feature_valid_time_hours(column: str) -> float | None:
    """Valid time of a candidate-visible feature relative to initialization, if resolvable."""
    if column in DERIVED_FIELDS:
        return 0
    if column in _ADMITTED_PACKED_COLUMNS:
        return ADMITTED_PACKED_RECORDS[_ADMITTED_PACKED_COLUMNS[column]]
    return lead_hours(column)


def check_temporal_validity(features: list[str]) -> None:
    """Reject the pipeline if any feature has a positive or unknown valid time.

    `build` already drops positive leads. This is a name-level backstop on the final
    feature list, run immediately before any fit: it catches a feature that reaches
    the list by any other route, and fails closed on one whose time cannot be
    resolved. It shares `lead_hours` with `build`, so it cannot catch a slot that is
    mislabelled at parse time, and derived fields are trusted at t=0 by registry.
    """
    times = {name: feature_valid_time_hours(name) for name in features}
    invalid = [name for name, hours in times.items() if hours is None or hours > 0]
    if invalid:
        raise TemporalLeakageError(
            f"{len(invalid)} candidate-visible features are not known at initialization: {invalid[:5]}"
        )
