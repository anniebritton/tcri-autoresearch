"""Provisional field-level predictor allowlist.

**Status: provisional.** The protocol requires a tropical-cyclone scientist to approve
the allowlist and the case rules before the protocol is frozen. Nothing here is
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

Basin and day of year are allowed: both are known at issuance and carry a physical
climatological interpretation. That choice is frozen here and recorded for review.
"""

from __future__ import annotations

from dataclasses import dataclass

from tcri.parse import dev_ships

# Lead times a candidate may observe. Negative and zero only.
ALLOWED_LEADS = (0, -6, -12)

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

# Rows with no source definition in either the retained data dictionary or the CIRA
# predictor document. Excluded until a source is confirmed, because a field whose
# meaning is inferred from row order cannot be audited.
#
# Two groups, and the distinction matters. The `X*` group is the one that actually
# occurs in the developmental record: thirteen rows, structurally parallel to the
# documented NCODA depth and temperature family, that were reaching candidate code
# unexamined. The `Y*`/`S*` group appears only in the 2026 real-time capture and is
# listed here for the prospective path; it excludes nothing from the historical build.
UNDOCUMENTED_DEVELOPMENTAL_ROWS = frozenset(
    {
        "XD16", "XD18", "XD20", "XD22", "XD24", "XD26", "XD28", "XD30",
        "XDFR", "XDML", "XDTX", "XTFR", "XTMX",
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

UNCONFIRMED_SOURCE_ROWS = UNDOCUMENTED_DEVELOPMENTAL_ROWS | UNDOCUMENTED_REALTIME_ROWS

# Packed rows are excluded from the provisional allowlist. Their slots are positions in
# a packed record rather than lead times, so each position needs its own field-level
# review before it can be exposed. `PSLV` additionally packs motion and constraint
# diagnostics whose scales differ by position.
EXCLUDED_PACKED_ROWS = dev_ships.PACKED_ROWS


@dataclass(frozen=True)
class AllowedField:
    column: str
    row: str
    lead_hours: int
    rationale: str


def is_allowed_row(row: str) -> bool:
    return not (
        row in OUTCOME_ROWS
        or row in NON_PREDICTOR_ROWS
        or row in UNCONFIRMED_SOURCE_ROWS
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
    "init_lat": "storm latitude at initialization",
    "init_lon": "storm longitude at initialization",
    "day_of_year": "seasonal position; climatological meaning, known at issuance",
    "basin_is_al": "basin indicator; known at issuance",
    "distance_to_land_km": "SHIPS distance to major land at initialization",
}


class TemporalLeakageError(AssertionError):
    """Raised when a candidate-visible feature is not known at initialization."""


def feature_valid_time_hours(column: str) -> int | None:
    """Valid time of a candidate-visible feature relative to initialization, if resolvable."""
    return 0 if column in DERIVED_FIELDS else lead_hours(column)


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
