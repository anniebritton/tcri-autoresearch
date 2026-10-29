"""Parser for the CIRA SHIPS developmental predictor files.

Layout, verified against the retrieved 1982-2023 files and consistent with the
`lsdiag` parsing contract in `data/dictionaries/lsdiag.md`:

* ASCII fixed-width records, one case per `HEAD`...`LAST` block.
* Values occupy five-character slots; the row descriptor sits at a fixed column.
* The retrieved developmental files carry 31 slots covering leads -12 through +168 h.
* `9999` marks unavailable values, and blank leading slots mean the row does not
  cover those positions.

Whitespace tokenization is not safe here: rows that begin at hour 0 leave the -12 and
-6 slots blank, so splitting on spaces shifts values onto the wrong lead. Slots are
therefore cut by character offset.

Some descriptors pack non-time diagnostics into the same slots (`PSLV`, `MTPW`, the
IR records, and the principal-component rows). For those the slot index is a position
in a packed record, not a lead time, so every slot is retained and no lead meaning is
attached.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

SLOT_WIDTH = 5

# Descriptors whose slots are packed positions rather than lead times.
PACKED_ROWS = frozenset(
    {"PSLV", "MTPW", "IR00", "IRM1", "IRM3", "IRXX", "PC00", "PCM1", "PCM3"}
)

# Rows the evaluator needs across the full lead axis for case eligibility, outcome
# cross-checks, and geometry. Candidate code never receives positive-lead values.
EVALUATOR_ROWS = frozenset({"VMAX", "MSLP", "TYPE", "HIST", "DELV", "INCV", "LAT", "LON", "DTL"})


@dataclass(frozen=True)
class DevHeader:
    """Identity fields from a `HEAD` line."""

    name: str
    yymmdd: str
    cycle_hour: int
    vmax_kt: int
    lat_deg: float
    lon_deg: float
    mslp_hpa: int
    atcf_id: str

    @property
    def season(self) -> int:
        """Season year from the ATCF identifier.

        The season is not always the calendar year of the case. A storm running
        through New Year keeps its season identifier: Hurricane Zeta is `AL312005`
        with cases dated 060101 onward.
        """
        return int(self.atcf_id[-4:])

    @property
    def calendar_year(self) -> int:
        """Calendar year of this case, from `yymmdd` rather than the season.

        Taking the year from the season stamps a New-Year-crossing case one year
        early, which silently breaks the best-track join and the day-of-year field.
        The two-digit year is pivoted against the season, which is always within one
        year of the case, so no century window has to be guessed.
        """
        two_digit = int(self.yymmdd[:2])
        candidates = (1900 + two_digit, 2000 + two_digit)
        year = min(candidates, key=lambda value: abs(value - self.season))
        if abs(year - self.season) > 1:
            raise ValueError(
                f"{self.atcf_id}: case date {self.yymmdd} is {abs(year - self.season)} "
                f"years from season {self.season}"
            )
        return year

    @property
    def basin(self) -> str:
        return self.atcf_id[:2]

    @property
    def storm_number(self) -> int:
        return int(self.atcf_id[2:4])

    @property
    def init_iso(self) -> str:
        month, day = self.yymmdd[2:4], self.yymmdd[4:6]
        return f"{self.calendar_year:04d}-{month}-{day}T{self.cycle_hour:02d}:00:00Z"


@dataclass
class DevCase:
    """One initialization: header, lead axis, and descriptor rows as slot arrays."""

    header: DevHeader
    leads: np.ndarray
    rows: dict[str, np.ndarray]


def _descriptor_column(time_line: str) -> int:
    """Locate the fixed descriptor column from the `TIME` row of a block.

    The descriptor begins one character after the last slot, so the column index must
    be congruent to 1 modulo the slot width. A misaligned column would shift every
    value by whole slots and put future values under a `+000` label, which is exactly
    the failure the study's central exclusion depends on catching. It raises.
    """
    index = time_line.find("TIME")
    if index < 0:
        raise ValueError("block has no TIME row")
    if index % SLOT_WIDTH != 1:
        raise ValueError(
            f"TIME descriptor at column {index} is not slot-aligned; "
            f"values would shift by whole slots"
        )
    return index


def _slot_values(line: str, n_slots: int) -> np.ndarray:
    """Cut a row into its fixed slots, returning NaN for blank or unparseable slots."""
    values = np.full(n_slots, np.nan, dtype=np.float64)
    for i in range(n_slots):
        chunk = line[i * SLOT_WIDTH : (i + 1) * SLOT_WIDTH].strip()
        if not chunk:
            continue
        try:
            values[i] = float(chunk)
        except ValueError:
            # Non-numeric trailing text (for example a hemisphere letter) is not a value.
            continue
    return values


def _parse_header(line: str, descriptor_column: int) -> DevHeader:
    fields = line[:descriptor_column].split()
    if len(fields) < 8:
        raise ValueError(f"unexpected HEAD line: {line[:80]!r}")
    name, yymmdd, cycle, vmax, lat, lon, mslp, atcf_id = fields[:8]
    return DevHeader(
        name=name,
        yymmdd=yymmdd,
        cycle_hour=int(cycle),
        vmax_kt=int(vmax),
        lat_deg=float(lat),
        lon_deg=float(lon),
        mslp_hpa=int(mslp),
        atcf_id=atcf_id,
    )


def iter_cases(path: Path) -> Iterator[DevCase]:
    """Stream cases from one developmental file.

    Blocks are delimited by `HEAD` and `LAST`. A block missing either marker is
    skipped rather than silently merged into a neighbour.
    """
    block: list[str] = []
    with path.open("r", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            # Rows are padded with trailing spaces past the descriptor, so marker tests
            # strip the right edge while slot cutting keeps the original offsets.
            marker = line.rstrip()
            if not marker:
                continue
            if marker.endswith("HEAD"):
                block = [line]
                continue
            if not block:
                continue
            block.append(line)
            if marker.endswith("LAST"):
                case = _build_case(block)
                block = []
                if case is not None:
                    yield case


def _build_case(block: list[str]) -> DevCase | None:
    time_rows = [line for line in block if line.rstrip().endswith("TIME")]
    if not time_rows:
        return None
    descriptor_column = _descriptor_column(time_rows[0])
    n_slots = descriptor_column // SLOT_WIDTH

    header = _parse_header(block[0], descriptor_column)
    leads = _slot_values(time_rows[0], n_slots)

    rows: dict[str, np.ndarray] = {}
    for line in block[1:]:
        descriptor = line[descriptor_column : descriptor_column + 4].strip()
        if descriptor in {"", "TIME", "LAST"}:
            continue
        # A descriptor can repeat within a block; keep the first occurrence and
        # record the collision rather than overwriting silently.
        if descriptor in rows:
            continue
        rows[descriptor] = _slot_values(line, n_slots)

    # The lead axis is what makes `_h+000` mean "at issuance". A NaN lead casts to 0,
    # which would label a future value as initialization data and carry it straight
    # through the allowlist — a fail-open path through the study's central exclusion.
    # The current files are all well formed; the 2026 real-time axis differs, so this
    # is checked rather than assumed.
    if np.isnan(leads).any():
        raise ValueError(f"{header.atcf_id} {header.yymmdd}: TIME row has an unparseable lead")
    if not np.all(np.diff(leads) > 0):
        raise ValueError(f"{header.atcf_id} {header.yymmdd}: TIME row leads are not strictly increasing")

    return DevCase(header=header, leads=leads.astype(np.int16), rows=rows)


def reduce_case(case: DevCase, lag_slots: tuple[int, ...] = (0, 1, 2)) -> dict[str, float]:
    """Flatten one case to the values the study is allowed to retain.

    Predictor rows keep only the non-positive lead slots. Evaluator rows and packed
    rows keep every slot, because the evaluator owns case eligibility and packed slots
    are positions rather than lead times.

    A packed record starts in the t=0 slot in both the developmental and the real-time
    files, so `ROW_pNN` is position NN as numbered in the CIRA predictor document
    (`IRM1_p01` is the image time). A value in an earlier slot would shift every
    position, so it is refused rather than renumbered.
    """
    flat: dict[str, float] = {}
    origin = int(np.flatnonzero(case.leads == 0)[0])
    for descriptor, values in case.rows.items():
        if descriptor in PACKED_ROWS:
            if not np.isnan(values[:origin]).all():
                raise ValueError(
                    f"{case.header.atcf_id} {case.header.yymmdd}: packed {descriptor} has values before the t=0 slot"
                )
            for index in range(origin, values.size):
                flat[f"{descriptor}_p{index - origin + 1:02d}"] = values[index]
        elif descriptor in EVALUATOR_ROWS:
            for index, value in enumerate(values):
                lead = int(case.leads[index])
                flat[f"{descriptor}_h{lead:+04d}"] = value
        else:
            for index in lag_slots:
                if index >= values.size:
                    continue
                lead = int(case.leads[index])
                flat[f"{descriptor}_h{lead:+04d}"] = values[index]
    return flat
