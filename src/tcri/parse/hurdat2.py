"""Parser for NHC HURDAT2 final best-track files.

Format, per the paired format document and verified against the retrieved files:

* A header line gives the ATCF basin identifier, the storm name, and the number of
  data rows that follow.
* Each data row gives date, UTC time, a record identifier, the system status, latitude
  and longitude with hemisphere letters, maximum sustained wind in knots, minimum
  pressure, and wind radii.
* `-999` marks a missing value.

HURDAT2 supplies the study's outcome labels. Best track is a post-storm reanalysis,
so a label can change in a later revision; the retrieved revision date is pinned in
the collection's provenance record.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# HURDAT2 uses -999 for missing and older records also carry -99 for an unknown
# maximum wind. Neither constant is used for nulling: `dataset.build_best_track`
# treats any non-positive wind or pressure as missing, which covers both sentinels and
# any future variant. These are kept for reference only, so that a reader who meets a
# raw -99 knows what it is.
SENTINEL_VALUES = (-999, -99)


@dataclass(frozen=True)
class BestTrackPoint:
    atcf_id: str
    name: str
    date: str  # YYYYMMDD
    time_utc: str  # HHMM
    record_id: str
    status: str
    lat_deg: float  # positive north
    lon_deg: float  # positive east
    vmax_kt: int
    mslp_hpa: int

    @property
    def init_iso(self) -> str:
        return (
            f"{self.date[:4]}-{self.date[4:6]}-{self.date[6:8]}"
            f"T{self.time_utc[:2]}:{self.time_utc[2:4]}:00Z"
        )

    @property
    def basin(self) -> str:
        return self.atcf_id[:2]

    @property
    def season(self) -> int:
        return int(self.atcf_id[-4:])


def _signed_degrees(token: str) -> float:
    """Convert `28.0N` or `94.8W` to signed degrees, north and east positive."""
    token = token.strip()
    value = float(token[:-1])
    hemisphere = token[-1].upper()
    if hemisphere in {"S", "W"}:
        return -value
    return value


def iter_points(path: Path) -> Iterator[BestTrackPoint]:
    """Stream every best-track point in one HURDAT2 file."""
    with path.open("r", errors="replace") as handle:
        atcf_id = ""
        name = ""
        expected = 0
        seen = 0
        for raw in handle:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            fields = [field.strip() for field in line.split(",")]
            is_header = len(fields) >= 3 and fields[0][:2].isalpha() and fields[0][2:4].isdigit()
            if is_header and len(fields) <= 4:
                if expected and seen != expected:
                    raise ValueError(
                        f"{atcf_id}: header promised {expected} rows but {seen} were read"
                    )
                atcf_id, name = fields[0], fields[1]
                expected = int(fields[2])
                seen = 0
                continue
            if not atcf_id:
                continue
            seen += 1
            yield BestTrackPoint(
                atcf_id=atcf_id,
                name=name,
                date=fields[0],
                time_utc=fields[1],
                record_id=fields[2],
                status=fields[3],
                lat_deg=_signed_degrees(fields[4]),
                lon_deg=_signed_degrees(fields[5]),
                vmax_kt=int(fields[6]),
                mslp_hpa=int(fields[7]),
            )
        if expected and seen != expected:
            raise ValueError(f"{atcf_id}: header promised {expected} rows but {seen} were read")
