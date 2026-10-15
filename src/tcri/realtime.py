"""The real-time 2026 data path: `lsdiag` predictors and working b-deck labels.

Both 2026 analyses (the prospective test and the full-season secondary) are scored
through this path, by the frozen final candidates, once, after 2 December. This module
builds their case table so the path can be checked before then. It never scores
anything and never reports a label statistic.

What is shared with the historical build, by reuse rather than reimplementation:

* `lsdiag` blocks are cut by `tcri.parse.dev_ships`, the same fixed-width slot parser
  as the developmental files, so blank leading slots stay blank and `9999` becomes
  missing. Only allowlisted rows at t=0 and the allowed lags are kept; positive leads,
  which in real time describe the operational forecast track, never enter the table.
* Labels use `dataset.attach_labels`, with the working b-deck in place of HURDAT2.
* Identity, physical-time deduplication, the land rule, and eligibility use
  `identity`, `landmask`, and `cases` unchanged.

What differs is documented field by field in `agu-26/reports/realtime-path.md`.

The b-deck format is the ATCF a/b-deck record documented by NRL
(https://science.nrlmry.navy.mil/atcf/docs/database/new/abrdeck.html), referenced from
the NHC ATCF README: comma-separated BASIN, CY, YYYYMMDDHH, minutes, TECH (`BEST`),
TAU, latitude, longitude, VMAX, MSLP, TY, then wind-radii fields. A time with 34, 50,
and 64 kt radii has one line per threshold, with identical position and intensity.

The table is written in two files. Predictors and initialization fields go to one;
outcome fields go to another that only the evaluator's locked-partition path reads.
Both 2026 partitions are locked (`config.LOCKED_PARTITIONS`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tcri import allowlist, capture, cases, config, dataset, identity, landmask
from tcri.parse import dev_ships

CASE_TABLE = config.DERIVED_DIR / "rt2026_cases.parquet"
LABEL_TABLE = config.DERIVED_DIR / "rt2026_labels.parquet"
IDENTITY_TABLE = config.DERIVED_DIR / "rt2026_identity.parquet"

# Outcome-side columns produced by `dataset.attach_labels`. They are kept out of the
# case table and stored only in the label table.
OUTCOME_COLUMNS = (
    "outcome_iso", "bt_status_outcome", "bt_vmax_outcome", "bt_lat_outcome",
    "bt_lon_outcome", "delta_vmax_kt", "ri_label",
)
KEY = ["physical_id", "init_iso"]


# ------------------------------------------------------------------- b-decks


def _signed(token: str) -> float:
    """ATCF latitude or longitude in tenths with a hemisphere letter: `1179W` -> -117.9."""
    token = token.strip()
    if not token or not token[:-1].isdigit():
        return np.nan
    value = int(token[:-1]) / 10.0
    return -value if token[-1] in "SW" else value


def parse_bdeck(path: Path) -> pd.DataFrame:
    """Working best-track points from one b-deck, one row per time."""
    records = []
    for line in path.read_text(errors="replace").splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 11 or fields[4] != "BEST":
            continue
        dtg, minutes = fields[2], fields[3]
        minute = int(minutes) if minutes.isdigit() else 0
        vmax = float(fields[8]) if fields[8].lstrip("-").isdigit() else np.nan
        mslp = float(fields[9]) if fields[9].lstrip("-").isdigit() else np.nan
        records.append(
            {
                "atcf_id": f"{fields[0]}{int(fields[1]):02d}{dtg[:4]}",
                "init_iso": f"{dtg[:4]}-{dtg[4:6]}-{dtg[6:8]}T{dtg[8:10]}:{minute:02d}:00Z",
                "status": fields[10],
                "bt_lat": _signed(fields[6]),
                "bt_lon": _signed(fields[7]),
                "bt_vmax_kt": vmax,
                "bt_mslp_hpa": mslp,
                "storm_name": fields[27] if len(fields) > 27 else "",
            }
        )
    columns = ["atcf_id", "init_iso", "status", "bt_lat", "bt_lon", "bt_vmax_kt", "bt_mslp_hpa", "storm_name"]
    frame = pd.DataFrame.from_records(records, columns=columns)
    # Same sentinel rule as HURDAT2: a non-positive wind or pressure is not a measurement.
    frame.loc[frame["bt_vmax_kt"] <= 0, "bt_vmax_kt"] = np.nan
    frame.loc[frame["bt_mslp_hpa"] <= 0, "bt_mslp_hpa"] = np.nan
    return frame.drop_duplicates(subset=["atcf_id", "init_iso"], keep="first").reset_index(drop=True)


def build_working_track(paths: dict[str, Path]) -> pd.DataFrame:
    """All b-decks as one track table with the columns `dataset.attach_labels` expects."""
    track = pd.concat([parse_bdeck(path) for _, path in sorted(paths.items())], ignore_index=True)
    return track.assign(record_id="")


# -------------------------------------------------------------------- lsdiag


def stem_identity(filename: str) -> tuple[str, str]:
    """ATCF identifier and initialization time from a `lsdiag` or `stext` filename.

    `26091400EP1526_lsdiag.dat` -> (`EP152026`, `2026-09-14T00:00:00Z`). This is the
    join key: identifier plus time, never storm number alone, because invest numbers
    are reused within a season.
    """
    stem = filename.split("_", 1)[0]
    yy, mm, dd, hh, basin, number, season = stem[0:2], stem[2:4], stem[4:6], stem[6:8], stem[8:10], stem[10:12], stem[12:14]
    return f"{basin}{number}20{season}", f"20{yy}-{mm}-{dd}T{hh}:00:00Z"


def parse_lsdiag(path: Path, filename: str | None = None) -> dict | None:
    """One real-time `lsdiag` file as a flat record of allowlisted t=0 and lag fields.

    Returns None when the file's `HEAD` disagrees with its filename, which would make
    the identifier-and-time join unsafe.
    """
    filename = filename or path.name
    parsed = list(dev_ships.iter_cases(path))
    if len(parsed) != 1:
        return None
    case = parsed[0]
    atcf_id, init_iso = stem_identity(filename)
    if case.header.atcf_id != atcf_id or case.header.init_iso != init_iso:
        return None

    flat = dev_ships.reduce_case(case)
    keep = {item.column for item in allowlist.build(list(flat))} | {cases.DISTANCE_TO_LAND_FIELD}
    record = {
        "atcf_id": atcf_id,
        "basin": case.header.basin,
        "season": case.header.season,
        "storm_number": case.header.storm_number,
        "init_iso": init_iso,
        "cycle_hour": case.header.cycle_hour,
        "lsdiag_file": filename,
        "head_vmax_kt": case.header.vmax_kt,
    }
    for column in sorted(keep):
        value = flat.get(column, np.nan)
        record[column] = np.nan if value == config.MISSING_SENTINEL else value
    return record


# --------------------------------------------------------------------- build


def build_cases(lsdiag_paths: dict[str, Path], bdeck_paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (eligible cases with labels, identity mapping, counts). Counts carry no labels."""
    records, rejected = [], 0
    for name, path in sorted(lsdiag_paths.items()):
        record = parse_lsdiag(path, name)
        if record is None:
            rejected += 1
        else:
            records.append(record)
    raw = pd.DataFrame.from_records(records)

    track = build_working_track(bdeck_paths)
    # Identity is resolved over numbered systems only. Invest and training numbers are
    # reused and excluded from the population, so they cannot join a physical cyclone.
    numbered = track[track["atcf_id"].str[2:4].astype(int) < 80]
    resolved = identity.resolve(numbered)
    mapping = resolved.mapping

    joined = dataset.attach_labels(raw, track)
    joined = joined.merge(mapping[["atcf_id", "physical_id"]], on="atcf_id", how="left")
    joined["physical_id"] = joined["physical_id"].fillna(joined["atcf_id"])

    predictors = [item.column for item in allowlist.build(list(joined.columns))]
    joined, dedup = identity.deduplicate_physical_time(joined, predictors)

    track = track.merge(mapping[["atcf_id", "physical_id"]], on="atcf_id", how="left")
    track["physical_id"] = track["physical_id"].fillna(track["atcf_id"])
    joined = joined.join(landmask.land_flags(joined, track))

    eligibility = cases.apply_eligibility(joined)
    frame = cases.add_derived_fields(eligibility.frame)
    frame["full_season_2026"] = frame["season"] == 2026
    frame = frame[frame["full_season_2026"]]
    freeze = config.PROSPECTIVE_FREEZE_UTC
    if freeze is None:
        frame["prospective"] = False
    else:
        frame["prospective"] = pd.to_datetime(frame["init_iso"], utc=True) > pd.to_datetime(freeze, utc=True)
    cases.assert_partition_integrity(frame.assign(partition="full_season_2026"))

    counts = {
        "lsdiag_files": len(lsdiag_paths),
        "lsdiag_records_parsed": len(records),
        "lsdiag_files_rejected_head_mismatch": rejected,
        "bdeck_files": len(bdeck_paths),
        "bdeck_points": int(len(track)),
        "identity": resolved.notes,
        "dedup": dedup,
        "eligibility": eligibility.counts,
        "eligible_cases": int(len(frame)),
        "eligible_cyclones": int(frame["physical_id"].nunique()),
        "eligible_cases_by_basin": frame["basin"].value_counts().sort_index().to_dict(),
        "eligible_cyclones_by_basin": frame.groupby("basin")["physical_id"].nunique().to_dict(),
        "prospective_freeze_utc": freeze,
        "prospective_cases": int(frame["prospective"].sum()),
    }
    return frame, mapping, counts


def build(as_of: str | None = None, root: Path | None = None) -> dict:
    """Build and store the locked 2026 tables from the versioned capture."""
    lsdiag_paths = capture.version_paths("lsdiag", root, as_of)
    bdeck_paths = capture.version_paths("btk", root, as_of)
    if not lsdiag_paths or not bdeck_paths:
        raise FileNotFoundError("no captured lsdiag or b-deck versions; run `tcri capture` first")
    frame, mapping, counts = build_cases(lsdiag_paths, bdeck_paths)
    config.DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=list(OUTCOME_COLUMNS)).to_parquet(CASE_TABLE, index=False)
    frame[KEY + list(OUTCOME_COLUMNS)].to_parquet(LABEL_TABLE, index=False)
    mapping.to_parquet(IDENTITY_TABLE, index=False)
    return {"as_of": as_of, **counts}


def read_locked(evaluator) -> pd.DataFrame:
    """Case and label tables joined, for an evaluator that holds a recorded unlock.

    This is the only reader of the label table. It refuses any evaluator that was not
    constructed through the unlock path, which requires the environment variable and
    writes the audit record.
    """
    from tcri.evaluator import LockedPartitionError

    if not getattr(evaluator, "allow_locked", False):
        raise LockedPartitionError("the 2026 tables are locked; they are read once, after the protocol freeze")
    frame = pd.read_parquet(CASE_TABLE)
    labels = pd.read_parquet(LABEL_TABLE)
    return frame.merge(labels, on=KEY, how="left", validate="one_to_one")
