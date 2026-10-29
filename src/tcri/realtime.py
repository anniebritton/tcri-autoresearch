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

What differs is documented field by field in `docs/protocol.md`, "2026 Season Handling".

The b-deck format is the ATCF a/b-deck record documented by NRL
(https://science.nrlmry.navy.mil/atcf/docs/database/new/abrdeck.html), referenced from
the NHC ATCF README: comma-separated BASIN, CY, YYYYMMDDHH, minutes, TECH (`BEST`),
TAU, latitude, longitude, VMAX, MSLP, TY, then wind-radii fields. A time with 34, 50,
and 64 kt radii has one line per threshold, with identical position and intensity.

Each build goes to its own directory, `derived/rt2026/<build UTC>/`, and is never
overwritten. It holds four tables and a record of how they were made:

* `index.parquet`: identifiers, times, basin, genesis time, and partition flags only.
  No intensity, predictor, or outcome column, because the working-best-track wind at
  t=0 of the case 24 h later is the outcome of this one: any table holding intensity
  for consecutive cases holds the labels.
* `locked.parquet`: everything else, predictors and intensities included. It is read
  only by `read_locked`, behind the evaluator's unlock.
* `track.parquet`: the working best track the labels came from, read only by
  `read_locked` to check label provenance.
* `identity.parquet`: the physical-cyclone mapping.
* `build.json`: `as_of`, the freeze, prospective-boundary, and last-initialization values, counts, and the
  version path and sha256 of every input file.

Both 2026 partitions are locked (`config.LOCKED_PARTITIONS`).

`prospective` is a property of a physical cyclone, not a case: a cyclone is prospective
only if its first working-best-track fix, disturbance stage included, is after
`config.PROSPECTIVE_BOUNDARY_UTC`, the end of the agent model's training-data cutoff
month. Every eligible case of such a cyclone is prospective; a cyclone that formed
earlier is never split across the boundary and stays in `full_season_2026` only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tcri import allowlist, capture, cases, config, dataset, identity, landmask
from tcri.parse import dev_ships
from tcri.provenance import utc_now

BUILD_ROOT = config.DERIVED_DIR / "rt2026"

# The only columns written outside the locked table. Nothing here carries intensity.
INDEX_COLUMNS = (
    "physical_id", "atcf_id", "init_iso", "basin", "season", "storm_number",
    "cycle_hour", "lsdiag_file", "genesis_utc", "full_season_2026", "prospective",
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
                # NHC tags pre-numbering fixes with a genesis number shared by the
                # invest and the numbered b-deck; it links the two for genesis time.
                "genesis_num": fields[fields.index("genesis-num") + 1] if "genesis-num" in fields[:-1] else "",
            }
        )
    columns = ["atcf_id", "init_iso", "status", "bt_lat", "bt_lon", "bt_vmax_kt", "bt_mslp_hpa",
               "storm_name", "genesis_num"]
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
    image_times = {f"{record}_p{allowlist.IMAGE_TIME_POSITION:02d}" for record in allowlist.ADMITTED_PACKED_RECORDS}
    keep = {item.column for item in allowlist.build(list(flat))} | {cases.DISTANCE_TO_LAND_FIELD} | image_times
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

    # The last eligible initialization is fixed by the protocol so its outcome falls
    # inside the season; later cases never enter either 2026 analysis.
    last = pd.to_datetime(config.LAST_ELIGIBLE_INIT_UTC, utc=True)
    late = pd.to_datetime(joined["init_iso"], utc=True) > last
    joined = joined[~late]

    eligibility = cases.apply_eligibility(joined)
    eligibility.counts["excluded_after_last_eligible_initialization"] = int(late.sum())
    frame = cases.add_derived_fields(eligibility.frame)
    frame = frame[frame["season"] == 2026].assign(full_season_2026=True)
    # The label-free seeded-defect checks, as in `Evaluator.prepare`. Real-time files
    # carry no header position or `LAT`/`LON` rows, so alignment uses `TLAT`/`TLON`.
    # Provenance and label identity read outcomes and run in `read_locked`.
    dataset.check_wind_units(frame)
    dataset.check_outcome_interval(frame, labels=False)
    check_alignment(frame)

    genesis = genesis_times(track)
    frame["genesis_utc"] = frame["physical_id"].map(genesis)
    frame["prospective"] = prospective_flags(frame["genesis_utc"], config.PROSPECTIVE_BOUNDARY_UTC)
    assert_one_partition_per_cyclone(frame)
    cases.assert_partition_integrity(frame.assign(partition=np.where(frame["prospective"], "prospective", "full_season_2026")))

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
        "prospective_freeze_utc": config.PROSPECTIVE_FREEZE_UTC,
        "prospective_boundary_utc": config.PROSPECTIVE_BOUNDARY_UTC,
        "last_eligible_init_utc": config.LAST_ELIGIBLE_INIT_UTC,
        "prospective_cases": int(frame["prospective"].sum()),
        "prospective_cyclones": int(frame.loc[frame["prospective"], "physical_id"].nunique()),
    }
    return frame, mapping, counts


# Real-time `TLAT`/`TLON` at hour 0 is the operational initial position, which differs
# from the later working best track by a median of 0.3 degrees in the 2026 capture as
# of 2026-10-15; 79 percent of positions lie within 0.5 degrees at the stated time
# against at most 22 percent when shifted 6 h either way. The check catches a record
# joined to the wrong time, not small position revisions.
REALTIME_POSITION_TOLERANCE_DEG = 0.5
MIN_REALTIME_POSITION_AGREEMENT = 0.6


def check_alignment(cases_frame: pd.DataFrame) -> None:
    """Real-time positions at hour 0 must describe the storm at the stated initialization."""
    if cases_frame.empty or "TLAT_h+000" not in cases_frame:
        return
    present = cases_frame["TLAT_h+000"].notna() & cases_frame["bt_lat_init"].notna()
    if not present.any():
        return
    lat = cases_frame["TLAT_h+000"] / 10
    lon = -cases_frame["TLON_h+000"] / 10
    lon_gap = ((lon - cases_frame["bt_lon_init"] + 180) % 360 - 180).abs()
    agree = ((lat - cases_frame["bt_lat_init"]).abs() <= REALTIME_POSITION_TOLERANCE_DEG) & (
        lon_gap <= REALTIME_POSITION_TOLERANCE_DEG
    )
    share = float(agree[present].mean())
    if share < MIN_REALTIME_POSITION_AGREEMENT:
        raise AssertionError(
            f"time alignment: only {share:.1%} of real-time TLAT/TLON hour-0 positions lie within "
            f"{REALTIME_POSITION_TOLERANCE_DEG} degrees of the working best track at their stated time"
        )


def genesis_times(track: pd.DataFrame) -> dict[str, str]:
    """First working-best-track fix of each physical cyclone, disturbance stage included.

    Fixes on an invest b-deck that shares the cyclone's basin and NHC genesis number
    count too, so a pre-numbering phase that NHC tracked under another identifier moves
    genesis earlier, never later.
    """
    track = track.assign(_genesis_key=track["atcf_id"].str[:2] + track["genesis_num"])
    by_key = track[track["genesis_num"] != ""].groupby("_genesis_key")["init_iso"].min()
    first: dict[str, str] = {}
    for physical_id, group in track.groupby("physical_id"):
        times = [group["init_iso"].min()]
        times += [by_key[key] for key in group["_genesis_key"].unique() if key in by_key.index]
        first[physical_id] = min(times)
    return first


def prospective_flags(genesis_utc: pd.Series, boundary: str | None) -> pd.Series:
    """True for every case of a cyclone whose genesis is after the prospective boundary."""
    if boundary is None:
        return pd.Series(False, index=genesis_utc.index)
    genesis = pd.to_datetime(genesis_utc, utc=True)
    # A case with no b-deck genesis cannot be shown to postdate the boundary.
    return (genesis > pd.to_datetime(boundary, utc=True)).fillna(False).astype(bool)


def assert_one_partition_per_cyclone(frame: pd.DataFrame) -> None:
    """No physical cyclone may be split between prospective and full-season-only."""
    split = frame.groupby("physical_id")["prospective"].nunique()
    if (split > 1).any():
        raise AssertionError(f"cyclones split across the prospective boundary: {sorted(split[split > 1].index)[:5]}")


def build(as_of: str | None = None, root: Path | None = None, out: Path | None = None) -> dict:
    """Build the locked 2026 tables from the versioned capture into a new build directory."""
    lsdiag_paths = capture.version_paths("lsdiag", root, as_of)
    bdeck_paths = capture.version_paths("btk", root, as_of)
    if not lsdiag_paths or not bdeck_paths:
        raise FileNotFoundError("no captured lsdiag or b-deck versions; run `tcri capture` first")
    frame, mapping, counts = build_cases(lsdiag_paths, bdeck_paths)

    built = utc_now()
    directory = (out or BUILD_ROOT) / built.replace(":", "")
    directory.mkdir(parents=True, exist_ok=False)  # a build is never overwritten
    frame[list(INDEX_COLUMNS)].to_parquet(directory / "index.parquet", index=False)
    frame.to_parquet(directory / "locked.parquet", index=False)
    # The working best track holds every outcome wind, so it is as locked as the cases.
    build_working_track(bdeck_paths).to_parquet(directory / "track.parquet", index=False)
    mapping.to_parquet(directory / "identity.parquet", index=False)
    metadata = {
        "built_utc": built,
        "as_of": as_of,
        "prospective_freeze_utc": config.PROSPECTIVE_FREEZE_UTC,
        "prospective_boundary_utc": config.PROSPECTIVE_BOUNDARY_UTC,
        "last_eligible_init_utc": config.LAST_ELIGIBLE_INIT_UTC,
        "inputs": {
            f"{source}/{name}": path.name  # the version file is named by its sha256
            for source, paths in (("lsdiag", lsdiag_paths), ("btk", bdeck_paths))
            for name, path in paths.items()
        },
        "counts": counts,
    }
    (directory / "build.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n")
    return {"build": str(directory), "as_of": as_of, **counts}


def latest_build(out: Path | None = None) -> Path:
    builds = sorted(path for path in (out or BUILD_ROOT).glob("*") if (path / "build.json").exists())
    if not builds:
        raise FileNotFoundError("no 2026 build with a build.json; run `tcri build-realtime`")
    return builds[-1]


def read_locked(evaluator, build: Path | None = None) -> pd.DataFrame:
    """The locked 2026 table, for an evaluator whose `allow_locked` flag is set.

    The check is a flag, not a permission: the evaluator sets it only through the
    unlock path, which needs the environment variable and writes the audit record,
    but any code can set the attribute. Keeping the tables off agent-reachable disks
    is the protection.

    The build must pass `check_build`. The seeded-defect checks that read outcomes,
    label provenance against the working best track and label identity, run here,
    behind the lock, on every read.
    """
    from tcri.evaluator import LockedPartitionError

    if not getattr(evaluator, "allow_locked", False):
        raise LockedPartitionError("the 2026 tables are locked; they are read once, after the protocol freeze")
    build = check_build(build)
    frame = pd.read_parquet(build / "locked.parquet")
    dataset.check_label_provenance(frame, pd.read_parquet(build / "track.parquet"))
    dataset.check_outcome_interval(frame)
    return frame


def check_build(build: Path | None = None) -> Path:
    """The build final scoring would read, or an error saying why it cannot. Reads no label.

    The build must carry its `build.json`, its freeze and prospective-boundary values must
    equal the current configuration, so a table built under other values cannot be scored,
    and it must hold the locked table and the working best track.
    """
    build = build or latest_build()
    metadata = json.loads((build / "build.json").read_text())
    for key, current in (("prospective_freeze_utc", config.PROSPECTIVE_FREEZE_UTC),
                         ("prospective_boundary_utc", config.PROSPECTIVE_BOUNDARY_UTC)):
        if metadata.get(key) != current:
            raise ValueError(f"build {build.name} used {key} {metadata.get(key)!r}, configuration says {current!r}; rebuild")
    for name in ("locked.parquet", "track.parquet"):
        if not (build / name).exists():
            raise FileNotFoundError(f"build {build.name} has no {name}; rebuild with `tcri build-realtime`")
    # Scoring fills an absent feature column with missing values, so a table built before
    # a field was added would be scored without it. The schema is read, not the rows.
    present = set(pq.read_schema(build / "locked.parquet").names)
    image_times = {f"{record}_p{allowlist.IMAGE_TIME_POSITION:02d}" for record in allowlist.ADMITTED_PACKED_RECORDS}
    absent = sorted((set(allowlist.DERIVED_FIELDS) | image_times) - present)
    if absent:
        raise ValueError(f"build {build.name} lacks {absent}; rebuild with `tcri build-realtime`")
    return build
