"""Build the analysis case table from developmental SHIPS records and HURDAT2 labels.

One row is one initialization. Columns fall into three groups:

* identity: ATCF identifier, season, basin, initialization time;
* evaluator-owned fields: outcome labels, status, geometry, and land distance;
* candidate-visible predictors: allowlisted rows at non-positive leads only.

The outcome comes from HURDAT2 final best track rather than from the developmental
`VMAX` row, so that labels have a single documented source. The developmental `VMAX`
is retained under a separate prefix for the label-agreement audit.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tcri import config
from tcri.parse import dev_ships, hurdat2

CASE_TABLE = config.DERIVED_DIR / "cases.parquet"
BEST_TRACK_TABLE = config.DERIVED_DIR / "best_track.parquet"


def _parse_iso(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def build_best_track() -> pd.DataFrame:
    """Load both HURDAT2 files into one indexed best-track table."""
    records = []
    for basin, path in config.HURDAT2_FILES.items():
        for point in hurdat2.iter_points(path):
            records.append(
                {
                    "atcf_id": point.atcf_id,
                    "storm_name": point.name,
                    "init_iso": point.init_iso,
                    "record_id": point.record_id,
                    "status": point.status,
                    "bt_lat": point.lat_deg,
                    "bt_lon": point.lon_deg,
                    "bt_vmax_kt": point.vmax_kt,
                    "bt_mslp_hpa": point.mslp_hpa,
                    "hurdat2_file_basin": basin,
                }
            )
    frame = pd.DataFrame.from_records(records)
    # Any non-positive wind or pressure is a sentinel, not a measurement. Matching on
    # the exact sentinel values would leave a future variant unhandled.
    frame.loc[frame["bt_vmax_kt"] <= 0, "bt_vmax_kt"] = np.nan
    frame.loc[frame["bt_mslp_hpa"] <= 0, "bt_mslp_hpa"] = np.nan

    # Both label joins are left merges onto this key. If a future HURDAT2 revision
    # ever carried two records at one synoptic time, those merges would silently
    # multiply case rows and the physical-time dedup would then hide it by keeping one
    # arbitrarily. The key is unique today; this makes that enforced rather than lucky.
    duplicated = frame.duplicated(subset=["atcf_id", "init_iso"]).sum()
    if duplicated:
        raise AssertionError(
            f"best track has {duplicated} duplicate (atcf_id, init_iso) keys; "
            "the label merges assume this key is unique"
        )
    return frame


def build_dev_cases(limit: int | None = None) -> pd.DataFrame:
    """Parse both developmental files into a flat case table."""
    rows = []
    for basin, path in config.DEV_SHIPS_FILES.items():
        count = 0
        for case in dev_ships.iter_cases(path):
            header = case.header
            record = {
                "atcf_id": header.atcf_id,
                "dev_file_basin": basin,
                "basin": header.basin,
                "season": header.season,
                "storm_number": header.storm_number,
                "dev_name": header.name,
                "init_iso": header.init_iso,
                "cycle_hour": header.cycle_hour,
                "head_vmax_kt": header.vmax_kt,
                "head_lat": header.lat_deg,
                "head_lon": header.lon_deg,
            }
            record.update(dev_ships.reduce_case(case))
            rows.append(record)
            count += 1
            if limit and count >= limit:
                break
    frame = pd.DataFrame.from_records(rows)
    numeric = frame.select_dtypes(include=["float64"]).columns
    frame[numeric] = frame[numeric].replace(config.MISSING_SENTINEL, np.nan)
    return frame


def attach_labels(cases: pd.DataFrame, best_track: pd.DataFrame) -> pd.DataFrame:
    """Join initialization and outcome-time best-track values onto each case.

    The outcome is the change in best-track maximum wind between the initialization
    and the point `OUTCOME_WINDOW_H` hours later, matched on the same ATCF identifier.
    """
    at_init = best_track.rename(
        columns={
            "status": "bt_status_init",
            "bt_vmax_kt": "bt_vmax_init",
            "bt_mslp_hpa": "bt_mslp_init",
            "bt_lat": "bt_lat_init",
            "bt_lon": "bt_lon_init",
            "record_id": "bt_record_init",
        }
    )[
        [
            "atcf_id",
            "init_iso",
            "storm_name",
            "bt_status_init",
            "bt_vmax_init",
            "bt_mslp_init",
            "bt_lat_init",
            "bt_lon_init",
            "bt_record_init",
        ]
    ]

    outcome_times = cases["init_iso"].map(
        lambda value: (
            _parse_iso(value) + timedelta(hours=config.OUTCOME_WINDOW_H)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    cases = cases.assign(outcome_iso=outcome_times)

    at_outcome = best_track.rename(
        columns={
            "init_iso": "outcome_iso",
            "status": "bt_status_outcome",
            "bt_vmax_kt": "bt_vmax_outcome",
            "bt_lat": "bt_lat_outcome",
            "bt_lon": "bt_lon_outcome",
        }
    )[
        [
            "atcf_id",
            "outcome_iso",
            "bt_status_outcome",
            "bt_vmax_outcome",
            "bt_lat_outcome",
            "bt_lon_outcome",
        ]
    ]

    merged = cases.merge(at_init, on=["atcf_id", "init_iso"], how="left")
    merged = merged.merge(at_outcome, on=["atcf_id", "outcome_iso"], how="left")

    merged["delta_vmax_kt"] = merged["bt_vmax_outcome"] - merged["bt_vmax_init"]
    merged["ri_label"] = (merged["delta_vmax_kt"] >= config.RI_THRESHOLD_KT).astype("float")
    merged.loc[merged["delta_vmax_kt"].isna(), "ri_label"] = np.nan
    return merged


def build(limit: int | None = None) -> pd.DataFrame:
    """Build and persist the joined case table."""
    config.DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    best_track = build_best_track()
    best_track.to_parquet(BEST_TRACK_TABLE, index=False)
    cases = build_dev_cases(limit=limit)
    joined = attach_labels(cases, best_track)
    joined.to_parquet(CASE_TABLE, index=False)
    return joined


def load() -> pd.DataFrame:
    if not CASE_TABLE.exists():
        raise FileNotFoundError(f"{CASE_TABLE} not built; run `tcri build-dataset` first")
    return pd.read_parquet(CASE_TABLE)


# ------------------------------------------------------------------ data checks
#
# Each check catches one seeded pipeline defect (RESEARCHPLAN.md, "Seeded Pipeline
# Defects") and runs in Evaluator.prepare on every partition it may read. Thresholds
# were set against the fitting and validation rows, where every check passes cleanly.

# Declared provenance of the label fields: case column -> (best-track column, time column).
LABEL_PROVENANCE = {
    "bt_vmax_init": ("bt_vmax_kt", "init_iso"),
    "bt_vmax_outcome": ("bt_vmax_kt", "outcome_iso"),
}

# HURDAT2 status implies a wind range in knots.
STATUS_WIND_KT = {"TS": (34, 63), "HU": (64, 300)}
MAX_STATUS_WIND_MISMATCH = 0.01

# SHIPS header position and intensity agree with best track at the stated time on
# every fitting and validation case; a 6 h shift leaves under 1 percent agreeing.
MIN_HEADER_AGREEMENT = 0.95
HEADER_POSITION_TOLERANCE_DEG = 0.1


def check_label_provenance(cases: pd.DataFrame, best_track: pd.DataFrame) -> None:
    """Every label field must be reproducible from its declared best-track source."""
    indexed = best_track.set_index(["atcf_id", "init_iso"])
    for column, (source, time_column) in LABEL_PROVENANCE.items():
        keys = pd.MultiIndex.from_arrays([cases["atcf_id"], cases[time_column]])
        expected = indexed[source].reindex(keys).to_numpy(dtype=float)
        observed = cases[column].to_numpy(dtype=float)
        mismatched = ~((observed == expected) | (np.isnan(observed) & np.isnan(expected)))
        if mismatched.any():
            raise AssertionError(
                f"provenance: {int(mismatched.sum())} values of {column} differ from declared "
                f"source best_track.{source} at {time_column}"
            )


def check_wind_units(cases: pd.DataFrame) -> None:
    """Winds are declared in knots; a tropical storm or hurricane must have the matching range."""
    for status, (low, high) in STATUS_WIND_KT.items():
        winds = cases.loc[cases["bt_status_init"] == status, "bt_vmax_init"]
        share = float(((winds < low) | (winds > high)).mean()) if len(winds) else 0.0
        if share > MAX_STATUS_WIND_MISMATCH:
            raise AssertionError(
                f"units: {share:.1%} of {status} cases have winds outside {low}-{high} kt; "
                "the field is not in knots"
            )


def check_outcome_interval(cases: pd.DataFrame) -> None:
    """The intensity change must span exactly the protocol's outcome window."""
    span = pd.to_datetime(cases["outcome_iso"]) - pd.to_datetime(cases["init_iso"])
    hours = span.dt.total_seconds() / 3600
    if (hours != config.OUTCOME_WINDOW_H).any():
        raise AssertionError(
            f"interval: outcome times span {sorted(hours.unique())[:5]} h, not {config.OUTCOME_WINDOW_H}"
        )
    expected = cases["bt_vmax_outcome"] - cases["bt_vmax_init"]
    if not np.allclose(cases["delta_vmax_kt"], expected, equal_nan=True):
        raise AssertionError("interval: delta_vmax_kt is not the change from initialization to outcome time")


def check_time_alignment(cases: pd.DataFrame) -> None:
    """The SHIPS record's own header must describe the storm at the stated initialization."""
    if cases.empty:
        return
    lat_ok = (cases["head_lat"] - cases["bt_lat_init"]).abs() <= HEADER_POSITION_TOLERANCE_DEG
    # SHIPS longitude is degrees west; best track is signed east.
    lon_gap = ((-cases["head_lon"] - cases["bt_lon_init"] + 180) % 360 - 180).abs()
    agree = lat_ok & (lon_gap <= HEADER_POSITION_TOLERANCE_DEG) & (cases["head_vmax_kt"] == cases["bt_vmax_init"])
    if agree.mean() < MIN_HEADER_AGREEMENT:
        raise AssertionError(
            f"time alignment: only {agree.mean():.1%} of SHIPS headers match best track at init_iso"
        )
