"""Case eligibility, partition assignment, and the analysis matrix.

Eligibility follows the protocol's proposed primary population. Every rule is applied
by the evaluator, never by candidate code, and every exclusion is counted so the
population can be audited.

The rules are provisional pending tropical-cyclone scientist approval. Two are
explicitly flagged in the protocol as unfrozen and are marked here as well: the exact
initial-over-water test and the major-land-crossing test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from tcri import config

# SHIPS sets DELV to missing for intervals that cross a major land mass, so a missing
# outcome-window DELV is the documented land-crossing signal. Provisional: the protocol
# requires this to name the exact field, sign convention, threshold, and land mask.
LAND_CROSSING_FIELD = f"DELV_h{config.OUTCOME_WINDOW_H:+04d}"

# Provisional initial-over-water test. SHIPS DTL is the distance to the nearest major
# landmass; a strictly positive value at t=0 is treated as over water. An independent
# land mask has not been applied.
DISTANCE_TO_LAND_FIELD = "DTL_h+000"
MIN_DISTANCE_TO_LAND_KM = 0.0


@dataclass
class EligibilityResult:
    frame: pd.DataFrame
    counts: dict[str, int] = field(default_factory=dict)


def assign_partition(season: pd.Series) -> pd.Series:
    """Map season year to partition name, or NaN when outside every partition."""
    result = pd.Series(np.nan, index=season.index, dtype="object")
    for name, (start, end) in config.PARTITIONS.items():
        result[(season >= start) & (season <= end)] = name
    return result


def apply_eligibility(cases: pd.DataFrame) -> EligibilityResult:
    """Filter to the primary population, counting every exclusion."""
    counts: dict[str, int] = {"input_rows": len(cases)}
    frame = cases

    def drop(mask: pd.Series, label: str) -> pd.DataFrame:
        nonlocal frame
        keep = ~mask.fillna(True)
        counts[label] = int((~keep).sum())
        return frame[keep]

    frame = drop(~frame["basin"].isin(config.PRIMARY_BASINS), "excluded_basin_not_primary")
    frame = drop(
        (frame["storm_number"] >= 80) & (frame["storm_number"] <= 89),
        "excluded_training_identifier_80_89",
    )
    frame = drop(
        (frame["storm_number"] >= 90) & (frame["storm_number"] <= 99),
        "excluded_invest_identifier_90_99",
    )
    frame = drop(~frame["cycle_hour"].isin(config.SYNOPTIC_HOURS), "excluded_off_synoptic_hour")
    frame = drop(
        ~frame["bt_status_init"].isin(config.TROPICAL_STATUS),
        "excluded_not_tropical_at_init",
    )
    frame = drop(frame["bt_vmax_init"].isna(), "excluded_missing_initial_wind")
    frame = drop(frame["bt_vmax_outcome"].isna(), "excluded_missing_outcome_wind")

    if DISTANCE_TO_LAND_FIELD in frame.columns:
        frame = drop(
            frame[DISTANCE_TO_LAND_FIELD] <= MIN_DISTANCE_TO_LAND_KM,
            "excluded_initial_center_not_over_water",
        )
    if LAND_CROSSING_FIELD in frame.columns:
        frame = drop(
            frame[LAND_CROSSING_FIELD].isna(),
            "excluded_major_land_crossing_in_window",
        )

    frame = drop(frame["ri_label"].isna(), "excluded_missing_label")
    counts["eligible_rows"] = len(frame)
    return EligibilityResult(frame=frame, counts=counts)


def add_derived_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute the derived predictors the allowlist exposes."""
    parsed = frame["init_iso"].map(
        lambda value: datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    )
    return frame.assign(
        init_intensity_kt=frame["bt_vmax_init"],
        init_lat=frame["bt_lat_init"],
        init_lon=frame["bt_lon_init"],
        day_of_year=parsed.map(lambda value: value.timetuple().tm_yday),
        basin_is_al=(frame["basin"] == "AL").astype(float),
        distance_to_land_km=frame.get(DISTANCE_TO_LAND_FIELD, pd.Series(np.nan, index=frame.index)),
    )


def assert_partition_integrity(frame: pd.DataFrame) -> None:
    """The two assertions the protocol requires of the evaluator.

    No physical cyclone may appear in more than one partition, and no physical-time
    case may occur twice.
    """
    per_cyclone = frame.groupby("physical_id")["partition"].nunique()
    straddling = per_cyclone[per_cyclone > 1]
    if len(straddling):
        raise AssertionError(
            f"{len(straddling)} physical cyclones span multiple partitions: "
            f"{sorted(straddling.index)[:5]}"
        )

    duplicated = frame.duplicated(subset=["physical_id", "init_iso"]).sum()
    if duplicated:
        raise AssertionError(f"{duplicated} duplicate physical-time cases remain")
