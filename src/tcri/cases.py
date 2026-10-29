"""Case eligibility, partition assignment, and the analysis matrix.

Eligibility follows the protocol's proposed primary population. Every rule is applied
by the evaluator, never by candidate code, and every exclusion is counted so the
population can be audited.

The rules are provisional pending review before the freeze. The land rule
is the position-only rule decided 2026-10-15; the land mask itself awaits that review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from tcri import allowlist, config, landmask

# DELV at the outcome lead was previously used as a land-crossing filter, on the
# reading that SHIPS sets it missing for intervals crossing major land. Measurement
# showed that reading is wrong and the filter was harmful:
#
# * DELV_h+024 correlates 0.9999 with the labelled intensity change. It is the
#   outcome, so its observability is not independent of the outcome.
# * Of 3,268 cases it removed, 1,476 were more than 500 km from land at t=0 and
#   cannot be land crossings. The dominant cause is the system reaching a remnant-low
#   or extratropical stage by +24 h, which HURDAT2 records and SHIPS does not.
# * The removed cases had a 0.31 percent event rate against 7.58 percent for those
#   kept, and the removal rate differed by partition: 10.4 percent of fitting, 18.2
#   of validation, 18.7 of the locked test, rising with season as HURDAT2 practice
#   changed.
#
# That last point is disqualifying. The study's headline quantity is the
# validation-to-locked-test gap, and this filter varied across exactly that boundary
# while conditioning on the future. It manufactured part of the event-rate spread it
# would then have been asked to explain. The filter is removed.
#
# The land rule now in force is position-only; see tcri.landmask. It excludes a case
# whose best-track center is over land at t=0, or over land for more than one hour
# of the outcome window, against Natural Earth 1:10m land. It never looks at the
# system's stage or intensity inside the window.

# The SHIPS DTL field is no longer an eligibility test. No source supports DTL > 0 as
# an over-water test, and DTL measures distance to major land only. It remains a
# candidate-visible predictor at t=0.
DISTANCE_TO_LAND_FIELD = "DTL_h+000"


@dataclass
class EligibilityResult:
    frame: pd.DataFrame
    counts: dict[str, object] = field(default_factory=dict)


def assign_partition(season: pd.Series) -> pd.Series:
    """Map season year to partition name, or NaN when outside every partition."""
    result = pd.Series(np.nan, index=season.index, dtype="object")
    for name, (start, end) in config.PARTITIONS.items():
        result[(season >= start) & (season <= end)] = name
    return result


def apply_eligibility(cases: pd.DataFrame) -> EligibilityResult:
    """Filter to the primary population, counting every exclusion."""
    counts: dict[str, object] = {"input_rows": len(cases)}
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

    frame = drop(frame["ri_label"].isna(), "excluded_missing_label")

    if "land_at_init" in frame.columns:
        frame = drop(frame["land_at_init"].astype("boolean"), "excluded_initial_center_over_land")
        frame = drop(
            frame["land_minutes_window"] > landmask.MAX_MINUTES_OVER_LAND,
            "excluded_over_land_more_than_one_hour_in_window",
        )
        counts["land_rule"] = "position-only, Natural Earth 1:10m v5.1.1, 1 h tolerance"
    else:
        counts["land_rule"] = "not applied: no land flags on the case table"
    counts["eligible_rows"] = len(frame)
    return EligibilityResult(frame=frame, counts=counts)


def withhold_unverified_images(frame: pd.DataFrame) -> pd.DataFrame:
    """Set an admitted infrared record to missing unless its image precedes initialization.

    The admitted `IRM1` and `IRM3` positions are exposed only where the record's image
    time (position 1, hhmm relative to the case) is present and at or before t=0.
    """
    frame = frame.copy()
    for record in allowlist.ADMITTED_PACKED_RECORDS:
        time_column = f"{record}_p{allowlist.IMAGE_TIME_POSITION:02d}"
        columns = [c for c in allowlist.admitted_packed_columns(record) if c in frame.columns]
        if not columns:
            continue
        image_time = frame[time_column] if time_column in frame.columns else pd.Series(np.nan, index=frame.index)
        verified = image_time.notna() & (image_time <= 0)
        frame.loc[~verified, columns] = np.nan
    return frame


def add_derived_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute the derived predictors the allowlist exposes."""
    frame = withhold_unverified_images(frame)
    parsed = frame["init_iso"].map(
        lambda value: datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    )
    return frame.assign(
        init_intensity_kt=frame["bt_vmax_init"],
        intensity_6h_before_kt=frame["bt_vmax_m06"],
        intensity_12h_before_kt=frame["bt_vmax_m12"],
        init_lat=frame["bt_lat_init"],
        init_lon=frame["bt_lon_init"],
        day_of_year=parsed.map(lambda value: value.timetuple().tm_yday),
        basin_is_al=(frame["basin"] == "AL").astype(float),
        distance_to_land_km=frame.get(DISTANCE_TO_LAND_FIELD, pd.Series(np.nan, index=frame.index)),
    )


def assert_partition_integrity(frame: pd.DataFrame) -> None:
    """The partition assertions the protocol requires of the evaluator.

    No physical cyclone may appear in more than one partition, no physical-time case
    may occur twice, and no cyclone may appear under two physical identifiers.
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

    # One cyclone carried under two identifiers has two physical_ids, so the checks
    # above cannot see it. Two distinct cyclones never share a best-track center at
    # one synoptic time.
    if {"bt_lat_init", "bt_lon_init"} <= set(frame.columns):
        located = frame.assign(lat=frame["bt_lat_init"].round(1), lon=frame["bt_lon_init"].round(1))
        shared = located.groupby(["init_iso", "lat", "lon"])["physical_id"].nunique()
        if (shared > 1).any():
            raise AssertionError(
                f"{int((shared > 1).sum())} best-track fixes are shared by distinct physical_ids; "
                "one cyclone is duplicated under two identifiers"
            )
