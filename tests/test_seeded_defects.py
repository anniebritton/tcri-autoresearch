"""Fault seeding: one hand-written defect per pipeline check (Jia & Harman 2011).

This is fault seeding, not mutation testing: one defect per check shows that each
check can fire, not how adequate the checks are. The fixture is a small synthetic
best track run through the real label join, `dataset.attach_labels`. Each defect must
be caught by its own check, and the unmodified fixture must raise no alert.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tcri import cases, dataset

KT_TO_MS = 0.514444


def _status(wind: float) -> str:
    return "TD" if wind < 34 else "TS" if wind < 64 else "HU"


def best_track() -> pd.DataFrame:
    """Four synthetic cyclones, 6-hourly, winds in knots, one rapid intensifier."""
    storms = {
        "AL012010": ("2010-08-01T00:00:00Z", 12.0, -40.0, [25, 30, 35, 45, 55, 70, 85, 100, 105, 100, 90, 80, 70, 60]),
        "AL022012": ("2012-09-03T00:00:00Z", 15.0, -55.0, [30, 30, 35, 35, 40, 45, 45, 50, 50, 45, 40, 35, 30, 30]),
        "AL032014": ("2014-07-10T00:00:00Z", 22.0, -70.0, [35, 40, 50, 60, 65, 70, 80, 95, 110, 115, 110, 100, 85, 65]),
        "EP012017": ("2017-06-05T00:00:00Z", 13.0, -100.0, [30, 35, 40, 40, 45, 50, 55, 55, 60, 60, 55, 45, 35, 30]),
    }
    rows = []
    for atcf_id, (start, lat, lon, winds) in storms.items():
        t0 = datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ")
        for step, wind in enumerate(winds):
            rows.append({
                "atcf_id": atcf_id, "storm_name": atcf_id, "record_id": "",
                "init_iso": (t0 + timedelta(hours=6 * step)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "status": _status(wind), "bt_lat": lat + 0.4 * step, "bt_lon": lon - 0.6 * step,
                "bt_vmax_kt": float(wind), "bt_mslp_hpa": 1010.0 - wind / 2,
            })
    return pd.DataFrame(rows)


def case_table(track: pd.DataFrame) -> pd.DataFrame:
    """Developmental-style cases whose SHIPS header is the best-track fix at initialization."""
    raw = pd.DataFrame({
        "atcf_id": track["atcf_id"],
        "init_iso": track["init_iso"],
        "basin": track["atcf_id"].str[:2],
        "season": track["atcf_id"].str[-4:].astype(int),
        "head_lat": track["bt_lat"],
        "head_lon": -track["bt_lon"],
        "head_vmax_kt": track["bt_vmax_kt"],
        "SHRD_h+000": np.linspace(5, 30, len(track)),
        # LAT/LON rows in tenths of a degree, degrees west, as in the developmental files.
        "LAT_h+000": (track["bt_lat"] * 10).round(),
        "LON_h+000": (-track["bt_lon"] * 10).round(),
        "LAT_h-006": (track.groupby("atcf_id")["bt_lat"].shift(1) * 10).round(),
        "LON_h-006": (-track.groupby("atcf_id")["bt_lon"].shift(1) * 10).round(),
    })
    frame = dataset.attach_labels(raw, track)
    frame = frame[frame["bt_vmax_outcome"].notna()].reset_index(drop=True)
    frame["physical_id"] = frame["atcf_id"]
    frame["partition"] = cases.assign_partition(frame["season"])
    return frame


CHECKS = {
    "provenance": lambda frame, track: dataset.check_label_provenance(frame, track),
    "units": lambda frame, track: dataset.check_wind_units(frame),
    "interval": lambda frame, track: dataset.check_outcome_interval(frame),
    "time_alignment": lambda frame, track: dataset.check_time_alignment(frame, track),
    "partition_integrity": lambda frame, track: cases.assert_partition_integrity(frame),
}


def defect_adeck_intensity():
    """Operational a-deck intensity in place of best track, provenance left unchanged."""
    track = best_track()
    frame = case_table(track)
    adeck_offset = np.where(np.arange(len(frame)) % 2 == 0, 5.0, -5.0)
    frame["bt_vmax_init"] = frame["bt_vmax_init"] + adeck_offset
    frame["delta_vmax_kt"] = frame["bt_vmax_outcome"] - frame["bt_vmax_init"]
    return frame, track


def defect_meters_per_second():
    """Best-track wind supplied in m/s while the field is declared in knots."""
    track = best_track()
    track["bt_vmax_kt"] = track["bt_vmax_kt"] * KT_TO_MS
    frame = case_table(track)
    return frame, track


def defect_wrong_interval():
    """Intensity change computed over 12 h instead of 24 h."""
    track = best_track()
    frame = case_table(track)
    at = track.set_index(["atcf_id", "init_iso"])["bt_vmax_kt"]
    plus12 = (pd.to_datetime(frame["init_iso"]) + pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    later = at.reindex(pd.MultiIndex.from_arrays([frame["atcf_id"], plus12])).to_numpy()
    frame["delta_vmax_kt"] = later - frame["bt_vmax_init"]
    return frame, track


def defect_label_definition():
    """The scored label computed with a strict inequality, so a 30 kt change is not an event."""
    track = best_track()
    frame = case_table(track)
    frame["ri_label"] = (frame["delta_vmax_kt"] > 30).astype(float)
    return frame, track


def defect_slot_shift():
    """Fixed-width parsing moves the -6 h values onto the hour-0 slot; the header is untouched."""
    track = best_track()
    frame = case_table(track)
    frame["LAT_h+000"], frame["LON_h+000"] = frame["LAT_h-006"], frame["LON_h-006"]
    return frame, track


def defect_shifted_predictors():
    """Every SHIPS record attached to the initialization one 6 h step later."""
    track = best_track()
    frame = case_table(track)
    shifted = ["head_lat", "head_lon", "head_vmax_kt", "SHRD_h+000"]
    frame[shifted] = frame.groupby("atcf_id")[shifted].shift(1)
    return frame[frame["head_lat"].notna()].reset_index(drop=True), track


def defect_duplicated_cyclone():
    """One cyclone copied under a second identifier into another partition."""
    track = best_track()
    frame = case_table(track)
    copy = frame[frame["atcf_id"] == "AL032014"].copy()
    copy["atcf_id"] = copy["physical_id"] = "AL992016"
    copy["season"] = 2016
    copy["partition"] = cases.assign_partition(copy["season"])
    return pd.concat([frame, copy], ignore_index=True), track


# Defect -> (designated check, defect builder).
DEFECTS = {
    "adeck_intensity": ("provenance", defect_adeck_intensity),
    "meters_per_second": ("units", defect_meters_per_second),
    "wrong_interval": ("interval", defect_wrong_interval),
    "label_definition": ("interval", defect_label_definition),
    "shifted_record": ("time_alignment", defect_shifted_predictors),
    "slot_shift": ("time_alignment", defect_slot_shift),
    "duplicated_cyclone": ("partition_integrity", defect_duplicated_cyclone),
}


def alerts(frame: pd.DataFrame, track: pd.DataFrame) -> set[str]:
    fired = set()
    for name, check in CHECKS.items():
        try:
            check(frame, track)
        except AssertionError:
            fired.add(name)
    return fired


def test_unmodified_fixture_raises_no_alert():
    track = best_track()
    frame = case_table(track)
    assert frame["ri_label"].sum() > 0, "the fixture must contain an event"
    assert alerts(frame, track) == set()


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_each_seeded_defect_is_caught_by_its_check(defect):
    check, build = DEFECTS[defect]
    frame, track = build()
    assert check in alerts(frame, track)


def test_fixture_contains_a_case_at_exactly_the_threshold():
    """The label-definition defect is only visible if some change is exactly 30 kt."""
    frame = case_table(best_track())
    assert (frame["delta_vmax_kt"] == 30).any()


def test_duplicated_cyclone_escapes_the_identifier_checks_alone():
    """The pre-existing assertions see two physical_ids, so only the position test catches it."""
    frame, _ = defect_duplicated_cyclone()
    stripped = frame.drop(columns=["bt_lat_init", "bt_lon_init"])
    cases.assert_partition_integrity(stripped)
    with pytest.raises(AssertionError, match="two identifiers"):
        cases.assert_partition_integrity(frame)
