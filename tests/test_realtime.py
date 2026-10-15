"""Tests for the real-time 2026 data path.

The claims: real-time `lsdiag` files reduce to the same t=0 and lag columns as the
developmental record, with blank leading slots and `9999` handled; positive leads never
appear; b-decks parse to one working best-track point per time; the join is on
identifier and time; eligibility is the historical rule set; and both 2026 partitions
are locked. Every fixture is synthetic. No test reads the real 2026 labels.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcri import config, landmask, realtime
from tcri.evaluator import Evaluator, LockedPartitionError

FIXTURES = Path(__file__).parent / "fixtures" / "realtime"
LSDIAG = FIXTURES / "26091400EP1526_lsdiag.dat"
BDECK = FIXTURES / "bep152026.dat"


@pytest.fixture
def at_sea(monkeypatch):
    """The land mask payload is not in the repository; every synthetic point is at sea."""
    monkeypatch.setattr(landmask, "over_land", lambda lat, lon: np.zeros(np.shape(lat), dtype=bool))


# ------------------------------------------------------------------- lsdiag


def test_stem_gives_identifier_and_time():
    assert realtime.stem_identity("26091400EP1526_lsdiag.dat") == ("EP152026", "2026-09-14T00:00:00Z")
    assert realtime.stem_identity("26101500AL9226_ships.txt") == ("AL922026", "2026-10-15T00:00:00Z")


def test_blank_leading_slots_stay_on_their_leads():
    record = realtime.parse_lsdiag(LSDIAG)
    # CSST begins at hour 0: its lag slots are empty, not shifted values.
    assert np.isnan(record["CSST_h-012"]) and np.isnan(record["CSST_h-006"])
    assert record["CSST_h+000"] == 275
    # SHRD is 112 at t=0 and 900 from +6 h on; a one-slot shift would read 900.
    assert record["SHRD_h+000"] == 112
    # A row that does carry lags keeps them on -12 and -6.
    assert (record["NSST_h-012"], record["NSST_h-006"], record["NSST_h+000"]) == (61, 62, 63)


def test_sentinel_becomes_missing():
    record = realtime.parse_lsdiag(LSDIAG)
    assert np.isnan(record["RHLO_h+000"])
    assert np.isnan(record["RSST_h+000"])


def test_no_positive_lead_or_outcome_row_survives():
    record = realtime.parse_lsdiag(LSDIAG)
    leads = [int(key.split("_h")[1]) for key in record if "_h+" in key or "_h-" in key]
    assert max(leads) == 0
    assert not any(key.split("_h")[0] in {"DELV", "VMAX", "LAT", "LON"} for key in record)
    assert record["DTL_h+000"] == 1045


def test_header_that_disagrees_with_filename_is_rejected(tmp_path):
    renamed = tmp_path / "26091406EP1526_lsdiag.dat"
    shutil.copy(LSDIAG, renamed)
    assert realtime.parse_lsdiag(renamed) is None


# ------------------------------------------------------------------- b-decks


def test_bdeck_parses_one_best_point_per_time():
    track = realtime.parse_bdeck(BDECK)
    assert track["init_iso"].is_unique
    assert len(track) == 6  # radii duplicates collapsed, CARQ ignored
    first = track.iloc[1]
    assert first["atcf_id"] == "EP152026"
    assert first["init_iso"] == "2026-09-14T00:00:00Z"
    assert (first["bt_lat"], first["bt_lon"]) == (17.1, -117.9)
    assert first["status"] == "TD"
    assert track.iloc[0]["status"] == "DB"


# ---------------------------------------------------------------- full build


def _build(tmp_path, at_sea, extra_lsdiag: dict | None = None):
    lsdiag = {LSDIAG.name: LSDIAG, **(extra_lsdiag or {})}
    return realtime.build_cases(lsdiag, {BDECK.name: BDECK})


def test_eligibility_uses_the_historical_rules(tmp_path, at_sea):
    invest = tmp_path / "26091400EP9326_lsdiag.dat"
    invest.write_text(LSDIAG.read_text().replace("EP15 ", "EP93 ").replace("EP152026", "EP932026"))
    frame, _, counts = _build(tmp_path, at_sea, {invest.name: invest})
    assert counts["eligibility"]["excluded_invest_identifier_90_99"] == 1
    assert counts["eligible_cases"] == 1 and counts["eligible_cyclones"] == 1
    assert frame["full_season_2026"].all()
    assert frame.iloc[0]["init_intensity_kt"] == 30  # working best track, not the lsdiag header


def test_summary_carries_no_label_information(tmp_path, at_sea):
    _, _, counts = _build(tmp_path, at_sea)
    text = repr(counts).lower()
    for forbidden in ("ri_label", "event", "rate", "delta", "brier", "score", "outcome_wind_kt"):
        assert forbidden not in text


def test_prospective_flag_follows_the_freeze(tmp_path, at_sea, monkeypatch):
    frame, _, _ = _build(tmp_path, at_sea)
    assert config.PROSPECTIVE_FREEZE_UTC is None
    assert not frame["prospective"].any()

    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", "2026-09-13T00:00:00Z")
    assert _build(tmp_path, at_sea)[0]["prospective"].all()
    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", "2026-09-14T00:00:00Z")
    assert not _build(tmp_path, at_sea)[0]["prospective"].any()


# -------------------------------------------------------------------- lock


def test_both_2026_partitions_are_locked():
    assert {"full_season_2026", "prospective"} <= config.LOCKED_PARTITIONS
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.allow_locked = False
    for partition in config.REALTIME_PARTITIONS:
        with pytest.raises(LockedPartitionError):
            Evaluator.matrices(evaluator, partition)
        with pytest.raises(LockedPartitionError):
            Evaluator.labels_at(evaluator, partition, 30)


def test_label_table_has_one_reader_and_it_checks_the_unlock():
    with pytest.raises(LockedPartitionError):
        realtime.read_locked(object())


def test_stored_case_table_carries_no_outcome(tmp_path, at_sea, monkeypatch):
    frame, mapping, _ = _build(tmp_path, at_sea)
    monkeypatch.setattr(realtime, "CASE_TABLE", tmp_path / "cases.parquet")
    monkeypatch.setattr(realtime, "LABEL_TABLE", tmp_path / "labels.parquet")
    frame.drop(columns=list(realtime.OUTCOME_COLUMNS)).to_parquet(realtime.CASE_TABLE, index=False)
    frame[realtime.KEY + list(realtime.OUTCOME_COLUMNS)].to_parquet(realtime.LABEL_TABLE, index=False)
    stored = pd.read_parquet(realtime.CASE_TABLE)
    assert not set(realtime.OUTCOME_COLUMNS) & set(stored.columns)

    # With an unlock, the evaluator reads both and aligns to its fitted feature order;
    # a developmental column absent in real time arrives as missing.
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.allow_locked = True
    evaluator._features = ["SHRD_h+000", "NAGE_h+000", "init_intensity_kt"]
    features, labels, meta = Evaluator.matrices(evaluator, "full_season_2026")
    assert features.shape == (1, 3)
    assert features[0, 0] == 112 and np.isnan(features[0, 1]) and features[0, 2] == 30
    assert labels.shape == (1,) and list(meta["atcf_id"]) == ["EP152026"]
