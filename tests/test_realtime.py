"""Tests for the real-time 2026 data path.

The claims: real-time `lsdiag` files reduce to the same t=0 and lag columns as the
developmental record, with blank leading slots and `9999` handled; positive leads never
appear; b-decks parse to one working best-track point per time; the join is on
identifier and time; eligibility is the historical rule set; and both 2026 partitions
are locked. Every fixture is synthetic. No test reads the real 2026 labels.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcri import capture, config, landmask, realtime
from tcri.parse import dev_ships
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
    # Lag slots are not candidate-visible, but the parse must still keep each
    # value on its lead, so alignment is checked on the reduced case before the allowlist.
    record = dev_ships.reduce_case(next(dev_ships.iter_cases(LSDIAG)))
    # CSST begins at hour 0: its lag slots are empty, not shifted values.
    assert np.isnan(record["CSST_h-012"]) and np.isnan(record["CSST_h-006"])
    assert record["CSST_h+000"] == 275
    # SHRD is 112 at t=0 and 900 from +6 h on; a one-slot shift would read 900.
    assert record["SHRD_h+000"] == 112
    # A row that does carry lags keeps them on -12 and -6.
    assert (record["NSST_h-012"], record["NSST_h-006"], record["NSST_h+000"]) == (61, 62, 63)


def test_lag_slots_are_not_kept_for_2026_cases():
    record = realtime.parse_lsdiag(LSDIAG)
    assert not any(key.endswith(("_h-006", "_h-012")) for key in record)
    assert record["SHRD_h+000"] == 112


def test_sentinel_becomes_missing():
    record = realtime.parse_lsdiag(LSDIAG)
    assert np.isnan(record["RHLO_h+000"])
    assert "RSST_h+000" not in record  # always missing in 2026 files, so excluded


def test_no_positive_lead_or_outcome_row_survives():
    record = realtime.parse_lsdiag(LSDIAG)
    leads = [int(key.split("_h")[1]) for key in record if "_h+" in key or "_h-" in key]
    assert max(leads) == 0
    assert not any(key.split("_h")[0] in {"DELV", "VMAX", "LAT", "LON"} for key in record)
    assert record["DTL_h+000"] == 1045


def test_realtime_infrared_record_keeps_admitted_positions_and_the_image_time():
    record = realtime.parse_lsdiag(LSDIAG)
    assert (record["IRM1_p01"], record["IRM1_p02"], record["IRM1_p17"]) == (-130, 3, 114)
    assert "IRM1_p18" not in record
    assert not any(key.startswith(("IR00", "IRXX", "PC")) for key in record)


def test_a_build_without_the_current_fields_is_refused(tmp_path, at_sea):
    """Scoring fills an absent feature with missing values, so an older table must be rebuilt."""
    build = Path(realtime.build(root=_capture_root(tmp_path), out=tmp_path / "builds")["build"])
    realtime.check_build(build)
    table = pd.read_parquet(build / "locked.parquet").drop(columns=["intensity_12h_before_kt"])
    table.to_parquet(build / "locked.parquet", index=False)
    with pytest.raises(ValueError, match="intensity_12h_before_kt"):
        realtime.check_build(build)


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


def _variant(directory: Path, atcf: str, yymmdd: str, hour: str) -> Path:
    """The fixture re-stamped with another identifier and time, header and filename agreeing."""
    text = LSDIAG.read_text().replace("EP15 260914 00", f"{atcf[:4]} {yymmdd} {hour}").replace("EP152026", atcf)
    path = directory / f"{yymmdd}{hour}{atcf[:4]}26_lsdiag.dat"
    path.write_text(text)
    return path


def _build(tmp_path, extra: list[Path] | None = None):
    lsdiag = {path.name: path for path in [LSDIAG, *(extra or [])]}
    return realtime.build_cases(lsdiag, {BDECK.name: BDECK})


def test_eligibility_uses_the_historical_rules(tmp_path, at_sea):
    extra = [
        _variant(tmp_path, "EP932026", "260914", "00"),  # invest identifier
        _variant(tmp_path, "EP812026", "260914", "00"),  # training identifier
        _variant(tmp_path, "CP012026", "260914", "00"),  # central-Pacific identifier
        _variant(tmp_path, "EP152026", "260913", "18"),  # disturbance stage at t=0
        _variant(tmp_path, "EP152026", "260914", "06"),  # no b-deck fix at t+24 h
        _variant(tmp_path, "EP152026", "261130", "00"),  # after the last eligible initialization
    ]
    frame, _, counts = _build(tmp_path, extra)
    eligibility = counts["eligibility"]
    assert eligibility["excluded_invest_identifier_90_99"] == 1
    assert eligibility["excluded_training_identifier_80_89"] == 1
    assert eligibility["excluded_basin_not_primary"] == 1
    assert eligibility["excluded_not_tropical_at_init"] == 1
    assert eligibility["excluded_missing_outcome_wind"] == 1
    assert eligibility["excluded_after_last_eligible_initialization"] == 1
    assert list(frame["init_iso"]) == ["2026-09-14T00:00:00Z"]
    assert frame.iloc[0]["init_intensity_kt"] == 30  # working best track, not the lsdiag header


def test_summary_holds_only_counts_of_files_records_cases_and_cyclones(tmp_path, at_sea):
    _, _, counts = _build(tmp_path)
    assert set(counts) == {
        "lsdiag_files", "lsdiag_records_parsed", "lsdiag_files_rejected_head_mismatch", "bdeck_files",
        "bdeck_points", "identity", "dedup", "eligibility", "eligible_cases", "eligible_cyclones",
        "eligible_cases_by_basin", "eligible_cyclones_by_basin", "prospective_freeze_utc", "prospective_boundary_utc",
        "last_eligible_init_utc", "prospective_cases", "prospective_cyclones",
    }
    assert all(key.startswith("excluded_") or key in {"input_rows", "eligible_rows", "land_rule"}
               for key in counts["eligibility"])


# ------------------------------------------------------- prospective by cyclone


def test_cyclone_formed_before_the_boundary_is_not_prospective(tmp_path, at_sea, monkeypatch):
    # The fixture's first fix (disturbance stage) is 2026-09-13 18 UTC; its case is
    # initialized 2026-09-14 00 UTC. A per-case rule would call that case prospective.
    monkeypatch.setattr(config, "PROSPECTIVE_BOUNDARY_UTC", "2026-09-13T21:00:00Z")
    frame, _, counts = _build(tmp_path)
    assert frame.iloc[0]["genesis_utc"] == "2026-09-13T18:00:00Z"
    assert not frame["prospective"].any()

    monkeypatch.setattr(config, "PROSPECTIVE_BOUNDARY_UTC", "2026-09-13T12:00:00Z")
    assert _build(tmp_path)[0]["prospective"].all()

    monkeypatch.setattr(config, "PROSPECTIVE_BOUNDARY_UTC", None)
    assert not _build(tmp_path)[0]["prospective"].any()


def test_the_prospective_boundary_is_the_agent_models_training_cutoff():
    """The boundary follows the agent model; the protocol freeze does not move it."""
    assert config.AGENT_MODEL == "claude-opus-5-5"
    assert config.PROSPECTIVE_BOUNDARY_UTC == "2026-07-01T00:00:00Z"


def test_invest_fixes_sharing_the_genesis_number_move_genesis_earlier():
    track = pd.DataFrame({
        "atcf_id": ["EP152026", "EP152026", "EP932026"],
        "physical_id": ["EP152026", "EP152026", "EP932026"],
        "init_iso": ["2026-09-14T00:00:00Z", "2026-09-14T06:00:00Z", "2026-09-12T00:00:00Z"],
        "genesis_num": ["023", "", "023"],
    })
    assert realtime.genesis_times(track)["EP152026"] == "2026-09-12T00:00:00Z"


def test_a_cyclone_split_across_the_boundary_is_refused():
    frame = pd.DataFrame({"physical_id": ["X", "X"], "prospective": [False, True]})
    with pytest.raises(AssertionError, match="split across the prospective boundary"):
        realtime.assert_one_partition_per_cyclone(frame)


# ---------------------------------------------------------------- the stored build


def _capture_root(tmp_path) -> Path:
    files = {"lsdiag": {LSDIAG.name: LSDIAG.read_bytes()}, "btk": {BDECK.name: BDECK.read_bytes()}}

    def fetcher(url):
        source, name = url.rsplit("/", 2)[1:]
        if name == "":
            listing = "".join(f'<a href="{n}">{n}</a>' for n in files[source]).encode()
            return capture.Fetched(url, capture.utc_now(), 200, {}, listing)
        return capture.Fetched(url, capture.utc_now(), 200, {}, files[source][name])

    root = tmp_path / "capture"
    sources = {key: config.CAPTURE_SOURCES[key] for key in files}
    assert capture.run(root, fetcher=fetcher, sources=sources, base_url="https://x.invalid/")["ok"]
    return root


def test_unlocked_index_cannot_reconstruct_a_label(tmp_path, at_sea):
    summary = realtime.build(root=_capture_root(tmp_path), out=tmp_path / "builds")
    build = Path(summary["build"])
    index = pd.read_parquet(build / "index.parquet")
    assert list(index.columns) == list(realtime.INDEX_COLUMNS)
    numeric = [c for c in index.columns if pd.api.types.is_float_dtype(index[c])]
    assert numeric == []  # no wind, pressure, position, or predictor of any kind
    locked = pd.read_parquet(build / "locked.parquet")
    assert {"init_intensity_kt", "bt_vmax_init", "head_vmax_kt", "ri_label"} <= set(locked.columns)


def test_build_records_its_inputs_and_never_overwrites(tmp_path, at_sea, monkeypatch):
    root = _capture_root(tmp_path)
    summary = realtime.build(root=root, out=tmp_path / "builds")
    metadata = json.loads((Path(summary["build"]) / "build.json").read_text())
    assert metadata["prospective_freeze_utc"] == config.PROSPECTIVE_FREEZE_UTC and metadata["as_of"] is None
    assert metadata["last_eligible_init_utc"] == "2026-11-29T18:00:00Z"
    sha = hashlib.sha256(BDECK.read_bytes()).hexdigest()
    assert metadata["inputs"][f"btk/{BDECK.name}"] == sha

    monkeypatch.setattr(realtime, "utc_now", lambda: metadata["built_utc"])
    with pytest.raises(FileExistsError):
        realtime.build(root=root, out=tmp_path / "builds")


# -------------------------------------------------------------------- lock


def test_both_2026_partitions_are_locked():
    assert {"full_season_2026", "prospective"} <= config.LOCKED_PARTITIONS
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.null_replicate, evaluator.locked_reads = None, 0
    evaluator.allow_locked = False
    for partition in config.REALTIME_PARTITIONS:
        with pytest.raises(LockedPartitionError):
            Evaluator.matrices(evaluator, partition)
        with pytest.raises(LockedPartitionError):
            Evaluator.labels_at(evaluator, partition, 30)


def test_locked_table_has_one_reader_and_it_checks_the_flag(tmp_path):
    with pytest.raises(LockedPartitionError):
        realtime.read_locked(object(), tmp_path)


def test_unlocked_read_aligns_features_and_checks_the_freeze(tmp_path, at_sea, monkeypatch):
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.null_replicate, evaluator.locked_reads = None, 0
    evaluator.allow_locked = True
    evaluator._features = ["SHRD_h+000", "NAGE_h+000", "init_intensity_kt"]

    # No 2026 read of any kind before the freeze, or before 2 December.
    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", None)
    for partition in ("full_season_2026", "prospective"):
        with pytest.raises(LockedPartitionError, match="PROSPECTIVE_FREEZE_UTC"):
            Evaluator.matrices(evaluator, partition)
    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", "2026-01-01T00:00:00Z")
    # A date still to come, so this holds on any date and never reaches the real 2026 build.
    monkeypatch.setattr(config, "EARLIEST_2026_SCORING_UTC", "2999-01-01T00:00:00Z")
    with pytest.raises(LockedPartitionError, match="before"):
        Evaluator.matrices(evaluator, "full_season_2026")
    monkeypatch.setattr(config, "EARLIEST_2026_SCORING_UTC", "2000-01-01T00:00:00Z")

    out = tmp_path / "builds"
    realtime.build(root=_capture_root(tmp_path), out=out)
    monkeypatch.setattr(realtime, "BUILD_ROOT", out)
    features, labels, meta = Evaluator.matrices(evaluator, "full_season_2026")
    # A developmental column absent in real time arrives as missing, in fitted order.
    assert features.shape == (1, 3)
    assert features[0, 0] == 112 and np.isnan(features[0, 1]) and features[0, 2] == 30
    assert labels.shape == (1,) and list(meta["atcf_id"]) == ["EP152026"]

    # A build made under one freeze or boundary cannot be read under another.
    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", "2026-11-01T00:00:00Z")
    with pytest.raises(ValueError, match="rebuild"):
        Evaluator.matrices(evaluator, "prospective")
    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", "2026-01-01T00:00:00Z")
    monkeypatch.setattr(config, "PROSPECTIVE_BOUNDARY_UTC", "2026-08-01T00:00:00Z")
    with pytest.raises(ValueError, match="rebuild"):
        Evaluator.matrices(evaluator, "prospective")


# ------------------------------------------------------- seeded-defect checks


def _positions(shift_deg: float) -> pd.DataFrame:
    """Ten cases whose real-time hour-0 position (tenths, degrees west) sits `shift_deg` from best track."""
    lat = np.linspace(12.0, 21.0, 10)
    lon = np.linspace(-100.0, -110.0, 10)
    return pd.DataFrame({"TLAT_h+000": np.round((lat + shift_deg) * 10), "TLON_h+000": np.round(-lon * 10),
                         "bt_lat_init": lat, "bt_lon_init": lon})


def test_realtime_alignment_check_catches_a_record_joined_to_the_wrong_time():
    realtime.check_alignment(_positions(0.3))  # an operational position revision passes
    with pytest.raises(AssertionError, match="time alignment"):
        realtime.check_alignment(_positions(1.0))  # about one 6 h step of motion


def test_label_free_checks_run_at_build_time(tmp_path, at_sea, monkeypatch):
    from tcri import dataset

    def wrong_units(frame):
        raise AssertionError("units: seeded")

    monkeypatch.setattr(dataset, "check_wind_units", wrong_units)
    with pytest.raises(AssertionError, match="units: seeded"):
        _build(tmp_path)


def test_label_provenance_is_checked_on_every_locked_read(tmp_path, at_sea, monkeypatch):
    out = tmp_path / "builds"
    build = Path(realtime.build(root=_capture_root(tmp_path), out=out)["build"])
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.null_replicate, evaluator.locked_reads = None, 0
    evaluator.allow_locked = True
    assert len(realtime.read_locked(evaluator, build)) == 1
    locked = pd.read_parquet(build / "locked.parquet")
    locked["bt_vmax_outcome"] += 5  # a label no longer reproducible from the working best track
    locked.to_parquet(build / "locked.parquet", index=False)
    with pytest.raises(AssertionError, match="provenance"):
        realtime.read_locked(evaluator, build)


def test_full_season_2026_scores_through_final_scoring(tmp_path, at_sea, monkeypatch):
    """The 2026 partitions are reachable from score-final and scored there."""
    from test_final_scoring import MEAN_CANDIDATE, SyntheticEvaluator

    from tcri import final_scoring

    # The plan forbids any 2026 score before the freeze and before 2 December, so this
    # synthetic run sets a freeze and moves the earliest scoring time into the past.
    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", "2026-01-01T00:00:00Z")
    monkeypatch.setattr(config, "EARLIEST_2026_SCORING_UTC", "2000-01-01T00:00:00Z")
    out = tmp_path / "builds"
    realtime.build(root=_capture_root(tmp_path), out=out)
    monkeypatch.setattr(realtime, "BUILD_ROOT", out)
    monkeypatch.setattr(final_scoring, "ISOLATION", "process")
    monkeypatch.setenv(config.UNLOCK_ENV_VAR, "test: synthetic data only")
    evaluator = SyntheticEvaluator(allow_locked=True, unlock_reason="test")
    evaluator.prepare()
    record = final_scoring.score_final(evaluator, {"baseline": MEAN_CANDIDATE, "copy": MEAN_CANDIDATE},
                                       "full_season_2026", n_resamples=10)
    assert record["failures"] == {} and record["partition"] == "full_season_2026"
    assert [r["event"] for r in final_scoring.read_jsonl(final_scoring.ledger_path())][-1] == "final_scoring_completed"
    # Floors are in the locked output, and the full season is descriptive whatever its counts.
    floors = record["prospective_floors"]
    assert floors["descriptive_only"] and "not prospective" in floors["reason"]
    assert set(floors["floors"]) == {"min_events_declared", "min_events_simulated", "min_cyclones"}
    claim = record["results"]["30kt"]["copy"]["skill_claim_vs_reference"]
    assert claim["satisfied"] is False and claim["descriptive_only"] is True
    # One season: every jackknife is null with a reason, never NaN.
    for threshold in record["results"].values():
        for entry in threshold.values():
            for key in ("jackknife_vs_reference", "jackknife_vs_baseline"):
                if key in entry:
                    json.dumps(entry[key], allow_nan=False)
                    assert entry[key]["jackknife_se"] is None and entry[key]["reason"]



@pytest.mark.parametrize("partition", ["full_season_2026", "prospective"])
def test_no_2026_scoring_before_the_freeze_or_before_december_2(partition, monkeypatch):
    """The plan forbids any 2026 score before the freeze and before 2 December 2026."""
    from tcri import final_scoring
    from tcri.evaluator import Evaluator

    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", None)
    with pytest.raises(ValueError, match="PROSPECTIVE_FREEZE_UTC"):
        final_scoring.check_ready(Evaluator, partition)
    monkeypatch.setattr(config, "PROSPECTIVE_FREEZE_UTC", "2026-11-01T00:00:00Z")
    monkeypatch.setattr(config, "EARLIEST_2026_SCORING_UTC", "2999-01-01T00:00:00Z")
    with pytest.raises(ValueError, match="before"):
        final_scoring.check_ready(Evaluator, partition)
