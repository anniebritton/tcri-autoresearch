"""Constrained null labels: the properties the null-label control depends on.

All data here are synthetic. Locked null labels are generated only by an evaluator in
the unlocked state, and only on synthetic rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcri import nulls
from tcri.evaluator import Evaluator, LockedPartitionError

SEASONS = {"fit": (1990, 2010), "validation": (2016, 2020), "locked_test": (2021, 2023)}


def synthetic_cases(seed: int = 1, cyclones_per_partition: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for partition, (first, last) in SEASONS.items():
        for k in range(cyclones_per_partition):
            basin = "AL" if k % 2 else "EP"
            season = int(rng.integers(first, last + 1))
            length = int(rng.integers(3, 30))
            onset = int(rng.integers(0, length)) if rng.random() < 0.4 else None
            winds = rng.choice([25, 40, 70])
            for step in range(length):
                event = onset is not None and onset <= step < onset + 3
                rows.append({
                    "physical_id": f"{basin}{k:02d}{season}", "partition": partition, "basin": basin,
                    "season": season, "init_iso": f"{season}-08-01T00:00:00Z+{step:03d}",
                    "bt_vmax_init": float(winds), "ri_label": float(event),
                })
    return pd.DataFrame(rows).sample(frac=1, random_state=seed)


def _null(frame: pd.DataFrame, partition: str, replicate: int) -> pd.Series:
    rows = frame[frame["partition"] == partition]
    return nulls.generate(rows, replicate)


def test_per_basin_event_counts_are_preserved():
    """The base-rate reference is per basin, so each basin keeps its observed event count."""
    frame = synthetic_cases()
    for partition in ("fit", "validation"):
        rows = frame[frame["partition"] == partition].copy()
        rows["null"] = nulls.generate(rows, replicate=3)
        basin_of = nulls.cyclone_table(rows).set_index("physical_id")["basin"]
        by = rows.groupby(rows["physical_id"].map(basin_of))
        assert (by["null"].sum() == by["ri_label"].sum()).all()
        assert (by["null"].size() == by["ri_label"].size()).all()


def test_labels_never_move_between_basins():
    """If every Atlantic cyclone has no events, every Atlantic null label is 0, whatever the eastern Pacific holds."""
    frame = synthetic_cases()
    rows = frame[frame["partition"] == "fit"].copy()
    basin_of = nulls.cyclone_table(rows).set_index("physical_id")["basin"]
    first_basin = rows["physical_id"].map(basin_of)
    rows.loc[first_basin == "AL", "ri_label"] = 0.0
    rows.loc[first_basin == "EP", "ri_label"] = 1.0
    null = nulls.generate(rows, replicate=4)
    assert (null[first_basin == "AL"] == 0.0).all()
    assert (null[first_basin == "EP"] == 1.0).all()


def test_a_basin_with_one_cyclone_is_refused():
    """A single cyclone has no donor, so its real labels would pass through as null labels."""
    frame = synthetic_cases()
    rows = frame[frame["partition"] == "fit"]
    basin_of = nulls.cyclone_table(rows).set_index("physical_id")["basin"]
    keep_al = basin_of[basin_of == "AL"].index[:1]
    rows = rows[(rows["physical_id"].map(basin_of) == "EP") | rows["physical_id"].isin(keep_al)]
    with pytest.raises(ValueError, match="one AL cyclone"):
        nulls.generate(rows, replicate=0)


def test_equal_length_cyclones_receive_whole_donor_sequences():
    """With one length per basin, every null sequence is some donor's whole sequence."""
    frame = synthetic_cases(seed=5, cyclones_per_partition=200)
    frame = frame[frame.groupby("physical_id")["init_iso"].transform("size") == 12]
    frame = frame[frame["partition"] == "fit"]
    frame = frame.assign(null=nulls.generate(frame, replicate=0))
    ordered = frame.sort_values(["physical_id", "init_iso"])
    real = {tuple(g) for _, g in ordered.groupby("physical_id")["ri_label"]}
    for _, sequence in ordered.groupby("physical_id")["null"]:
        assert tuple(sequence) in real


def test_null_labels_are_deterministic_per_seed_and_differ_across_seeds():
    frame = synthetic_cases()
    first = _null(frame, "fit", 0)
    assert first.equals(_null(frame, "fit", 0))
    assert not first.equals(_null(frame, "fit", 1))


def test_null_labels_never_depend_on_locked_rows():
    frame = synthetic_cases()
    altered = frame.copy()
    locked = altered["partition"] == "locked_test"
    altered.loc[locked, "ri_label"] = 1.0
    altered.loc[locked, "bt_vmax_init"] = 150.0
    assert _null(frame, "fit", 2).equals(_null(altered, "fit", 2))
    assert _null(frame, "validation", 2).equals(_null(altered, "validation", 2))


def test_null_breaks_cyclone_level_signal():
    """A feature that marks real event cyclones must not mark null event cyclones.

    Labels are exchanged within basin only, and basin is the one attribute the
    reference conditions on, so a cyclone's own event status does not travel with its
    label sequence.
    """
    frame = synthetic_cases(seed=5, cyclones_per_partition=200)
    rows = frame[frame["partition"] == "fit"].copy()
    rows["null"] = nulls.generate(rows, replicate=0)
    by_cyclone = rows.groupby("physical_id").agg(real=("ri_label", "max"), null=("null", "max"))
    marker = by_cyclone["real"]  # a perfect cyclone-level predictor of real events
    assert np.corrcoef(marker, by_cyclone["real"])[0, 1] == pytest.approx(1.0)
    assert abs(np.corrcoef(marker, by_cyclone["null"])[0, 1]) < 0.25


def test_null_and_real_records_never_share_a_log(tmp_path):
    log = tmp_path / "attempts.jsonl"
    log.write_text('{"index": 0, "score": 0.07}\n')
    nulls.assert_log_matches(log, None)
    with pytest.raises(RuntimeError, match="different label set"):
        nulls.assert_log_matches(log, 3)
    log.write_text('{"index": 0, "null_replicate": 3}\n')
    nulls.assert_log_matches(log, 3)
    with pytest.raises(RuntimeError):
        nulls.assert_log_matches(log, None)


def _evaluator(frame: pd.DataFrame, unlocked: bool) -> Evaluator:
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.null_replicate, evaluator.locked_reads = None, 0
    evaluator.allow_locked, evaluator.null_replicate = unlocked, 4
    evaluator._frame, evaluator._features = frame.reset_index(drop=True), []
    evaluator._apply_null_labels()
    return evaluator


def test_evaluator_blanks_locked_labels_unless_unlocked():
    frame = synthetic_cases()
    locked_view = _evaluator(frame, unlocked=False)
    assert locked_view.frame.loc[locked_view.frame["partition"] == "locked_test", "ri_label"].isna().all()
    with pytest.raises(LockedPartitionError):
        locked_view.matrices("locked_test")
    with pytest.raises(ValueError, match="null labels"):
        locked_view.labels_at("validation", 25)

    unlocked = _evaluator(frame, unlocked=True)
    locked = unlocked.frame[unlocked.frame["partition"] == "locked_test"]
    real = frame[frame["partition"] == "locked_test"]
    assert locked["ri_label"].sum() == real["ri_label"].sum()
    # The same frozen procedure, so the open partitions match the locked evaluator's.
    open_rows = unlocked.frame["partition"] != "locked_test"
    assert unlocked.frame.loc[open_rows, "ri_label"].equals(locked_view.frame.loc[open_rows, "ri_label"])


def test_null_replicate_index_is_bounded():
    with pytest.raises(ValueError):
        Evaluator(null_replicate=nulls.NULL_REPLICATES)
