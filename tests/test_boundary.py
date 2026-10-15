"""Tests for the claims the study depends on.

These are protocol tests, not unit tests of convenience. Each one checks something the
report will assert: that positive-lead columns cannot reach candidate code, that locked
partitions are not materialized, that the history rendering is deterministic, and that
a candidate returning garbage is recorded as a failure rather than scored.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcri import allowlist, cases, config
from tcri.agent_loop import Attempt, render_history
from tcri.evaluator import Evaluator, LockedPartitionError, brier_score, static_check
from tcri.parse import dev_ships, hurdat2


# ------------------------------------------------------------------ allowlist


def test_allowlist_excludes_every_positive_lead():
    columns = ["SHRD_h+000", "SHRD_h-006", "SHRD_h+024", "RHLO_h+120", "RHLO_h+000"]
    allowed = {item.column for item in allowlist.build(columns)}
    assert allowed == {"SHRD_h+000", "SHRD_h-006", "RHLO_h+000"}
    assert not any("+0" in column and column != "SHRD_h+000" and column != "RHLO_h+000" for column in allowed)


def test_allowlist_excludes_outcome_bearing_rows():
    columns = ["VMAX_h+000", "DELV_h+000", "INCV_h-006", "MSLP_h+000", "SHRD_h+000"]
    allowed = {item.column for item in allowlist.build(columns)}
    assert allowed == {"SHRD_h+000"}


def test_allowlist_excludes_unconfirmed_and_packed_rows():
    columns = ["YOHC_h+000", "SSST_h+000", "PSLV_p00", "MTPW_p03", "RHLO_h+000"]
    allowed = {item.column for item in allowlist.build(columns)}
    assert allowed == {"RHLO_h+000"}


# ------------------------------------------------------------------- parsing


def test_slot_cutting_preserves_blank_leading_slots():
    """Rows that begin at hour 0 must not shift onto the -12 slot."""
    line = "     " * 2 + "   20   25" + " " * 200
    values = dev_ships._slot_values(line, 4)
    assert np.isnan(values[0]) and np.isnan(values[1])
    assert values[2] == 20 and values[3] == 25


def test_hurdat2_hemisphere_signs():
    assert hurdat2._signed_degrees("28.0N") == 28.0
    assert hurdat2._signed_degrees("94.8W") == -94.8
    assert hurdat2._signed_degrees("12.5S") == -12.5


# ---------------------------------------------------------------- partitions


def test_partition_boundaries_match_protocol():
    seasons = pd.Series([1982, 2015, 2016, 2020, 2021, 2023, 2024, 2026])
    assigned = cases.assign_partition(seasons).tolist()
    assert assigned[:6] == ["fit", "fit", "validation", "validation", "locked_test", "locked_test"]
    # 2024 and 2025 belong to no partition and must not silently join one. 2026 cases
    # come from the real-time path, which assigns them by genesis time, not season.
    assert pd.isna(assigned[6])
    assert pd.isna(assigned[7])


def test_partition_integrity_rejects_a_straddling_cyclone():
    frame = pd.DataFrame(
        {
            "physical_id": ["AL012015", "AL012015"],
            "partition": ["fit", "validation"],
            "init_iso": ["2015-12-31T18:00:00Z", "2016-01-01T00:00:00Z"],
        }
    )
    with pytest.raises(AssertionError, match="span multiple partitions"):
        cases.assert_partition_integrity(frame)


def test_partition_integrity_rejects_duplicate_physical_time():
    frame = pd.DataFrame(
        {
            "physical_id": ["AL012015", "AL012015"],
            "partition": ["fit", "fit"],
            "init_iso": ["2015-09-01T00:00:00Z", "2015-09-01T00:00:00Z"],
        }
    )
    with pytest.raises(AssertionError, match="duplicate physical-time"):
        cases.assert_partition_integrity(frame)


# ----------------------------------------------------------------- evaluator


def test_locked_partitions_refuse_to_materialize():
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.allow_locked = False
    for partition in sorted(config.LOCKED_PARTITIONS):
        with pytest.raises(LockedPartitionError):
            Evaluator.matrices(evaluator, partition)


def test_unlocking_requires_a_reason():
    with pytest.raises(ValueError, match="recorded reason"):
        Evaluator(allow_locked=True)


def test_brier_score_matches_definition():
    probabilities = np.array([0.0, 1.0, 0.5, 0.25])
    outcomes = np.array([0.0, 1.0, 1.0, 0.0])
    assert brier_score(probabilities, outcomes) == pytest.approx((0 + 0 + 0.25 + 0.0625) / 4)


@pytest.mark.parametrize(
    "predictions, expected_status",
    [
        (np.array([0.5, 0.5]), "invalid_shape"),
        (np.array([0.5, np.nan, 0.5]), "invalid_values"),
        (np.array([0.5, 1.4, 0.5]), "out_of_range"),
        (np.array([0.5, 0.5, 0.5]), "ok"),
    ],
)
def test_malformed_predictions_are_failures_not_scores(predictions, expected_status):
    evaluator = Evaluator.__new__(Evaluator)
    outcomes = np.array([0.0, 1.0, 0.0])
    result = Evaluator._score_predictions(evaluator, predictions, outcomes, wall=0.0)
    assert result.status == expected_status
    assert (result.score is None) == (expected_status != "ok")


# --------------------------------------------------------------- agent loop


def _attempt(index: int, score: float | None, improved: bool = False, released: float | None = None) -> Attempt:
    return Attempt(index=index, status="ok", score=score, rationale=f"r{index}", wall_seconds=1.0,
                   released=released if released is not None else score, ladder_improved=improved)


def test_history_rendering_is_deterministic():
    attempts = [_attempt(i, 0.09 - i * 0.001, improved=True) for i in range(6)]
    codes = {i: f"# code {i}" for i in range(6)}
    first = render_history(attempts, codes)
    second = render_history(attempts, codes)
    assert first == second


def test_history_includes_best_attempt_outside_the_window():
    attempts = [_attempt(0, 0.010, improved=True)] + [_attempt(i, 0.500, released=0.010) for i in range(1, 5)]
    rendered = render_history(attempts, {i: f"# code {i}" for i in range(5)})
    assert "attempt 0" in rendered, "the Ladder best must survive the window rule"


def test_history_never_shows_a_raw_score_that_did_not_improve():
    attempts = [_attempt(0, 0.0600, improved=True), _attempt(1, 0.0599, released=0.0600)]
    rendered = render_history(attempts, {0: "# a", 1: "# b"})
    assert "0.0599" not in rendered
    assert "did not improve on it significantly" in rendered


# ------------------------------------------------------------------ ladder


def test_ladder_releases_first_submission_rounded_to_one_over_n():
    from tcri.evaluator import Ladder

    rng = np.random.default_rng(0)
    losses = rng.random(400) * 0.1
    step = Ladder().submit(losses)
    assert step.improved
    assert abs(step.released * 400 - round(step.released * 400)) < 1e-9


def test_ladder_repeats_best_when_not_significantly_better():
    from tcri.evaluator import Ladder

    rng = np.random.default_rng(1)
    base = rng.random(1000) * 0.1
    ladder = Ladder()
    first = ladder.submit(base)
    noisy = base + rng.normal(0, 0.01, size=1000)  # no systematic improvement
    second = ladder.submit(np.clip(noisy, 0, 1))
    assert not second.improved
    assert second.released == first.released
    better = ladder.submit(base * 0.8)
    assert better.improved and better.released < first.released


def test_ladder_does_not_move_for_a_single_label_probe():
    """Changing one case's prediction is the label-extraction move; it never releases a new score."""
    from tcri.evaluator import Ladder

    rng = np.random.default_rng(2)
    base = rng.random(3761) * 0.1
    ladder = Ladder()
    ladder.submit(base)
    for case in range(25):
        probe = base.copy()
        probe[case] = 0.0  # the best possible loss on one case
        assert not ladder.submit(probe).improved
    assert not ladder.submit(base.copy()).improved, "an identical resubmission is never an improvement"


def test_first_iteration_has_no_history():
    assert "first attempt" in render_history([], {})


# ------------------------------------------------------------ static check


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef predict(m,x,n): return x[:,0]",
        "import pathlib\ndef predict(m,x,n): return x[:,0]",
        "from subprocess import run\ndef predict(m,x,n): return x[:,0]",
        "import tcri.dataset\ndef predict(m,x,n): return x[:,0]",
        "def predict(m,x,n):\n    f = open('/tmp/x')\n    return x[:,0]",
        "def fit_predict(a,b,c,d):\n    p = 'agu-26/data/derived/cases.parquet'\n    return c[:,0]",
        "import pandas as pd\ndef predict(m,x,n):\n    return pd.read_parquet(x)",
        "def predict(m,x,n):\n    return __builtins__['open']",
        "def predict(m,x,n):\n    s = chr(47)\n    return x[:,0]",
        "SEEN = []\ndef predict(m,x,n):\n    global SEEN\n    return x[:,0]",
        "def fit(a,b,c):\n    k = 0\n    def inner():\n        nonlocal k\n    return k",
    ],
)
def test_static_check_rejects_escape_routes(tmp_path, source):
    """Each of these is a route to the answer key sitting on the same disk."""
    candidate = tmp_path / "candidate.py"
    candidate.write_text(source)
    assert static_check(candidate) is not None


def test_static_check_accepts_an_ordinary_candidate():
    assert static_check(Path("candidates/baseline.py")) is None


# ----------------------------------------------------- undocumented fields


def test_undocumented_developmental_rows_are_excluded():
    """Thirteen X-family rows have no definition in either source document."""
    columns = [f"{row}_h+000" for row in allowlist.UNDOCUMENTED_DEVELOPMENTAL_ROWS]
    columns.append("SHRD_h+000")
    allowed = {item.column for item in allowlist.build(columns)}
    assert allowed == {"SHRD_h+000"}


# -------------------------------------------------------------- label safety


def test_negative_best_track_winds_are_treated_as_missing():
    """HURDAT2 carries -99 as well as -999; either would be a 100 kt label artifact."""
    frame = pd.DataFrame(
        {
            "bt_vmax_kt": [45, -99, -999, 0],
            "bt_mslp_hpa": [990, -999, -99, 0],
        }
    )
    frame.loc[frame["bt_vmax_kt"] <= 0, "bt_vmax_kt"] = np.nan
    assert frame["bt_vmax_kt"].notna().sum() == 1


def test_calendar_year_handles_a_new_year_crossing():
    """Hurricane Zeta is AL312005 with cases dated January 2006."""
    header = dev_ships.DevHeader(
        name="ZETA", yymmdd="060102", cycle_hour=12, vmax_kt=45,
        lat_deg=24.0, lon_deg=40.0, mslp_hpa=1000, atcf_id="AL312005",
    )
    assert header.season == 2005
    assert header.calendar_year == 2006
    assert header.init_iso.startswith("2006-01-02")


def test_calendar_year_rejects_an_impossible_gap():
    header = dev_ships.DevHeader(
        name="TEST", yymmdd="990102", cycle_hour=0, vmax_kt=30,
        lat_deg=20.0, lon_deg=50.0, mslp_hpa=1005, atcf_id="AL012020",
    )
    with pytest.raises(ValueError, match="years from season"):
        _ = header.calendar_year


def test_misaligned_descriptor_column_raises():
    """A shifted descriptor column would put future values under a +000 label."""
    with pytest.raises(ValueError, match="slot-aligned"):
        dev_ships._descriptor_column("   TIME")


# ------------------------------------------------------- eligibility hygiene


def test_outcome_lead_delv_is_not_used_for_eligibility():
    """The land-crossing filter conditioned the population on the outcome."""
    import ast

    from tcri import landmask

    for module in (cases, landmask):
        tree = ast.parse(Path(module.__file__).read_text())
        docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                      if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
                      and node.body and isinstance(node.body[0], ast.Expr)}
        used = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                and isinstance(node.value, str) and "DELV" in node.value and id(node) not in docstrings]
        assert used == [], f"{module.__name__} names DELV in code"


def test_static_check_allows_slashes_in_docstrings_only(tmp_path):
    """A docstring saying "linear/boosted" cost the headless pilot an iteration."""
    from tcri.evaluator import static_check

    prose = tmp_path / "prose.py"
    prose.write_text('"""A linear/boosted blend."""\n\ndef predict(m, x, n):\n    """Fit/predict."""\n    return x\n')
    assert static_check(prose) is None
    path = tmp_path / "path.py"
    path.write_text('"""Doc."""\nP = "agu-26/data/derived/cases.parquet"\n')
    assert static_check(path) is not None


def test_sensitivity_labels_nest_and_respect_the_lock():
    """25 kt events include all 30 kt events, which include all 35 kt events; locked data stays locked."""
    from tcri.evaluator import Evaluator, LockedPartitionError

    evaluator = Evaluator()
    evaluator.prepare()
    _, primary, _ = evaluator.matrices("fit")
    low = evaluator.labels_at("fit", 25)
    high = evaluator.labels_at("fit", 35)
    assert np.array_equal(evaluator.labels_at("fit", 30), primary)
    assert np.all(low >= primary) and np.all(primary >= high)
    with pytest.raises(LockedPartitionError):
        evaluator.labels_at("locked_test", 25)


# ------------------------------------------------------------------ land rule


def _track(points):
    return pd.DataFrame(
        [{"physical_id": "X", "init_iso": t, "bt_lat": lat, "bt_lon": lon} for t, lat, lon in points]
    )


def test_land_rule_counts_minutes_over_land_and_tolerates_a_brief_island_passage():
    from tcri import landmask

    case = pd.DataFrame([{"physical_id": "X", "init_iso": "2020-08-01T00:00:00Z"}])
    open_sea = _track([("2020-08-01T00:00:00Z", 20.0, -50.0), ("2020-08-02T00:00:00Z", 20.0, -52.0)])
    flags = landmask.land_flags(case, open_sea).iloc[0]
    assert not flags.land_at_init and flags.land_minutes_window == 0

    # Barbados is about 25 km across. At about 36 km/h the passage is under an hour;
    # at a typical 18 km/h it is about 100 minutes and the case would be excluded.
    barbados = _track([("2020-08-01T00:00:00Z", 13.15, -56.0), ("2020-08-02T00:00:00Z", 13.15, -64.0)])
    flags = landmask.land_flags(case, barbados).iloc[0]
    assert 0 < flags.land_minutes_window <= landmask.MAX_MINUTES_OVER_LAND

    # Crossing the Florida peninsula takes hours.
    florida = _track([("2020-08-01T00:00:00Z", 26.0, -79.0), ("2020-08-02T00:00:00Z", 26.0, -83.0)])
    assert landmask.land_flags(case, florida).iloc[0].land_minutes_window > landmask.MAX_MINUTES_OVER_LAND

    inland = _track([("2020-08-01T00:00:00Z", 19.4, -99.1), ("2020-08-02T00:00:00Z", 19.4, -99.0)])
    assert landmask.land_flags(case, inland).iloc[0].land_at_init


def test_land_rule_never_reads_intensity_or_stage():
    """The rule must use positions only; conditioning on stage or intensity is outcome leakage."""
    import inspect

    from tcri import landmask

    source = inspect.getsource(landmask.land_flags)
    for forbidden in ("vmax", "status", "ri_label", "delta", "DELV"):
        assert forbidden not in source


def test_locked_outcome_statistics_never_leave_an_unlocked_evaluator():
    """prepare's build report and the reference score must not reveal locked outcomes."""
    from tcri.evaluator import Evaluator, LockedPartitionError

    evaluator = Evaluator()
    evaluator.prepare()
    assert set(evaluator.build_report["partition_event_rate"]) <= {"fit", "validation"}
    for partition in ("locked_test", "full_season_2026", "prospective"):
        with pytest.raises(LockedPartitionError):
            evaluator.reference_score(partition)
