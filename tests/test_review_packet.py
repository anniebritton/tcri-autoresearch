"""The identity review packet lists every flagged pair and carries no outcome information."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from tcri import identity

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "identity_review_packet.py"
spec = importlib.util.spec_from_file_location("identity_review_packet", SCRIPT)
packet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packet)

FORBIDDEN = ("ri_label", "delta_vmax_kt", "bt_vmax_outcome", "bt_status_outcome", "outcome_iso",
             "bt_vmax_kt", "bt_vmax_init", "brier", "event rate", "event_rate")
WIND_BAND_CODE = re.compile(r"\b(TD|TS|HU)\b")
STATUS_CYCLE = ("TD", "TS", "HU", "TS", "EX", "SS", "LO", "TD")
TIMES = [f"2010-09-0{day}T{hour:02d}:00:00Z" for day in (1, 2) for hour in (0, 6, 12, 18)]


def _track(atcf, name, start_lat, start_lon, wind_base):
    # Winds are distinctive numbers so any leak into the output is findable.
    return pd.DataFrame({
        "atcf_id": atcf, "storm_name": name, "init_iso": TIMES, "status": list(STATUS_CYCLE),
        "bt_lat": [start_lat + 0.5 * i for i in range(len(TIMES))],
        "bt_lon": [start_lon - 0.5 * i for i in range(len(TIMES))],
        "bt_vmax_kt": [wind_base + 7 * i for i in range(len(TIMES))],
    })


def _duplicated():
    """Three groups, one per branch of the rule, with land flags supplied."""
    rows = []
    for init, labels, counts, values in (
        ("2010-09-01T00:00:00Z", (np.nan, 1.0), (2, 2), (5.0, 5.0)),  # step 1
        ("2010-09-01T06:00:00Z", (0.0, 0.0), (1, 2), (5.0, 5.0)),     # step 2: EP has more
        ("2010-09-01T12:00:00Z", (0.0, 0.0), (2, 2), (5.0, 6.0)),     # step 3, values differ
    ):
        for (atcf, basin, number), label, count, value in zip(
            (("AL012010", "AL", 1), ("EP042010", "EP", 4)), labels, counts, values
        ):
            rows.append({
                "physical_id": "AL012010", "atcf_id": atcf, "basin": basin, "storm_number": number,
                "season": 2010, "init_iso": init, "cycle_hour": int(init[11:13]), "ri_label": label,
                "bt_status_init": "TS", "bt_vmax_init": 9001.0, "bt_vmax_outcome": 9002.0,
                "land_at_init": False, "land_minutes_window": 0.0,
                "SHRD_h+000": value, "RHLO_h+000": 50.0 if count == 2 else np.nan,
            })
    return pd.DataFrame(rows)


def _facts():
    best_track = pd.concat([
        _track("EP012010", "ALPHA", 15.0, -110.0, 9101),
        _track("EP022010", "BETA", 15.5, -110.5, 9201),
        _track("EP032010", "GAMMA", 17.0, -108.0, 9301),
    ], ignore_index=True)
    pairs = identity.resolve(best_track).ambiguous_pairs
    facts = packet.pair_facts(pairs, best_track, {"EP012010", "EP022010"},
                              {"EP012010": ["fit"], "EP022010": ["fit"]})
    return best_track, pairs, facts


def test_packet_lists_every_pair_and_leaks_no_outcome(tmp_path):
    best_track, pairs, facts = _facts()
    assert len(pairs) == 3
    assert [f["separation_km"] for f in facts] == sorted(f["separation_km"] for f in facts)

    dedup = packet.dedup_cases(_duplicated(), ["SHRD_h+000", "RHLO_h+000"])
    assert [(r["kept"], r["reason"].split(":")[0]) for r in dedup] == [
        ("EP042010", "step 1"), ("EP042010", "step 2"), ("AL012010", "step 3")]
    assert "best-track fix 24 h later" in dedup[0]["reason"]
    assert dedup[0]["effect"] == "eligibility depends on the choice"
    assert dedup[2]["differing"] == ["SHRD_h+000"]

    land = box(-115, 20, -105, 30)
    for run in ("a", "b"):
        packet.write_packet(facts, dedup, [], tmp_path / run / "packet.md", tmp_path / run / "fig", land)
    first = sorted((tmp_path / "a").rglob("*.*"))
    second = sorted((tmp_path / "b").rglob("*.*"))
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]

    text = (tmp_path / "a" / "packet.md").read_text()
    svgs = "".join(p.read_text() for p in (tmp_path / "a" / "fig").glob("*.svg"))
    assert "<path" in svgs  # the land outline is drawn
    for row in pairs.itertuples():
        assert f"`{row.atcf_a}` / `{row.atcf_b}`" in text
        assert (tmp_path / "a" / "fig" / f"{row.atcf_a}_{row.atcf_b}.svg").exists()
    assert text.count(packet.DECISION_LINE) == len(pairs)
    assert "[ ] keep `AL012010` [ ] keep `EP042010`" in text

    winds = {str(int(v)) for v in best_track["bt_vmax_kt"]} | {"9001", "9002"}
    for output in (text, svgs):
        assert not WIND_BAND_CODE.search(output)
        assert not any(wind in output for wind in winds)
        for name in FORBIDDEN:
            assert name not in output.lower(), name


def test_dedup_refuses_groups_larger_than_two():
    frame = _duplicated()
    triple = pd.concat([frame, frame.iloc[[0]].assign(atcf_id="EP052010", storm_number=5)], ignore_index=True)
    with pytest.raises(ValueError, match="size 2"):
        packet.dedup_cases(triple, ["SHRD_h+000"])
