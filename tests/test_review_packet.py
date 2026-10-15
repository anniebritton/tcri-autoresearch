"""The identity review packet lists every flagged pair and carries no outcome information."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from tcri import identity

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "identity_review_packet.py"
spec = importlib.util.spec_from_file_location("identity_review_packet", SCRIPT)
packet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packet)

FORBIDDEN = ("ri_label", "delta_vmax_kt", "bt_vmax_outcome", "bt_status_outcome", "outcome_iso",
             "bt_vmax_kt", "bt_vmax_init", "brier", "event rate", "event_rate")


def _track(atcf, name, start_lat, start_lon, times, dlat=0.5, dlon=-0.5):
    return pd.DataFrame({
        "atcf_id": atcf, "storm_name": name, "init_iso": times, "status": "TS",
        "bt_lat": [start_lat + dlat * i for i in range(len(times))],
        "bt_lon": [start_lon + dlon * i for i in range(len(times))],
        "bt_vmax_kt": 50.0,
    })


def test_packet_lists_every_flagged_pair_and_no_outcome_fields():
    times = [f"2010-09-0{day}T{hour:02d}:00:00Z" for day in (1, 2) for hour in (0, 6, 12, 18)]
    best_track = pd.concat([
        _track("EP012010", "ALPHA", 15.0, -110.0, times),
        _track("EP022010", "BETA", 15.5, -110.5, times),   # close to ALPHA
        _track("EP032010", "GAMMA", 17.0, -108.0, times),  # within 500 km of both
    ], ignore_index=True)
    pairs = identity.resolve(best_track).ambiguous_pairs
    assert len(pairs) == 3

    eligible = {"EP012010": ["fit"], "EP022010": ["fit"]}
    facts = packet.pair_facts(pairs, best_track, {"EP012010", "EP022010"}, eligible)
    assert [f["separation_km"] for f in facts] == sorted(f["separation_km"] for f in facts)

    duplicated = pd.DataFrame({
        "physical_id": ["AL012010"] * 2, "atcf_id": ["AL012010", "EP042010"], "basin": ["AL", "EP"],
        "storm_number": [1, 4], "season": [2010] * 2, "init_iso": ["2010-09-01T00:00:00Z"] * 2,
        "ri_label": [np.nan, 1.0], "SHRD_h+000": [5.0, 5.0],
    })
    dedup = packet.dedup_cases(duplicated, ["SHRD_h+000"])
    assert dedup[0]["kept"] == "EP042010"

    text = packet.render(facts, dedup, [], "figures/identity-review")
    assert text == packet.render(facts, dedup, [], "figures/identity-review")
    for row in pairs.itertuples():
        assert f"`{row.atcf_a}` / `{row.atcf_b}`" in text
        assert f"{row.atcf_a}_{row.atcf_b}.svg" in text
    assert text.count(packet.DECISION_LINE) == len(pairs)

    svgs = "".join(packet.track_svg(fact) for fact in facts)
    for output in (text, svgs):
        lowered = output.lower()
        for name in FORBIDDEN:
            assert name not in lowered, name
