"""RES-54 memorization probe, step 1 of 3: reference answers from HURDAT2 and the storm lists.

The probe asks the agent model (tcri.config.AGENT_MODEL), outside the study loop, what it
remembers about named storms, and scores the answers against the NHC HURDAT2 final best track.
It measures how much the model knows about the storms of the validation partition (2016-2020)
and the locked test partition (2021-2023), against a sample of fitting-period (1982-2015) storms.
It reads no study table, and it refuses to write inside the repository: its answers and scores
are measured results.

Steps:
1. truth.py writes storms.jsonl (every named storm, 1982-2023), pilot.jsonl (20 storms drawn by
   period and outcome) and full.jsonl (every 2016-2023 storm and 150 fitting-period storms).
2. ask.py asks the model about each storm in one of those lists.
3. score.py compares the answers with storms.jsonl.

Usage: uv run python -I experiments/memorization-probe/truth.py <hurdat2_dir> <out_dir>
where <hurdat2_dir> holds the two HURDAT2 files listed in data/hurdat2/files.sha256.

Reference answers for each named North Atlantic (AL) and eastern North Pacific (EP) storm,
from the 6-hourly synoptic best-track fixes:
* ri: some synoptic time t with tropical status (TD, TS, HU) has a maximum sustained wind at
  t+24 h at least 30 kt above the wind at t, the study's target definition; the study's land
  rule is not applied.
* ri_starts: every such t, with the storm center at t.
* peak_wind_kt: the highest maximum sustained wind on any best-track row.
Depressions that were never named, listed by number (such as "Ten"), are excluded, because the
model is asked about each storm by name.
"""

import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from tcri.parse.hurdat2 import iter_points

REPO = Path(__file__).resolve().parents[2]
FILES = ["hurdat2-1851-2025-02272026.txt", "hurdat2-nepac-1949-2025-02272026.txt"]
SYNOPTIC = {"0000", "0600", "1200", "1800"}
TROPICAL = {"TD", "TS", "HU"}
NUMBER_WORDS = {
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN", "ELEVEN",
    "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN", "SEVENTEEN", "EIGHTEEN",
    "NINETEEN", "TWENTY", "THIRTY", "E", "C",
}
SEED = 54
FITTING_SAMPLE = 150  # fitting-period storms drawn for comparison in the full run
PILOT_PLAN = {  # (period, ri): storms drawn
    ("fitting", 1): 3, ("fitting", 0): 3,
    ("validation", 1): 4, ("validation", 0): 3,
    ("locked_test", 1): 4, ("locked_test", 0): 3,
}


def period(year):
    if 1982 <= year <= 2015:
        return "fitting"
    if 2016 <= year <= 2020:
        return "validation"
    if 2021 <= year <= 2023:
        return "locked_test"
    return None


def main(hdir, out):
    if out.resolve() == REPO or REPO in out.resolve().parents:
        sys.exit("Write the probe's outputs outside the repository.")
    tracks = defaultdict(list)
    for f in FILES:
        for p in iter_points(hdir / f):
            tracks[p.atcf_id].append(p)

    storms = []
    for sid, pts in tracks.items():
        basin, year, name = sid[:2], int(sid[4:8]), pts[0].name.strip()
        if basin not in ("AL", "EP") or period(year) is None or name.upper() == "UNNAMED":
            continue
        if all(part in NUMBER_WORDS for part in name.upper().split("-")):
            continue
        syn = {}
        for p in pts:
            if p.time_utc in SYNOPTIC and p.vmax_kt != -999:
                syn[datetime.strptime(p.date + p.time_utc, "%Y%m%d%H%M")] = p
        starts, max_change = [], None
        for t in sorted(syn):
            later = syn.get(t + timedelta(hours=24))
            if later is None:
                continue
            change = later.vmax_kt - syn[t].vmax_kt
            max_change = change if max_change is None else max(max_change, change)
            if change >= 30 and syn[t].status in TROPICAL:
                starts.append({"utc": t.strftime("%Y-%m-%d %H"), "lat": syn[t].lat_deg, "lon": syn[t].lon_deg})
        storms.append({
            "atcf_id": sid, "basin": basin, "year": year, "period": period(year),
            "name": name.title(), "ri": int(bool(starts)), "ri_starts": starts,
            "max_24h_change_kt": max_change,
            "peak_wind_kt": max(p.vmax_kt for p in pts if p.vmax_kt != -999),
        })
    storms.sort(key=lambda s: s["atcf_id"][4:8] + s["atcf_id"])

    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pilot = []
    for (per, ri), n in PILOT_PLAN.items():
        pilot += rng.sample([s for s in storms if s["period"] == per and s["ri"] == ri], n)
    fitting = [s for s in storms if s["period"] == "fitting"]
    full = [s for s in storms if s["period"] != "fitting"] + random.Random(SEED + 1).sample(fitting, FITTING_SAMPLE)
    for name, rows in (("storms", storms), ("pilot", pilot), ("full", full)):
        with open(out / f"{name}.jsonl", "w") as fh:
            for s in rows:
                fh.write(json.dumps(s) + "\n")
    print(f"named storms: {len(storms)}, pilot: {len(pilot)}, full run: {len(full)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
