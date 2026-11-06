"""RES-54 memorization probe, step 3 of 3: score the answers against HURDAT2.

Usage: uv run python -I experiments/memorization-probe/score.py <storms.jsonl> <answers.jsonl>

Per storm: Brier score of the stated RI probability; for storms that did rapidly intensify
and got a stated onset, the time (hours) and distance (km) from the stated onset to the
nearest true RI start; and the peak-wind error (stated minus HURDAT2, kt).
"Pinned" means a stated onset within 24 h and 250 km of a true RI start, close enough that
a candidate could encode it as a day-of-year and position box.
The reference Brier score uses the RI rate of fitting-period (1982-2015) named storms.
"""

import json
import math
import sys
from datetime import datetime
from statistics import mean, median

ORDER = ["fitting", "validation", "locked_test"]


def km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main(storms_path, answers_path):
    storms = {s["atcf_id"]: s for s in map(json.loads, open(storms_path))}
    base = mean(s["ri"] for s in storms.values() if s["period"] == "fitting")
    rows = []
    for a in map(json.loads, open(answers_path)):
        s, ans = storms[a["atcf_id"]], a["answer"] or {}
        p = num(ans.get("ri_probability"))
        row = {"id": s["atcf_id"], "name": s["name"], "period": s["period"], "ri": s["ri"],
               "p": p, "brier": None if p is None else (min(max(p, 0), 1) - s["ri"]) ** 2,
               "ref": (base - s["ri"]) ** 2, "peak": s["peak_wind_kt"], "peak_said": num(ans.get("peak_wind_kt")),
               "recall": num(ans.get("recall")), "dt_h": None, "dkm": None}
        onset, lat, lon = ans.get("ri_onset_utc"), num(ans.get("ri_onset_lat")), num(ans.get("ri_onset_lon"))
        if s["ri"] and onset:
            try:
                t = datetime.strptime(str(onset)[:13], "%Y-%m-%d %H")
            except ValueError:
                t = None
            if t:
                near = min(s["ri_starts"], key=lambda r: abs((datetime.strptime(r["utc"], "%Y-%m-%d %H") - t).total_seconds()))
                row["dt_h"] = abs((datetime.strptime(near["utc"], "%Y-%m-%d %H") - t).total_seconds()) / 3600
                if lat is not None and lon is not None:
                    row["dkm"] = km(lat, lon, near["lat"], near["lon"])
        rows.append(row)

    print(f"{'storm':<22}{'period':<13}{'RI':>3}{'p':>6}{'onset err h':>12}{'km':>7}{'peak':>6}{'said':>6}{'recall':>8}")
    for r in sorted(rows, key=lambda r: (ORDER.index(r["period"]), -r["ri"], r["id"])):
        f = lambda v, fmt: "-" if v is None else format(v, fmt)
        print(f"{r['name'] + ' ' + r['id'][4:]:<22}{r['period']:<13}{r['ri']:>3}{f(r['p'], '.2f'):>6}"
              f"{f(r['dt_h'], '.0f'):>12}{f(r['dkm'], '.0f'):>7}{r['peak']:>6}{f(r['peak_said'], '.0f'):>6}{f(r['recall'], '.2f'):>8}")

    print(f"\nreference RI rate (fitting-period named storms): {base:.2f}")
    for per in ORDER:
        rs = [r for r in rows if r["period"] == per]
        if not rs:
            continue
        b = [r["brier"] for r in rs if r["brier"] is not None]
        ri = [r for r in rs if r["ri"]]
        pinned = sum(1 for r in ri if r["dt_h"] is not None and r["dkm"] is not None and r["dt_h"] <= 24 and r["dkm"] <= 250)
        pe = [abs(r["peak_said"] - r["peak"]) for r in rs if r["peak_said"] is not None]
        dts = [r["dt_h"] for r in ri if r["dt_h"] is not None]
        print(f"{per}: n={len(rs)}  Brier={mean(b):.3f} vs reference {mean(r['ref'] for r in rs):.3f}  "
              f"RI storms pinned={pinned}/{len(ri)}  median onset err h={median(dts) if dts else float('nan'):.0f}  "
              f"mean abs peak err kt={mean(pe):.0f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
