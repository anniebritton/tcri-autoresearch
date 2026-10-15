"""Write the identity domain-review packet and its track figures.

Run with `uv run python scripts/identity_review_packet.py`. Writes
`agu-26/reports/identity-review-packet.md` and one SVG per flagged pair under
`agu-26/reports/figures/identity-review/`.

The packet is a one-time document for the domain reviewer. It presents facts for each
same-basin pair flagged by `tcri.identity.resolve` and for every case the physical-time
deduplication rule touches, with a blank decision line for each. It changes no mapping
and no rule.

It carries no outcome information. Eligibility is reported as a partition name only;
best-track winds are never written, and no label, event, or score field is. HURDAT2
status is collapsed to stage (tropical, subtropical, extratropical, other), because
`TD`/`TS`/`HU` are wind bands and a status at time T bounds the outcome wind of the
case initialized at T-24 h. Figures are hand-written SVG so the packet needs no
plotting dependency, and their coordinates are rounded so reruns produce identical
bytes.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from tcri import allowlist, cases, config, dataset, identity, landmask

PACKET_PATH = config.REPORTS_DIR / "identity-review-packet.md"
FIGURE_DIR = config.REPORTS_DIR / "figures" / "identity-review"
PAIRS_CSV = config.DERIVED_DIR / "identity_ambiguous_pairs.csv"

SERIES = ("#2a78d6", "#eb6834")  # categorical slots 1 and 2; markers differ too
SVG_WIDTH = 640
MARGIN_DEG = 3.0
DECISION_LINE = "Decision: [ ] merge  [ ] keep separate   Reason: ____"

STAGES = {"TD": "tropical", "TS": "tropical", "HU": "tropical",
          "SD": "subtropical", "SS": "subtropical", "EX": "extratropical"}


def stage(status: str) -> str:
    """HURDAT2 status reduced to stage, with no wind-band information."""
    return STAGES.get(status, "other")


def _hours(start: str, end: str) -> float:
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return (datetime.strptime(end, fmt) - datetime.strptime(start, fmt)).total_seconds() / 3600


def _short(iso: str) -> str:
    return f"{iso[:10]} {iso[11:13]} UTC"


# --------------------------------------------------------------------- facts


def with_land_flags(frame: pd.DataFrame, best_track: pd.DataFrame) -> pd.DataFrame:
    """Add the position-only land flags, following tracks by physical cyclone."""
    if "land_at_init" in frame.columns:
        return frame
    track = best_track.assign(physical_id=best_track["atcf_id"].map(
        dict(zip(frame["atcf_id"], frame["physical_id"]))).fillna(best_track["atcf_id"]))
    return frame.join(landmask.land_flags(frame, track))


def eligibility_by_identifier(case_table: pd.DataFrame, best_track: pd.DataFrame) -> dict[str, list[str]]:
    """Partition names holding eligible cases, per ATCF identifier.

    `case_table` must carry `physical_id`. Land flags are computed unless already
    present, so a test can supply them.
    """
    eligible = cases.apply_eligibility(with_land_flags(case_table, best_track)).frame
    eligible = eligible.assign(partition=cases.assign_partition(eligible["season"]))
    eligible = eligible[eligible["partition"].notna()]
    return {key: sorted(group["partition"].unique()) for key, group in eligible.groupby("atcf_id")}


def pair_facts(pairs: pd.DataFrame, best_track: pd.DataFrame, case_ids: set[str],
               eligible: dict[str, list[str]]) -> list[dict]:
    """One record of reviewer-facing facts per flagged pair, ordered by separation."""
    facts = []
    for row in pairs.sort_values(["separation_km", "atcf_a", "atcf_b"]).itertuples():
        legs = []
        for atcf in (row.atcf_a, row.atcf_b):
            track = best_track[best_track["atcf_id"] == atcf].sort_values("init_iso")
            at_closest = track[track["init_iso"] == row.init_iso]
            legs.append({
                "atcf": atcf,
                "name": str(track["storm_name"].iloc[0]),
                "first": track["init_iso"].iloc[0],
                "last": track["init_iso"].iloc[-1],
                "stage_at_closest": stage(at_closest["status"].iloc[0]) if len(at_closest) else "n/a",
                "has_cases": atcf in case_ids,
                "eligible_partitions": eligible.get(atcf, []),
                "track": track[["init_iso", "bt_lat", "bt_lon"]].reset_index(drop=True),
            })
        a, b = legs
        start, end = max(a["first"], b["first"]), min(a["last"], b["last"])
        span = _hours(start, end)

        merged = a["track"].merge(b["track"], on="init_iso", suffixes=("_a", "_b"))
        distances = identity.great_circle_km(merged["bt_lat_a"], merged["bt_lon_a"],
                                             merged["bt_lat_b"], merged["bt_lon_b"])
        facts.append({
            "atcf_a": row.atcf_a,
            "atcf_b": row.atcf_b,
            "closest_iso": row.init_iso,
            "separation_km": float(row.separation_km),
            "overlap_hours": span if span >= 0 else None,
            "gap_hours": -span if span < 0 else None,
            "shared_times": int(len(merged)),
            "shared_times_within_review_km": int((distances <= identity.REVIEW_KM).sum()),
            "legs": legs,
        })
    return facts


def dedup_cases(duplicated: pd.DataFrame, predictor_columns: list[str]) -> list[dict]:
    """Every (physical cyclone, time) the deduplication rule resolves, and why.

    `duplicated` holds only the records that share a (physical_id, init_iso) key and
    must carry the land-flag columns, so eligibility can be evaluated for each record
    as if it were the one kept. The kept record is whatever
    `identity.deduplicate_physical_time` keeps; the reason is read off the rule's sort
    keys, which assumes exactly two records per key, so a larger group fails loudly.
    """
    if duplicated.empty:
        return []
    sizes = duplicated.groupby(["physical_id", "init_iso"]).size()
    if (sizes != 2).any():
        raise ValueError(f"deduplication groups not of size 2: {sizes[sizes != 2].to_dict()}")
    kept, _ = identity.deduplicate_physical_time(duplicated, predictor_columns)
    kept_ids = dict(zip(zip(kept["physical_id"], kept["init_iso"]), kept["atcf_id"]))
    eligible_index = set(cases.apply_eligibility(duplicated).frame.index)
    present = [column for column in predictor_columns if column in duplicated.columns]
    records = []
    for (physical, init), group in duplicated.groupby(["physical_id", "init_iso"], sort=True):
        keep_id = kept_ids[(physical, init)]
        keep = group[group["atcf_id"] == keep_id].iloc[0]
        other = group[group["atcf_id"] != keep_id].iloc[0]
        keep_n, other_n = int(keep[present].notna().sum()), int(other[present].notna().sum())
        both_labelled = pd.notna(keep["ri_label"]) and pd.notna(other["ri_label"])
        if both_labelled and keep["ri_label"] != other["ri_label"]:
            raise ValueError(f"labels disagree for {physical} {init}; the packet's claim would be false")
        if pd.notna(keep["ri_label"]) != pd.notna(other["ri_label"]):
            reason = "step 1: only the kept record has a best-track fix 24 h later"
        elif keep_n != other_n:
            reason = f"step 2: more allowlisted predictors present ({keep_n} vs {other_n})"
        else:
            reason = f"step 3: same on steps 1-2 ({keep_n} predictors each); basin, storm-number order"
        differing = [column for column in present
                     if not (pd.isna(keep[column]) and pd.isna(other[column])) and keep[column] != other[column]]
        eligible = (keep.name in eligible_index, other.name in eligible_index)
        if not any(eligible):
            effect = "ineligible under either choice; cannot affect any result"
        elif all(eligible):
            effect = "eligible under either choice"
        else:
            effect = "eligibility depends on the choice"
        records.append({
            "physical_id": physical,
            "init_iso": init,
            "kept": keep_id,
            "removed": other["atcf_id"],
            "partition": cases.assign_partition(pd.Series([int(keep["season"])])).iloc[0],
            "reason": reason,
            "differing": differing,
            "both_labelled": bool(both_labelled),
            "effect": effect,
        })
    return records


def handoff_facts(best_track: pd.DataFrame, mapping: pd.DataFrame) -> list[dict]:
    """The two sequential hand-offs decided 2026-10-15 UTC, with their current mapping."""
    physical = dict(zip(mapping["atcf_id"], mapping["physical_id"]))
    out = []
    for first_id, second_id, decision in (
        ("AL031996", "EP071996", "merged by review"),
        ("EP012008", "AL012008", "kept separate"),
    ):
        first = best_track[best_track["atcf_id"] == first_id].sort_values("init_iso").iloc[-1]
        second = best_track[best_track["atcf_id"] == second_id].sort_values("init_iso").iloc[0]
        out.append({
            "first": first_id, "first_name": first["storm_name"],
            "second": second_id, "second_name": second["storm_name"],
            "gap_hours": _hours(first["init_iso"], second["init_iso"]),
            "gap_km": float(identity.great_circle_km(first["bt_lat"], first["bt_lon"],
                                                     second["bt_lat"], second["bt_lon"])),
            "decision": decision,
            "same_physical_id": physical.get(first_id) == physical.get(second_id),
        })
    return out


# -------------------------------------------------------------------- figure


def _unwrap(lons: pd.Series, wrap: bool) -> pd.Series:
    return lons % 360 if wrap else lons


def track_svg(fact: dict, land=None) -> str:
    """Both tracks, the closest approach, and the land outline as a static SVG."""
    tracks = [leg["track"] for leg in fact["legs"]]
    all_lons = pd.concat([t["bt_lon"] for t in tracks])
    wrap = all_lons.max() - all_lons.min() > 180  # dateline crossing
    lons = _unwrap(all_lons, wrap)
    lats = pd.concat([t["bt_lat"] for t in tracks])
    x0, x1 = lons.min() - MARGIN_DEG, lons.max() + MARGIN_DEG
    y0, y1 = lats.min() - MARGIN_DEG, lats.max() + MARGIN_DEG
    aspect = math.cos(math.radians((y0 + y1) / 2))
    scale = SVG_WIDTH / ((x1 - x0) * aspect)
    height = round((y1 - y0) * scale)

    def xy(lon: float, lat: float) -> str:
        return f"{(lon - x0) * aspect * scale:.1f},{(y1 - lat) * scale:.1f}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_WIDTH}" height="{height + 40}" '
        f'viewBox="0 0 {SVG_WIDTH} {height + 40}" font-family="sans-serif" font-size="12">',
        f'<rect width="{SVG_WIDTH}" height="{height}" fill="#f4f8fb"/>',
    ]

    if land is not None:
        from shapely import affinity
        from shapely.geometry import box

        for shift in (-360, 0, 360):
            clipped = land.intersection(box(x0 - shift, y0, x1 - shift, y1))
            if clipped.is_empty:
                continue
            clipped = affinity.translate(clipped.simplify(0.02), xoff=shift)
            polygons = getattr(clipped, "geoms", [clipped])
            for polygon in polygons:
                if polygon.geom_type != "Polygon":
                    continue
                rings = [polygon.exterior, *polygon.interiors]
                d = " ".join("M" + " L".join(xy(x, y) for x, y in ring.coords) + " Z" for ring in rings)
                parts.append(f'<path d="{d}" fill="#e3e1da" stroke="#8a887f" stroke-width="0.8"/>')

    for index, (leg, color) in enumerate(zip(fact["legs"], SERIES)):
        track = leg["track"]
        points = [xy(lon, lat) for lon, lat in zip(_unwrap(track["bt_lon"], wrap), track["bt_lat"])]
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
        for point in points:
            px, py = point.split(",")
            if index == 0:
                parts.append(f'<circle cx="{px}" cy="{py}" r="3" fill="{color}"/>')
            else:
                parts.append(f'<rect x="{float(px) - 3:.1f}" y="{float(py) - 3:.1f}" width="6" height="6" '
                             f'fill="{color}"/>')
        sx, sy = (float(v) for v in points[0].split(","))
        anchor, dx = ("end", -6) if sx > SVG_WIDTH * 0.6 else ("start", 6)
        parts.append(f'<text x="{sx + dx:.1f}" y="{sy - 6:.1f}" text-anchor="{anchor}" fill="#0b0b0b">'
                     f'{leg["atcf"]} start {leg["first"][:10]}</text>')

    closest = [leg["track"][leg["track"]["init_iso"] == fact["closest_iso"]].iloc[0] for leg in fact["legs"]]
    ends = [xy(_unwrap(pd.Series([c["bt_lon"]]), wrap).iloc[0], c["bt_lat"]).split(",") for c in closest]
    parts.append(f'<line x1="{ends[0][0]}" y1="{ends[0][1]}" x2="{ends[1][0]}" y2="{ends[1][1]}" '
                 'stroke="#0b0b0b" stroke-width="1.5" stroke-dasharray="4 3"/>')

    legend_y = height + 16
    for index, (leg, color) in enumerate(zip(fact["legs"], SERIES)):
        lx = 10 + index * 230
        marker = (f'<circle cx="{lx + 5}" cy="{legend_y - 4}" r="4" fill="{color}"/>' if index == 0 else
                  f'<rect x="{lx + 1}" y="{legend_y - 8}" width="8" height="8" fill="{color}"/>')
        parts.append(marker)
        parts.append(f'<text x="{lx + 14}" y="{legend_y}" fill="#0b0b0b">{leg["atcf"]} {leg["name"].title()}</text>')
    parts.append(f'<text x="10" y="{legend_y + 18}" fill="#52514e">Dashed: closest approach, '
                 f'{fact["separation_km"]:.0f} km at {_short(fact["closest_iso"])}. Land: Natural Earth 1:10m.</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ------------------------------------------------------------------ markdown


def _eligibility_text(leg: dict) -> str:
    if not leg["has_cases"]:
        if not leg["atcf"].startswith(config.PRIMARY_BASINS):
            return "no developmental cases (basin not in the developmental files)"
        if int(leg["atcf"][-4:]) > config.PARTITIONS["locked_test"][1]:
            return "no developmental cases (season after the developmental record)"
        return "no developmental cases"
    if not leg["eligible_partitions"]:
        return "developmental cases, none eligible"
    return "eligible cases in " + ", ".join(f"`{name}`" for name in leg["eligible_partitions"])


def render(facts: list[dict], dedup: list[dict], handoffs: list[dict], figure_rel: str) -> str:
    lines = [
        "# Identity Review Packet",
        "",
        "Decision sheet for the physical-cyclone identity questions that need domain sign-off.",
        "Prepared for the domain reviewer; no item below has been reviewed yet.",
        "Nothing here changes the mapping or the deduplication rule; the reviewer's decisions are applied afterwards.",
        "",
        "Regenerate with `uv run python scripts/identity_review_packet.py` after `tcri resolve-identity`.",
        "Inputs are `identity_ambiguous_pairs.csv`, `best_track.parquet`, `cases.parquet`, and "
        "`identity_mapping.parquet` in `agu-26/data/derived/`, built from the pinned HURDAT2 and CIRA developmental files.",
        "Background: [`identity-inspection.md`](identity-inspection.md).",
        "",
        "Eligibility is given as a partition name only; best-track winds, outcomes, and scores are omitted.",
        "HURDAT2 status is shown as stage only (tropical, subtropical, extratropical, other), because the "
        "depression, storm, and hurricane codes are wind bands that would bound an outcome wind.",
        "",
        "## Same-Basin Review Pairs",
        "",
        f"{len(facts)} pairs of identifiers in the same basin are within {identity.REVIEW_KM:.0f} km of each other "
        "at a shared synoptic time.",
        "The current method never merges a same-basin pair; each decision confirms or overturns the assumption "
        "that the pair is two storms.",
        "Pairs are ordered by minimum separation.",
        "",
        "| # | Pair | Names | Minimum separation | Season |",
        "|---|---|---|---|---|",
    ]
    for number, fact in enumerate(facts, 1):
        a, b = fact["legs"]
        lines.append(f"| {number} | `{a['atcf']}` / `{b['atcf']}` | {a['name'].title()} / {b['name'].title()} | "
                     f"{fact['separation_km']:.0f} km | {fact['closest_iso'][:4]} |")

    for number, fact in enumerate(facts, 1):
        a, b = fact["legs"]
        if fact["overlap_hours"] is not None:
            timing = f"overlap of {fact['overlap_hours']:.0f} h"
        else:
            timing = f"gap of {fact['gap_hours']:.0f} h"
        plural = "" if fact["shared_times"] == 1 else "s"
        lines += [
            "",
            f"### {number}. `{a['atcf']}` {a['name'].title()} And `{b['atcf']}` {b['name'].title()}",
            "",
            "| | " + f"`{a['atcf']}` | `{b['atcf']}` |",
            "|---|---|---|",
            f"| HURDAT2 name | {a['name']} | {b['name']} |",
            f"| First fix | {_short(a['first'])} | {_short(b['first'])} |",
            f"| Last fix | {_short(a['last'])} | {_short(b['last'])} |",
            f"| Stage at closest approach | {a['stage_at_closest']} | {b['stage_at_closest']} |",
            f"| Developmental cases | {_eligibility_text(a)} | {_eligibility_text(b)} |",
            "",
        ]
        if not a["has_cases"] and not b["has_cases"]:
            lines.append("* No effect on any partition: neither identifier has developmental cases.")
        lines += [
            f"* Minimum separation: {fact['separation_km']:.0f} km at {_short(fact['closest_iso'])}.",
            f"* Tracks in time: {timing}; {fact['shared_times']} shared fix time{plural}, "
            f"{fact['shared_times_within_review_km']} within {identity.REVIEW_KM:.0f} km.",
        ]
        if a["last"] == b["first"] or b["last"] == a["first"]:
            ender, starter = (a, b) if a["last"] == b["first"] else (b, a)
            lines.append(f"* `{ender['atcf']}`'s last fix is at the same time as `{starter['atcf']}`'s first fix.")
        lines += [
            "",
            f"![{a['atcf']} and {b['atcf']} tracks]({figure_rel}/{a['atcf']}_{b['atcf']}.svg)",
            "",
            DECISION_LINE,
        ]

    lines += [
        "",
        "## Deduplication Rule",
        "",
        "A basin-crossing storm appears in both developmental files during the crossing, so one physical case can "
        "arrive twice under two identifiers.",
        "The current rule keeps one record per physical cyclone and initialization time:",
        "",
        "1. prefer the record whose own best track has a fix 24 h after initialization;",
        "2. then the record with more non-missing allowlisted predictors;",
        "3. then the earlier (basin, storm number), which keeps the Atlantic leg.",
        "",
        "Steps 2 and 3 compare predictor counts, not values; where the two records' values differ, the choice "
        "changes what a candidate sees.",
        "Where both records have a fix 24 h later, both carry the same label, so the choice never changes a label.",
        "",
        "Decision on the rule: [ ] accept  [ ] change   Reason: ____",
        "",
        f"The rule resolves {len(dedup)} physical-time cases, "
        f"{sum(r['effect'].startswith('ineligible') for r in dedup)} of them ineligible under either choice.",
        "Each row names the record kept, the step that decided it, whether the two records' predictor values are "
        "identical, and whether the choice can affect eligibility.",
        "",
    ]
    by_cyclone: dict[str, list[dict]] = {}
    for record in dedup:
        by_cyclone.setdefault(record["physical_id"], []).append(record)
    for physical, records in by_cyclone.items():
        legs = sorted({*(r["kept"] for r in records), *(r["removed"] for r in records)})
        differing = sorted({column for r in records for column in r["differing"]})
        lines += [
            f"### `{physical}` ({' / '.join(f'`{leg}`' for leg in legs)}), partition `{records[0]['partition']}`",
            "",
            "Allowlisted predictors whose values differ between the records in at least one row: "
            + (", ".join(f"`{c}`" for c in differing) if differing else "none") + ".",
            "",
            "| Initialization | Kept | Removed | Why | Predictor values | Eligibility | Decision |",
            "|---|---|---|---|---|---|---|",
        ]
        for record in records:
            values = f"differ in {len(record['differing'])} columns" if record["differing"] else "identical"
            lines.append(f"| {_short(record['init_iso'])} | `{record['kept']}` | `{record['removed']}` | "
                         f"{record['reason']} | {values} | {record['effect']} | "
                         f"[ ] keep `{legs[0]}` [ ] keep `{legs[1]}` |")
        lines.append("")

    lines += [
        "## Sequential Hand-Offs, Decided 2026-10-15 UTC",
        "",
        "Track overlap cannot detect a storm renamed across basins when its two tracks share no synoptic time.",
        "Both cases in range were decided by Annie Britton on 2026-10-15 UTC and are recorded in "
        "`tcri.identity.MANUAL_MERGES`; they need no further decision.",
        "",
        "| First leg | Second leg | Gap | Distance across gap | Decision | Same physical id in mapping |",
        "|---|---|---|---|---|---|",
    ]
    for item in handoffs:
        lines.append(f"| `{item['first']}` {item['first_name'].title()} | `{item['second']}` "
                     f"{item['second_name'].title()} | {item['gap_hours']:.0f} h | {item['gap_km']:.0f} km | "
                     f"{item['decision']} | {'yes' if item['same_physical_id'] else 'no'} |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------- main


def main() -> None:
    best_track = pd.read_parquet(dataset.BEST_TRACK_TABLE)
    mapping = pd.read_parquet(config.DERIVED_DIR / "identity_mapping.parquet")
    pairs = pd.read_csv(PAIRS_CSV)
    raw = dataset.load()
    raw = raw.merge(mapping[["atcf_id", "physical_id"]], on="atcf_id", how="left")
    raw["physical_id"] = raw["physical_id"].fillna(raw["atcf_id"])
    predictor_columns = [item.column for item in allowlist.build(list(raw.columns))]

    flagged = set(pairs["atcf_a"]) | set(pairs["atcf_b"])
    subset = raw[raw["atcf_id"].isin(flagged)]
    eligible = eligibility_by_identifier(subset, best_track)
    facts = pair_facts(pairs, best_track, set(subset["atcf_id"]), eligible)

    duplicated = raw[raw.duplicated(["physical_id", "init_iso"], keep=False)]
    dedup = dedup_cases(with_land_flags(duplicated, best_track), predictor_columns)
    write_packet(facts, dedup, handoff_facts(best_track, mapping), PACKET_PATH, FIGURE_DIR,
                 landmask.land_geometry())
    print(f"written: {PACKET_PATH} ({len(facts)} pairs)")


def write_packet(facts, dedup, handoffs, packet_path: Path, figure_dir: Path, land=None) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    for fact in facts:
        (figure_dir / f"{fact['atcf_a']}_{fact['atcf_b']}.svg").write_text(track_svg(fact, land))
    rel = figure_dir.relative_to(packet_path.parent).as_posix()
    packet_path.write_text(render(facts, dedup, handoffs, rel))


if __name__ == "__main__":
    main()
