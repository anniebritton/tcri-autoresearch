"""Physical-cyclone identity.

An ATCF identifier is not always a physical-cyclone identifier. Invest numbers are
reused, systems are renumbered, and a basin crossing produces a second identifier for
one storm. Partition integrity depends on the physical identity, because every case
from one physical cyclone must fall in exactly one partition.

Method used here, in the absence of an IBTrACS join:

1. Group best-track points by exact synoptic time.
2. For each pair of distinct ATCF identifiers present at the same time, compute the
   great-circle separation of their centers.
3. Treat a pair as the same physical system only when it is **cross-basin** and the
   separation falls below `MERGE_KM` at a shared time. A cross-basin pair at near-zero
   separation is a renumbering on basin crossing: one storm carrying two identifiers.
4. Union the confident pairs into physical-cyclone groups.

Same-basin proximity is never merged, at any distance. NHC does not assign two numbers
to one system within a basin, so two nearby same-basin identifiers are two distinct
storms in close proximity, which is a real and physically ordinary configuration. Those
pairs are reported for review so the assumption stays visible, not merged.

Ambiguous pairs are reported for domain review and are never merged silently. Distances
use a spherical earth, which is accurate enough for a separation test at these
thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
MERGE_KM = 150.0

# Merges decided by domain review rather than detected by track overlap. Each entry
# records who decided and why, because nothing in the data forces it.
#
# Cesar (AL031996) crossed Central America and continued as Douglas (EP071996): one
# continuous circulation renamed at the crossing, with a 6 h gap between the two
# HURDAT2 tracks, so track overlap cannot detect it. Alma (EP012008) and Arthur
# (AL012008) stay separate: Arthur is treated as a new genesis from Alma's remnant.
# Decided by Annie Britton, 2026-10-15.
MANUAL_MERGES: tuple[tuple[str, str], ...] = (("AL031996", "EP071996"),)
REVIEW_KM = 500.0


@dataclass
class IdentityResult:
    mapping: pd.DataFrame  # atcf_id -> physical_id, with method and ambiguity flag
    confident_pairs: pd.DataFrame
    ambiguous_pairs: pd.DataFrame
    notes: dict = field(default_factory=dict)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            # Keep the lexicographically smaller identifier as the group representative
            # so the mapping is stable across runs.
            if right_root < left_root:
                left_root, right_root = right_root, left_root
            self.parent[right_root] = left_root


def great_circle_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    haversine = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


def find_cooccurring_pairs(best_track: pd.DataFrame) -> pd.DataFrame:
    """Return every pair of identifiers co-located at a shared synoptic time."""
    records = []
    for init_iso, group in best_track.groupby("init_iso", sort=False):
        if len(group) < 2:
            continue
        ids = group["atcf_id"].to_numpy()
        lats = group["bt_lat"].to_numpy()
        lons = group["bt_lon"].to_numpy()
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if ids[i] == ids[j]:
                    continue
                distance = float(great_circle_km(lats[i], lons[i], lats[j], lons[j]))
                if distance <= REVIEW_KM:
                    left, right = sorted((ids[i], ids[j]))
                    records.append(
                        {
                            "atcf_a": left,
                            "atcf_b": right,
                            "init_iso": init_iso,
                            "separation_km": distance,
                        }
                    )
    if not records:
        return pd.DataFrame(columns=["atcf_a", "atcf_b", "init_iso", "separation_km"])
    return pd.DataFrame.from_records(records)


def resolve(best_track: pd.DataFrame) -> IdentityResult:
    """Build the physical-cyclone mapping and the review queue."""
    pairs = find_cooccurring_pairs(best_track)
    if pairs.empty:
        closest = pairs
    else:
        closest = (
            pairs.sort_values("separation_km")
            .groupby(["atcf_a", "atcf_b"], as_index=False)
            .first()
        )

    if closest.empty:
        closest = closest.assign(cross_basin=pd.Series(dtype=bool))
    else:
        # A crossing that renumbers a storm is an Atlantic/Pacific transit. EP and CP
        # numbers denote genuinely distinct storms, so an EP/CP pair is not evidence of
        # renumbering and must not merge on proximity alone.
        basin_a = closest["atcf_a"].str[:2]
        basin_b = closest["atcf_b"].str[:2]
        closest["cross_basin"] = (basin_a != basin_b) & ((basin_a == "AL") | (basin_b == "AL"))

    confident = closest[closest["cross_basin"] & (closest["separation_km"] <= MERGE_KM)].copy()
    ambiguous = closest[~closest.index.isin(confident.index)].copy()

    union = _UnionFind()
    for atcf_id in best_track["atcf_id"].unique():
        union.find(atcf_id)
    for row in confident.itertuples():
        union.union(row.atcf_a, row.atcf_b)
    manual_ids = set()
    for atcf_a, atcf_b in MANUAL_MERGES:
        if atcf_a in union.parent and atcf_b in union.parent:
            union.union(atcf_a, atcf_b)
            manual_ids |= {atcf_a, atcf_b}

    ambiguous_ids = set(ambiguous["atcf_a"]) | set(ambiguous["atcf_b"])
    merged_ids = set(confident["atcf_a"]) | set(confident["atcf_b"])

    mapping = pd.DataFrame(
        {
            "atcf_id": sorted(union.parent),
        }
    )
    mapping["physical_id"] = mapping["atcf_id"].map(union.find)
    mapping["method"] = np.select(
        [mapping["atcf_id"].isin(manual_ids), mapping["atcf_id"].isin(merged_ids)],
        ["merged_by_domain_review", "merged_by_track_overlap"],
        default="atcf_identifier",
    )
    mapping["needs_review"] = mapping["atcf_id"].isin(ambiguous_ids)

    notes = {
        "merge_km": MERGE_KM,
        "review_km": REVIEW_KM,
        "identifiers": int(len(mapping)),
        "physical_groups": int(mapping["physical_id"].nunique()),
        "identifiers_merged": int(len(merged_ids)),
        "identifiers_merged_by_review": int(len(manual_ids)),
        "identifiers_flagged_for_review": int(len(ambiguous_ids)),
    }
    return IdentityResult(mapping, confident, ambiguous, notes)


# First best-track time at which each Atlantic-to-eastern-Pacific crossing cyclone is in
# the eastern Pacific, from the per-fix BASIN field of IBTrACS v04 ("Basin of the current
# storm position"; a storm changes basin "only if it emerges over the opposite ocean",
# IBTrACS v04 technical documentation, pp. 15 and 23). Decided 2026-10-27
# (docs/decision-log.md). These are the only duplicated pairs in the developmental files;
# a duplicated pair missing from this table is refused rather than resolved by default.
BASIN_CHANGES: dict[tuple[str, str], str] = {
    ("AL111988", "EP131988"): "1988-10-23T06:00:00Z",  # Joan/Miriam
    ("AL081993", "EP141993"): "1993-09-21T21:00:00Z",  # Gert
    ("AL162016", "EP222016"): "2016-11-25T06:00:00Z",  # Otto
    ("AL022022", "EP042022"): "2022-07-02T12:00:00Z",  # Bonnie
    ("AL132022", "EP182022"): "2022-10-10T00:00:00Z",  # Julia
}


def deduplicate_physical_time(cases: pd.DataFrame, predictor_columns: list[str]) -> tuple[pd.DataFrame, dict]:
    """Reduce each (physical cyclone, initialization time) to a single record.

    A cyclone that crosses from the Atlantic to the eastern Pacific appears in both
    developmental files around the crossing, so the same physical case can arrive twice
    under two identifiers. The evaluator asserts that no physical-time case occurs twice,
    so the duplication is resolved here.

    Rule: first, keep a record that has a label (a best-track fix 24 h later); second,
    keep the record for the basin in which the cyclone centre lay at the initialization
    time, which is the Atlantic record before the time in `BASIN_CHANGES` and the
    eastern-Pacific record from that time on. The two records of a duplicated case
    carry the same label whenever both are labelled, so the rule decides only which basin, basin predictor,
    and predictor values the case receives. Before 2026-10-27 the second step ranked
    records by predictor completeness and then kept the Atlantic record, which assigned
    eastern-Pacific cases of Bonnie (2022) and Otto (2016) to the Atlantic.
    """
    del predictor_columns  # the rule no longer ranks records by predictor completeness
    working = cases.copy()
    working["_labelled"] = working["ri_label"].notna()
    duplicated = working.duplicated(subset=["physical_id", "init_iso"], keep=False)
    in_basin = pd.Series(True, index=working.index)
    for (_, group) in working[duplicated].groupby(["physical_id", "init_iso"]):
        ids = tuple(sorted(group["atcf_id"].astype(str)))
        if ids not in BASIN_CHANGES:
            raise ValueError(f"duplicated physical-time records {ids} at {group['init_iso'].iloc[0]} are not in "
                             "identity.BASIN_CHANGES; add the basin-change time from IBTrACS")
        pacific = group["init_iso"].iloc[0] >= BASIN_CHANGES[ids]
        in_basin[group.index] = (group["basin"] == "EP") == pacific
    working["_in_basin"] = in_basin
    working = working.sort_values(
        ["physical_id", "init_iso", "_labelled", "_in_basin", "basin", "storm_number"],
        ascending=[True, True, False, False, True, True],
    )
    before = len(working)
    deduplicated = working.drop_duplicates(subset=["physical_id", "init_iso"], keep="first")
    removed = before - len(deduplicated)
    return deduplicated.drop(columns=["_in_basin", "_labelled"]), {
        "rows_before": int(before),
        "rows_after": int(len(deduplicated)),
        "duplicate_physical_time_rows_removed": int(removed),
    }


def audit_case_table(cases: pd.DataFrame, mapping: pd.DataFrame) -> dict:
    """Quantify the duplication and identifier questions the protocol asks about."""
    joined = cases.merge(mapping[["atcf_id", "physical_id"]], on="atcf_id", how="left")

    duplicate_keys = joined.duplicated(subset=["atcf_id", "init_iso"]).sum()
    duplicate_physical = joined.duplicated(subset=["physical_id", "init_iso"]).sum()

    storm_numbers = joined["storm_number"]
    return {
        "cases": int(len(joined)),
        "distinct_atcf_ids": int(joined["atcf_id"].nunique()),
        "distinct_physical_ids": int(joined["physical_id"].nunique()),
        "duplicate_atcf_time_rows": int(duplicate_keys),
        "duplicate_physical_time_rows": int(duplicate_physical),
        "cases_with_invest_number_90_99": int(((storm_numbers >= 90) & (storm_numbers <= 99)).sum()),
        "cases_with_training_number_80_89": int(((storm_numbers >= 80) & (storm_numbers <= 89)).sum()),
        "cases_missing_physical_id": int(joined["physical_id"].isna().sum()),
    }


def check_against_ibtracs(mapping: pd.DataFrame, ibtracs_paths: list, seasons: tuple[int, int] = (1982, 2023)) -> dict:
    """Compare the physical-cyclone mapping with IBTrACS storm identifiers (SID).

    Only rows IBTrACS takes from NHC's own best track (`USA_AGENCY` beginning
    `hurdat`) are used. Rows sourced from JTWC reuse NHC ATCF numbers for unrelated
    or pre-genesis tracks, which would manufacture false merges: in v04r01, two JTWC
    fixes on Henriette (1989) carry `EP121989`, which in HURDAT2 is Ismael.

    Since 2016 NHC keeps a storm's Atlantic number through a crossing into the
    eastern Pacific, so HURDAT2, and therefore IBTrACS, never carries the eastern-
    Pacific number that the operational SHIPS files assign. Such an identifier is
    confirmed when its merged Atlantic partner's SID has eastern-Pacific track points.
    """
    lo, hi = seasons
    frames = [
        pd.read_csv(path, usecols=["SID", "SEASON", "BASIN", "USA_ATCF_ID", "USA_AGENCY"],
                    skiprows=[1], dtype=str, keep_default_na=False)
        for path in ibtracs_paths
    ]
    ib = pd.concat(frames).drop_duplicates()
    ib = ib[ib["USA_AGENCY"].str.startswith("hurdat")]
    pairs = {
        (sid, part.strip().upper())
        for sid, ids in ib[["SID", "USA_ATCF_ID"]].drop_duplicates().itertuples(index=False)
        for part in str(ids).split(":")
        if part.strip()
    }
    keyed = pd.DataFrame(sorted(pairs), columns=["SID", "atcf"])
    sid_basins = ib.groupby("SID")["BASIN"].apply(set).to_dict()

    ours = mapping.assign(atcf=mapping["atcf_id"].str.upper())
    ours = ours[ours["atcf"].str[:2].isin(["AL", "EP"]) & ours["atcf"].str[-4:].astype(int).between(lo, hi)]
    keyed = keyed[keyed["atcf"].isin(set(ours["atcf"]))]
    sid_of = keyed.groupby("atcf")["SID"].agg(set).to_dict()

    unmatched = sorted(set(ours["atcf"]) - set(sid_of))
    confirmed_by_partner, unexplained = [], []
    for atcf in unmatched:
        partners = ours.loc[ours["physical_id"] == ours.loc[ours["atcf"] == atcf, "physical_id"].iloc[0], "atcf"]
        partner_sids = set().union(*(sid_of.get(p, set()) for p in partners if p != atcf))
        if atcf.startswith("EP") and any("EP" in sid_basins.get(sid, set()) for sid in partner_sids):
            confirmed_by_partner.append(atcf)
            sid_of[atcf] = partner_sids
        else:
            unexplained.append(atcf)

    ours_groups = {frozenset(g) for _, g in ours.groupby("physical_id")["atcf"]}
    sid_groups: dict[str, set] = {}
    for atcf, sids in sid_of.items():
        for sid in sids:
            sid_groups.setdefault(sid, set()).add(atcf)
    ib_groups = {frozenset(g) for g in sid_groups.values()}
    # Merges made on domain review are expected to differ from IBTrACS, which follows
    # HURDAT2. Report them separately; they do not count as disagreement.
    reviewed = {frozenset(pair) for pair in MANUAL_MERGES}
    expected_mapping_only = {g for g in ours_groups - ib_groups if g in reviewed}
    expected_ibtracs_only = {g for g in ib_groups - ours_groups if any(g < r for r in reviewed)}
    mapping_only = (ours_groups - ib_groups) - expected_mapping_only
    ibtracs_only = (ib_groups - ours_groups) - expected_ibtracs_only
    return {
        "domain_review_merges": sorted(sorted(g) for g in expected_mapping_only),
        "atcf_ids": len(set(ours["atcf"])),
        "physical_cyclones": len(ours_groups),
        "ibtracs_storms": len(ib_groups),
        "ids_under_more_than_one_sid": sorted(a for a, s in sid_of.items() if len(s) > 1),
        "confirmed_by_partner_track": confirmed_by_partner,
        "unexplained_unmatched": unexplained,
        "merged_in_both": sorted(sorted(g) for g in ours_groups & ib_groups if len(g) > 1),
        "mapping_only": sorted(sorted(g) for g in mapping_only),
        "ibtracs_only": sorted(sorted(g) for g in ibtracs_only),
        "agree": not mapping_only and not ibtracs_only and not unexplained,
    }
