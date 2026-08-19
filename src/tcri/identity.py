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

    ambiguous_ids = set(ambiguous["atcf_a"]) | set(ambiguous["atcf_b"])
    merged_ids = set(confident["atcf_a"]) | set(confident["atcf_b"])

    mapping = pd.DataFrame(
        {
            "atcf_id": sorted(union.parent),
        }
    )
    mapping["physical_id"] = mapping["atcf_id"].map(union.find)
    mapping["method"] = np.where(
        mapping["atcf_id"].isin(merged_ids),
        "merged_by_track_overlap",
        "atcf_identifier",
    )
    mapping["needs_review"] = mapping["atcf_id"].isin(ambiguous_ids)

    notes = {
        "merge_km": MERGE_KM,
        "review_km": REVIEW_KM,
        "identifiers": int(len(mapping)),
        "physical_groups": int(mapping["physical_id"].nunique()),
        "identifiers_merged": int(len(merged_ids)),
        "identifiers_flagged_for_review": int(len(ambiguous_ids)),
    }
    return IdentityResult(mapping, confident, ambiguous, notes)


def deduplicate_physical_time(cases: pd.DataFrame, predictor_columns: list[str]) -> tuple[pd.DataFrame, dict]:
    """Reduce each (physical cyclone, time) to a single record.

    A basin-crossing storm appears in both developmental files during the overlap, so
    the same physical case can arrive twice under two identifiers. The evaluator
    asserts that no physical-time case occurs twice, so the duplication is resolved
    here rather than being allowed to inflate the sample.

    Rule: prefer a record that has a label, then the one with the most non-missing
    allowlisted predictors, then break ties on (basin, storm number) for determinism.

    Label presence has to come first. SHIPS writes byte-identical predictor blocks
    under both identifiers of a basin crosser, so predictor completeness always ties
    and the Atlantic leg always won on the alphabetical tie-break — while the two legs
    can carry different best-track coverage. That silently discarded a labelled record
    in favour of an unlabelled one for Gert 1993 and Joan/Miriam 1988, and the bias ran
    one direction every time.

    The rule is provisional and is listed for domain review.
    """
    present = [column for column in predictor_columns if column in cases.columns]
    working = cases.copy()
    working["_labelled"] = working["ri_label"].notna()
    working["_completeness"] = working[present].notna().sum(axis=1) if present else 0
    working = working.sort_values(
        ["physical_id", "init_iso", "_labelled", "_completeness", "basin", "storm_number"],
        ascending=[True, True, False, False, True, True],
    )
    before = len(working)
    deduplicated = working.drop_duplicates(subset=["physical_id", "init_iso"], keep="first")
    removed = before - len(deduplicated)
    return deduplicated.drop(columns=["_completeness", "_labelled"]), {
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
