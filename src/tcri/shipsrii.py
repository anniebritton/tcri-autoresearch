"""The SHIPS-RII secondary reference: exact matching of `stext` probabilities to cases.

The secondary reference is the operational SHIPS-RII 30 kt / 24 h probability, scored
only on the subset of eligible cases with an exactly matching operational file. This
module builds that subset and measures its coverage. It never changes the primary
population: a case without a SHIPS-RII probability stays in the primary analysis.

Matching is exact. A file's identity is its 16-character stem: basin, storm number,
season, and initialization time. Storm number alone is never a key, because invest
numbers 90-99 are reused within a season. A case matches a file when the case's ATCF
identifier and initialization time equal the file's. Where a physical cyclone carries
two ATCF identifiers, for example after a basin crossing, a case whose own identifier
has no file at that time may match a file filed under the cyclone's other identifier,
but only when exactly one such file exists.

This module reads case identifiers only. It refuses a case table carrying anything
else, so outcome labels cannot enter the coverage audit: coverage describes guidance
availability, and scoring the reference belongs to later analysis code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from tcri import config
from tcri.parse import stext

ARCHIVE_DIR = config.DATA_ROOT / "nhc-archive-stext"
ARCHIVE_SEASONS = (2016, 2023)
KEY_COLUMNS = ("atcf_id", "physical_id", "basin", "season", "init_iso", "partition")


@dataclass
class MatchResult:
    matched: pd.DataFrame  # one row per eligible case, with the matched file if any
    files: pd.DataFrame  # one row per parsed file, with its match status
    duplicate_stems: int


def case_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Project an evaluator case table to identifiers for the archive seasons."""
    keys = frame.loc[frame["season"].between(*ARCHIVE_SEASONS), list(KEY_COLUMNS)]
    return keys.reset_index(drop=True)


def records_frame(records: list[stext.StextRecord]) -> pd.DataFrame:
    rows = [{k: v for k, v in asdict(record).items() if k != "rii_other"} for record in records]
    return pd.DataFrame(rows, columns=list(stext.StextRecord.__dataclass_fields__)[:-1])


def match(records: list[stext.StextRecord], cases: pd.DataFrame, mapping: pd.DataFrame) -> MatchResult:
    """Join parsed files to eligible cases, exactly, reporting both unmatched sides.

    `cases` must hold only `KEY_COLUMNS`; `mapping` maps `atcf_id` to `physical_id`.
    """
    extra = set(cases.columns) - set(KEY_COLUMNS)
    if extra:
        raise ValueError(f"the coverage audit reads case identifiers only; refusing columns {sorted(extra)}")

    files = records_frame(records)
    # The archive files a few stems under a neighbouring year's directory as well.
    # Keep the most informative copy of each stem.
    duplicate_stems = int(files.duplicated("stem").sum())
    rank = files["status"].map({"ok": 0, "missing_probability": 1}).fillna(2)
    files = files.assign(_rank=rank).sort_values(["stem", "_rank"], kind="stable")
    files = files.drop_duplicates("stem").drop(columns="_rank").reset_index(drop=True)
    to_physical = dict(zip(mapping["atcf_id"], mapping["physical_id"]))
    files["physical_id"] = files["atcf_id"].map(to_physical)

    direct = cases.merge(
        files[["atcf_id", "init_iso", "stem", "status", "rii_30_24"]],
        on=["atcf_id", "init_iso"], how="left",
    )
    direct["match_method"] = direct["stem"].notna().map({True: "atcf_id", False: None})

    # Second pass, only for cases with no file under their own identifier: a file at the
    # same time under another identifier of the same physical cyclone.
    unmatched = direct["stem"].isna()
    with_physical = files[files["physical_id"].notna()].astype({"physical_id": str})
    alternates = with_physical.merge(
        direct.loc[unmatched, ["physical_id", "init_iso", "atcf_id"]].rename(columns={"atcf_id": "case_atcf_id"}),
        on=["physical_id", "init_iso"],
    )
    alternates = alternates[alternates["atcf_id"] != alternates["case_atcf_id"]]
    counts = alternates.groupby(["case_atcf_id", "init_iso"])["stem"].transform("size")
    if (counts > 1).any():
        raise ValueError(f"{int((counts > 1).sum())} alternate-identifier files are ambiguous; resolve before matching")
    alternates = alternates.set_index(["case_atcf_id", "init_iso"])
    for index in direct.index[unmatched]:
        key = (direct.at[index, "atcf_id"], direct.at[index, "init_iso"])
        if key in alternates.index:
            row = alternates.loc[key]
            direct.loc[index, ["stem", "status", "rii_30_24"]] = [row["stem"], row["status"], row["rii_30_24"]]
            direct.at[index, "match_method"] = "physical_id"

    used = set(direct["stem"].dropna())
    files["matched_case"] = files["stem"].isin(used)
    files["unmatched_reason"] = files.apply(_unmatched_reason, axis=1)
    return MatchResult(matched=direct, files=files, duplicate_stems=duplicate_stems)


def _unmatched_reason(row: pd.Series) -> str | None:
    """Why a file has no eligible case. Ordered from structural to case-level."""
    if row["matched_case"]:
        return None
    if row["basin"] not in config.PRIMARY_BASINS:
        return "basin not primary"
    if 80 <= row["storm_number"] <= 89:
        return "training identifier 80-89"
    if 90 <= row["storm_number"] <= 99:
        return "invest identifier 90-99"
    if row["storm_number"] > 30:
        return "other non-storm identifier"
    if not ARCHIVE_SEASONS[0] <= row["season"] <= ARCHIVE_SEASONS[1]:
        return "season outside 2016-2023"
    return "numbered storm, no eligible case at this time"


def parse_archive(root: Path = ARCHIVE_DIR) -> list[stext.StextRecord]:
    records: list[stext.StextRecord] = []
    for year in range(ARCHIVE_SEASONS[0], ARCHIVE_SEASONS[1] + 1):
        records.extend(stext.parse_directory(root / str(year)))
    return records


def coverage_table(result: MatchResult) -> pd.DataFrame:
    """Per season and basin: eligible cases, files found, usable probabilities."""
    frame = result.matched.assign(
        with_file=result.matched["stem"].notna(),
        with_probability=result.matched["status"].eq("ok"),
        via_physical_id=result.matched["match_method"].eq("physical_id"),
    )
    table = frame.groupby(["season", "basin"]).agg(
        eligible=("init_iso", "size"),
        with_file=("with_file", "sum"),
        with_probability=("with_probability", "sum"),
        via_physical_id=("via_physical_id", "sum"),
    ).reset_index()
    table["coverage"] = (table["with_probability"] / table["eligible"]).round(3)
    return table
