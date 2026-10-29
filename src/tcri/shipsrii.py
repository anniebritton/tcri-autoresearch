"""The SHIPS-RII secondary reference: exact matching of `stext` probabilities to cases.

The secondary reference is the operational SHIPS-RII 30 kt / 24 h probability, scored
only on the subset of eligible cases with an exactly matching operational file. This
module builds that subset and measures its coverage. It never changes the primary
population: a case without a SHIPS-RII probability stays in the primary analysis.

Matching is exact. A file's identity is its 14-character stem (`YYMMDDHH`, basin,
storm number, two-digit season), so basin, storm number, season, and initialization
time together. Storm number alone is never a key, because invest
numbers 90-99 are reused within a season. A case matches a file when the case's ATCF
identifier and initialization time equal the file's. Where a physical cyclone carries
two ATCF identifiers, for example after a basin crossing, a case whose own identifier
has no file at that time may match a file filed under the cyclone's other identifier,
but only when exactly one such file exists.

This module reads case identifiers only. It refuses a case table carrying anything
else, so outcome labels cannot enter the coverage audit: coverage describes guidance
availability. `aligned` hands the matched probabilities to final scoring in case order,
still without labels; the reference is scored there, against labels the evaluator
releases.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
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


def case_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Project an evaluator case table to identifiers for the archive seasons."""
    keys = frame.loc[frame["season"].between(*ARCHIVE_SEASONS), list(KEY_COLUMNS)]
    return keys.reset_index(drop=True)


def records_frame(records: list[stext.StextRecord]) -> pd.DataFrame:
    return pd.DataFrame([asdict(record) for record in records], columns=list(stext.StextRecord.__dataclass_fields__))


def match(records: list[stext.StextRecord], cases: pd.DataFrame, mapping: pd.DataFrame) -> MatchResult:
    """Join parsed files to eligible cases, exactly, reporting both unmatched sides.

    `cases` must hold only `KEY_COLUMNS`; `mapping` maps `atcf_id` to `physical_id`.
    """
    extra = set(cases.columns) - set(KEY_COLUMNS)
    if extra:
        raise ValueError(f"the coverage audit reads case identifiers only; refusing columns {sorted(extra)}")

    files = records_frame(records)
    if files["stem"].duplicated().any():
        raise ValueError("duplicate stems; resolve them with parse_archive before matching")
    to_physical = dict(zip(mapping["atcf_id"], mapping["physical_id"]))
    files["physical_id"] = files["atcf_id"].map(to_physical)

    direct = cases.merge(
        files[["atcf_id", "init_iso", "stem", "status", "rii_30_24", "basin"]].rename(columns={"basin": "file_basin"}),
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
            direct.loc[index, ["stem", "status", "rii_30_24", "file_basin"]] = [
                row["stem"], row["status"], row["rii_30_24"], row["basin"]
            ]
            direct.at[index, "match_method"] = "physical_id"

    used = set(direct["stem"].dropna())
    files["matched_case"] = files["stem"].isin(used)
    files["unmatched_reason"] = files.apply(_unmatched_reason, axis=1)
    return MatchResult(matched=direct, files=files)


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


def parse_archive(root: Path = ARCHIVE_DIR) -> tuple[list[stext.StextRecord], int]:
    """Parse every year directory, returning records and the number of duplicates dropped.

    The archive files a few stems under more than one year directory. A byte-identical
    copy is dropped, keeping the earliest directory; copies that differ fail, because
    choosing between two versions of operational guidance is not a parser decision.
    """
    records: list[stext.StextRecord] = []
    seen: dict[str, Path] = {}
    duplicates = 0
    for year in range(ARCHIVE_SEASONS[0], ARCHIVE_SEASONS[1] + 1):
        for path in sorted((root / str(year)).glob("*_ships.txt")):
            if path.name in seen:
                if path.read_bytes() != seen[path.name].read_bytes():
                    raise ValueError(f"{path.name} differs between {seen[path.name].parent.name} and {year}")
                duplicates += 1
                continue
            seen[path.name] = path
            records.append(stext.parse_file(path))
    return records, duplicates


def coverage_table(result: MatchResult) -> pd.DataFrame:
    """Per season and basin: eligible cases, files found, usable probabilities."""
    frame = result.matched.assign(
        with_file=result.matched["stem"].notna() & result.matched["status"].ne("empty"),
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


MATCHED_TABLE = config.DERIVED_DIR / "shipsrii_matched.parquet"
SCORED_PARTITIONS = ("validation", "locked_test")


def aligned(meta: pd.DataFrame, partition: str, table: Path | None = None) -> dict:
    """The matched SHIPS-RII probability for each case of `meta`, in `meta` order.

    `meta` holds the evaluator's `atcf_id`, `init_iso`, and `basin` for one partition.
    The matched table must hold exactly that partition's cases, or it was built from a
    different population and is refused. A case without a usable probability (no file,
    a sentinel, a zero-byte file) is NaN. `cross_basin` flags cases matched to a file
    issued under another basin than the case's own, usable or not; they are counted under
    the case basin and listed. Since 2026-10-27 a duplicated crossing case keeps the
    record for the basin the centre is in (`identity.BASIN_CHANGES`), so Bonnie (2022) and
    Otto (2016) eastern-Pacific cases are eastern-Pacific cases and match their own basin's
    guidance.
    """
    path = Path(table or MATCHED_TABLE)
    # Hash the bytes actually read, so the record names the exact table used even if
    # the file changes later in the session.
    raw = path.read_bytes()
    matched = pd.read_parquet(io.BytesIO(raw))
    matched = matched[matched["partition"] == partition]
    keys = meta[["atcf_id", "init_iso"]].astype(str).reset_index(drop=True)
    joined = keys.merge(matched, on=["atcf_id", "init_iso"], how="left", indicator=True)
    if len(matched) != len(keys) or len(joined) != len(keys) or (joined["_merge"] != "both").any():
        raise ValueError(f"{path} does not hold exactly the {partition} cases; rerun `tcri rii-coverage`")
    usable = joined["status"].eq("ok").to_numpy()
    probability = np.where(usable, joined["rii_30_24"].to_numpy(dtype=float), np.nan)
    case_basin = meta["basin"].astype(str).to_numpy()
    file_basin = joined["file_basin"].astype(object).to_numpy()
    cross = np.array([pd.notna(f) and f != b for f, b in zip(file_basin, case_basin)], dtype=bool)
    return {
        "probability": probability,
        "cross_basin": cross,
        "cross_basin_cases": [
            {"atcf_id": a, "init_iso": t, "basin": b, "file_basin": f, "usable": bool(u)}
            for a, t, b, f, u in zip(keys["atcf_id"][cross], keys["init_iso"][cross], case_basin[cross],
                                     file_basin[cross], usable[cross])
        ],
        "table": str(path),
        "table_sha256": hashlib.sha256(raw).hexdigest(),
    }
