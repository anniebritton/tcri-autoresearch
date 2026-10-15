"""Constrained null labels for the null-label control.

A null replicate replaces the real 30 kt labels with labels that keep the study's
label structure but carry no relationship to the predictors, so any locked-test gain a
search finds against them is a false claim (Freedman 1983; Ojala & Garriga 2010).

**Exchangeability blocks** (Winkler et al. 2014). Consecutive cases from one cyclone
share most of their outcome window, so cases are not exchangeable and are never
permuted individually. The block is the physical cyclone: its eligible cases in time
order, within one partition. Blocks are exchangeable only with other blocks in the
same stratum, and the permutation is a whole-block permutation of label sequences.

**Strata.** Each cyclone is described by three attributes:

* basin of its first eligible case;
* season group: before or from `config.MODERN_ERA_START`, the year CIRA's
  developmental analyses switch from CFSR to operational GFS; and
* sequence length class: number of eligible cases, cut at the quartiles of the
  fitting and validation cyclones' lengths.

A stratifier is safe only if the reference already conditions on it or candidate
features cannot predict it. Basin passes the first test; season group and length are
weakly predictable and length keeps the seams below rare. Event class (the cyclone's
own event count) and initial-intensity class were dropped on 2026-10-15 after a
review showed they left learnable signal: a gradient-boosted model fitted on null
fitting labels reached validation AUC near 0.63 under them.

The length cut points are estimated once, from fitting and validation rows only
(`freeze_strata`). Locked rows never enter that estimate.

**Sparse-stratum merge rule.** A stratum must hold at least `MIN_BLOCKS` cyclones.
Within one partition, cyclones are grouped by the full key; every group of at least
`MIN_BLOCKS` is final. The remaining cyclones are regrouped after dropping season
group, then length class, each time keeping groups that reach `MIN_BLOCKS`. Whatever
remains is grouped by basin alone and kept whatever its size. Basin is never dropped,
so each partition's event count by basin is preserved exactly, a basin-crossing
cyclone counting in the basin of its first case. The rule depends only on the
partition's own cyclone attributes and the frozen cut points.

**Unequal lengths: concatenate-and-cut alignment.** Within a stratum, recipients are
taken in physical-identifier order and donors in a seeded random order. The donors'
time-ordered sequences are concatenated, and the result is cut into consecutive
pieces of the recipients' lengths. When every length in the stratum is equal this is
exactly a whole-block permutation. When lengths differ, each donor sequence stays
intact and contiguous in the concatenation, and each recipient receives one
contiguous run of it, which may span a seam between two donors. The stratum's event
count is preserved exactly; per-cyclone serial structure is preserved except at
seams. Strata by exact length would preserve blocks perfectly but leave long-lived,
event-rich cyclones as singletons that keep their real labels.

**Seeds.** Replicate `r` of partition `p` draws from
`numpy.random.default_rng([NULL_SEED, r, index of p in config.PARTITIONS])`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tcri import config

NULL_SEED = 20261016
NULL_REPLICATES = 20
MIN_BLOCKS = 5

MERGE_LEVELS = (
    ("basin", "season_group", "length_class"),
    ("basin", "length_class"),
    ("basin",),
)


@dataclass(frozen=True)
class StrataSpec:
    length_edges: tuple[float, ...]


def cyclone_table(cases: pd.DataFrame) -> pd.DataFrame:
    """One row per (partition, physical cyclone): the attributes strata are built from."""
    ordered = cases.sort_values(["partition", "physical_id", "init_iso"])
    return ordered.groupby(["partition", "physical_id"], sort=True).agg(
        basin=("basin", "first"),
        season=("season", "first"),
        length=("ri_label", "size"),
        events=("ri_label", "sum"),
    ).reset_index()


def freeze_strata(cases: pd.DataFrame) -> StrataSpec:
    """Estimate the length cut points from fitting and validation rows only."""
    open_rows = cases[cases["partition"].isin(config.OPEN_PARTITIONS)]
    cyclones = cyclone_table(open_rows)
    lengths = np.quantile(cyclones["length"], [0.25, 0.5, 0.75])
    return StrataSpec(length_edges=tuple(float(edge) for edge in lengths))


def assign_strata(cyclones: pd.DataFrame, spec: StrataSpec) -> pd.Series:
    """Apply the merge rule to one partition's cyclones; returns a stratum label per row."""
    attributes = pd.DataFrame(
        {
            "basin": cyclones["basin"],
            "season_group": np.where(cyclones["season"] >= config.MODERN_ERA_START, "modern", "early"),
            "length_class": np.digitize(cyclones["length"], spec.length_edges, right=True),
        },
        index=cyclones.index,
    )
    stratum = pd.Series(None, index=cyclones.index, dtype="object")
    for depth, level in enumerate(MERGE_LEVELS):
        pending = stratum.isna()
        if not pending.any():
            break
        keys = attributes.loc[pending, list(level)].astype(str).agg("|".join, axis=1)
        last = depth == len(MERGE_LEVELS) - 1
        final = keys[last | (keys.map(keys.value_counts()) >= MIN_BLOCKS)]
        stratum[final.index] = f"L{depth}:" + final
    return stratum


def generate(cases: pd.DataFrame, spec: StrataSpec, replicate: int) -> pd.Series:
    """Null labels for one partition's cases, indexed like `cases`."""
    partitions = cases["partition"].unique()
    if len(partitions) != 1:
        raise ValueError("null labels are generated one partition at a time")
    partition = partitions[0]
    rng = np.random.default_rng([NULL_SEED, replicate, list(config.PARTITIONS).index(partition)])

    ordered = cases.sort_values(["physical_id", "init_iso"])
    groups = dict(list(ordered.groupby("physical_id", sort=True)["ri_label"]))
    cyclones = cyclone_table(cases)
    cyclones["stratum"] = assign_strata(cyclones, spec)

    null = pd.Series(np.nan, index=cases.index)
    for _, members in cyclones.groupby("stratum", sort=True):
        recipients = sorted(members["physical_id"])
        donors = [recipients[i] for i in rng.permutation(len(recipients))]
        ring = np.concatenate([groups[pid].to_numpy() for pid in donors])
        cuts = np.cumsum([len(groups[pid]) for pid in recipients])[:-1]
        for pid, piece in zip(recipients, np.split(ring, cuts)):
            null[groups[pid].index] = piece
    return null


def assert_log_matches(log_path: Path, null_replicate: int | None) -> None:
    """Refuse to append a run to a log holding records of a different label set.

    A null attempt and a real one are otherwise indistinguishable in an append-only
    log. Records written before this field existed count as real-label records.
    """
    if not log_path.exists():
        return
    for line in log_path.read_text().splitlines():
        if line.strip() and json.loads(line).get("null_replicate") != null_replicate:
            raise RuntimeError(
                f"{log_path} holds records for a different label set than null_replicate={null_replicate}; "
                "use a separate workdir"
            )
