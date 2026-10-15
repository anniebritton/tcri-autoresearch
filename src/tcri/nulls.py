"""Constrained null labels for the null-label control.

A null replicate replaces the real 30 kt labels with labels that keep the study's
label structure but carry no relationship to the predictors, so any locked-test gain a
search finds against them is a false claim (Freedman 1983; Ojala & Garriga 2010).

**Exchangeability blocks** (Winkler et al. 2014). Consecutive cases from one cyclone
share most of their outcome window, so cases are not exchangeable and are never
permuted individually. The block is the physical cyclone: its eligible cases in time
order, within one partition. Blocks are exchangeable only with other blocks in the
same stratum, and the permutation is a whole-block permutation of label sequences.

**Strata.** Each cyclone is described by five attributes:

* basin of its first eligible case;
* season group: before or from `config.MODERN_ERA_START`, the year CIRA's
  developmental analyses switch from CFSR to operational GFS;
* initial intensity class of its first eligible case: below 34 kt, 34-63 kt, 64 kt
  and above;
* sequence length class: number of eligible cases, cut at the quartiles of the
  fitting and validation cyclones' lengths; and
* event class: number of 30 kt events in the sequence, as none, one up to the median
  count among fitting and validation cyclones with any event, or more than that median.

The length and event cut points are estimated once, from fitting and validation rows
only (`freeze_strata`). Locked rows never enter that estimate. The intensity and
season cuts are fixed constants.

**Sparse-stratum merge rule.** A stratum must hold at least `MIN_BLOCKS` cyclones.
Within one partition, cyclones are grouped by the full five-attribute key; every
group of at least `MIN_BLOCKS` is final. The remaining cyclones are regrouped after
dropping event class, then intensity class, then season group, then length class,
each time keeping groups that reach `MIN_BLOCKS`. Whatever remains is grouped by basin
alone and kept whatever its size. Basin is never dropped, so each partition's event
count by basin is preserved exactly (the stratum of a basin-crossing cyclone is set by
its first case). The rule depends only on the partition's own cyclone attributes and
the frozen cut points.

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

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tcri import config

NULL_SEED = 20261016
NULL_REPLICATES = 20
MIN_BLOCKS = 5
INTENSITY_EDGES_KT = (34, 64)

STRATIFIERS = ("basin", "season_group", "intensity_class", "length_class", "event_class")
MERGE_LEVELS = (
    STRATIFIERS,
    ("basin", "season_group", "intensity_class", "length_class"),
    ("basin", "season_group", "length_class"),
    ("basin", "length_class"),
    ("basin",),
)


@dataclass(frozen=True)
class StrataSpec:
    length_edges: tuple[float, ...]
    event_edges: tuple[float, ...]


def cyclone_table(cases: pd.DataFrame) -> pd.DataFrame:
    """One row per (partition, physical cyclone): the attributes strata are built from."""
    ordered = cases.sort_values(["partition", "physical_id", "init_iso"])
    return ordered.groupby(["partition", "physical_id"], sort=True).agg(
        basin=("basin", "first"),
        season=("season", "first"),
        init_kt=("bt_vmax_init", "first"),
        length=("ri_label", "size"),
        events=("ri_label", "sum"),
    ).reset_index()


def freeze_strata(cases: pd.DataFrame) -> StrataSpec:
    """Estimate the length and event cut points from fitting and validation rows only."""
    open_rows = cases[cases["partition"].isin(config.OPEN_PARTITIONS)]
    cyclones = cyclone_table(open_rows)
    lengths = np.quantile(cyclones["length"], [0.25, 0.5, 0.75])
    positive = cyclones.loc[cyclones["events"] > 0, "events"]
    return StrataSpec(
        length_edges=tuple(float(edge) for edge in lengths),
        event_edges=(1.0, float(np.median(positive)) + 1.0),
    )


def assign_strata(cyclones: pd.DataFrame, spec: StrataSpec) -> pd.Series:
    """Apply the merge rule to one partition's cyclones; returns a stratum label per row."""
    attributes = pd.DataFrame(
        {
            "basin": cyclones["basin"],
            "season_group": np.where(cyclones["season"] >= config.MODERN_ERA_START, "modern", "early"),
            "intensity_class": np.digitize(cyclones["init_kt"], INTENSITY_EDGES_KT),
            "length_class": np.digitize(cyclones["length"], spec.length_edges, right=True),
            "event_class": np.digitize(cyclones["events"], spec.event_edges),
        },
        index=cyclones.index,
    )
    stratum = pd.Series(None, index=cyclones.index, dtype="object")
    for depth, level in enumerate(MERGE_LEVELS):
        pending = stratum.isna()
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
