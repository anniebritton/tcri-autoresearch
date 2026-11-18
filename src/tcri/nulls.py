"""Constrained null labels for the null-label control.

A null replicate replaces the observed 30 kt labels with labels reassigned between
cyclones, so that the reassigned labels are independent of the predictors apart from each
basin's event rate. A selected candidate that shows skill against the
per-basin base-rate reference on null locked-test labels is therefore a false claim
(Freedman 1983; Ojala & Garriga 2010).

**Unit of reassignment.** Consecutive cases from one cyclone share most of their
outcome window, so cases are not exchangeable and are never permuted individually.
Labels move as contiguous, time-ordered sequences taken from donor cyclones of the same
basin, within one partition, following the exchangeability-block idea of Winkler et al.
(2014). Because cyclones differ in length, a recipient usually receives parts of two or
more donor sequences rather than one donor's whole sequence (see below).

**Strata: basin only.** Blocks are exchanged only between cyclones of the same basin,
taken as the basin of each cyclone's first eligible case. A stratifier is admissible
only if the reference already conditions on it or candidate features cannot predict
it; basin passes the first test, because the base-rate reference is estimated per
basin. Exchanging labels across basins would give each basin the other's event rate,
and a candidate could then beat the per-basin reference by predicting basin alone.

Event class and initial-intensity class are not strata, because candidate features can
predict them; season group and sequence-length class are not strata, because they do not
change how predictable the reassigned labels are (docs/decision-log.md).

Basin is the basin of a cyclone's first eligible case. For the few cyclones that cross
from the Atlantic to the eastern Pacific, the base-rate reference uses each case's own
basin, so the per-basin event count by case basin is preserved only approximately for
those cyclones; it is preserved exactly by first-case basin. A basin with a single
cyclone in a partition would keep its real labels, so `generate` refuses that case.

**Unequal lengths: concatenate-and-cut alignment.** Within a basin, recipients are
taken in physical-identifier order and donors in a seeded random order. The donors'
time-ordered sequences are concatenated, and the result is cut into consecutive
pieces of the recipients' lengths. Each basin's event count in the partition is
preserved exactly. Because cyclones differ in length, most recipients receive a run
that spans a seam between two donors, so a cyclone's null sequence is usually
assembled from parts of two or more donor sequences; serial structure is kept within
each part. Whole-block exchangeability in the sense of Winkler et al. (2014) would
require blocks of equal length, which cyclones do not have.

**Seeds.** Replicate `r` of partition `p` draws from
`numpy.random.default_rng([NULL_SEED, r, index of p in config.PARTITIONS])`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tcri import config

NULL_SEED = 20261016
NULL_REPLICATES = 20
# Null-label replicates of the exploratory wide-memory arm (docs/decision-log.md,
# 2026-11-18): indices 100-104, drawn by the unchanged generator, so their seeds
# differ from those of the primary replicates 0-19 and no primary replicate is reused.
WIDE_MEMORY_NULL_REPLICATES = range(100, 105)


def valid_replicate(replicate: int) -> bool:
    return 0 <= replicate < NULL_REPLICATES or replicate in WIDE_MEMORY_NULL_REPLICATES


def cyclone_table(cases: pd.DataFrame) -> pd.DataFrame:
    """One row per (partition, physical cyclone): basin, first season, case count, event count."""
    ordered = cases.sort_values(["partition", "physical_id", "init_iso"])
    return ordered.groupby(["partition", "physical_id"], sort=True).agg(
        basin=("basin", "first"),
        season=("season", "first"),
        length=("ri_label", "size"),
        events=("ri_label", "sum"),
    ).reset_index()


def generate(cases: pd.DataFrame, replicate: int) -> pd.Series:
    """Null labels for one partition's cases, indexed like `cases`."""
    partitions = cases["partition"].unique()
    if len(partitions) != 1:
        raise ValueError("null labels are generated one partition at a time")
    partition = partitions[0]
    rng = np.random.default_rng([NULL_SEED, replicate, list(config.PARTITIONS).index(partition)])

    ordered = cases.sort_values(["physical_id", "init_iso"])
    groups = dict(list(ordered.groupby("physical_id", sort=True)["ri_label"]))
    cyclones = cyclone_table(cases)

    null = pd.Series(np.nan, index=cases.index)
    for basin, members in cyclones.groupby("basin", sort=True):
        recipients = sorted(members["physical_id"])
        if len(recipients) < 2:
            raise ValueError(f"{partition} has one {basin} cyclone; its labels cannot be reassigned")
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
