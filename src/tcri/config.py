"""Canonical paths and study constants.

Every module resolves paths through this file so that no analysis code hard-codes a
location. Partition boundaries live here because they are protocol, not tuning.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = REPO_ROOT / "agu-26" / "data"
DEV_SHIPS_DIR = DATA_ROOT / "dev-ships"
HURDAT2_DIR = DATA_ROOT / "hurdat2"
DOCS_DIR = DATA_ROOT / "docs"
RT2026_DIR = DATA_ROOT / "rt2026"

DERIVED_DIR = DATA_ROOT / "derived"
REPORTS_DIR = REPO_ROOT / "agu-26" / "reports"
RUNS_DIR = REPO_ROOT / "runs"

DEV_SHIPS_FILES = {
    "AL": DEV_SHIPS_DIR / "lsdiaga_1982_2023_sat_ts_7day.txt",
    "EP": DEV_SHIPS_DIR / "lsdiage_1982_2023_sat_ts_7day.txt",
}

HURDAT2_FILES = {
    "AL": HURDAT2_DIR / "hurdat2-1851-2025-02272026.txt",
    "EP": HURDAT2_DIR / "hurdat2-nepac-1949-2025-02272026.txt",
}

# Chronological partitions. Bounds are inclusive season years.
PARTITIONS: dict[str, tuple[int, int]] = {
    "fit": (1982, 2015),
    "validation": (2016, 2020),
    "locked_test": (2021, 2023),
    "prospective": (2026, 2026),
}

# Partitions that candidate code and the agent may never observe, directly or through
# any returned statistic.
LOCKED_PARTITIONS = frozenset({"locked_test", "prospective"})

# Partitions the evaluator will materialize without an explicit unlock.
OPEN_PARTITIONS = frozenset({"fit", "validation"})

# Target definition: probability that maximum sustained wind rises by at least this
# many knots over the following outcome window.
RI_THRESHOLD_KT = 30
OUTCOME_WINDOW_H = 24

# Synoptic initialization hours.
SYNOPTIC_HOURS = (0, 6, 12, 18)

# Basins in the primary population.
PRIMARY_BASINS = ("AL", "EP")

# HURDAT2 status codes treated as tropical at initialization.
TROPICAL_STATUS = frozenset({"TD", "TS", "HU"})

# Aggregate score precision returned across the evaluator boundary.
SCORE_DECIMALS = 6

# `lsdiag` missing-value sentinel.
MISSING_SENTINEL = 9999
