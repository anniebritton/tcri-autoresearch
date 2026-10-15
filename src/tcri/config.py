"""Canonical paths and study constants.

Every module resolves paths through this file so that no analysis code hard-codes a
location. Partition boundaries live here because they are protocol, not tuning.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = REPO_ROOT / "agu-26" / "data"
DEV_SHIPS_DIR = DATA_ROOT / "dev-ships"
HURDAT2_DIR = DATA_ROOT / "hurdat2"
DOCS_DIR = DATA_ROOT / "docs"
RT2026_DIR = DATA_ROOT / "rt2026"
IBTRACS_DIR = DATA_ROOT / "ibtracs"
LANDMASK_DIR = DATA_ROOT / "landmask"
LANDMASK_SHAPEFILE = LANDMASK_DIR / "ne_10m_land.shp"
IBTRACS_FILES = ("ibtracs.NA.list.v04r01.csv", "ibtracs.EP.list.v04r01.csv")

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

# Sensitivity thresholds for scoring final candidates. Best-track intensity carries
# roughly 8-14 kt of uncertainty per fix (Landsea & Franklin 2013), large against a
# 30 kt difference. Candidates are fitted on the 30 kt labels only; these change
# nothing but the scoring labels.
SENSITIVITY_THRESHOLDS_KT = (25, 35)
OUTCOME_WINDOW_H = 24

# Synoptic initialization hours.
SYNOPTIC_HOURS = (0, 6, 12, 18)

# Basins in the primary population.
PRIMARY_BASINS = ("AL", "EP")

# HURDAT2 status codes treated as tropical at initialization.
TROPICAL_STATUS = frozenset({"TD", "TS", "HU"})

# Aggregate score precision returned across the evaluator boundary.
#
# The score is a channel, not just a number. Brier expands to
# mean(p^2) - 2*mean(p*y) + mean(y), so each query returns a chosen linear functional
# of the validation labels. At six decimals that is roughly twenty bits per query: a
# measured probe recovered 160 individual labels, all correct, in 21 queries, and a
# 150-iteration run would expose a large share of the 3,077 validation outcomes.
#
# Four decimals still separates candidates far below the differences that matter here
# (the pilot's full score range was 0.066 to 0.181) while narrowing the channel.
# Rounding alone does not close it; a determined extractor can average across queries.
# Closing it fully needs a query budget and monitoring for probe-shaped submissions,
# which is a freeze-gate item.
SCORE_DECIMALS = 4

# Seed for the fixed validation row permutation. Recorded because scoring must stay
# reproducible; see Evaluator.shuffled_validation for why the order is scrambled.
VALIDATION_SHUFFLE_SEED = 20260819

# Environment variable that must carry a non-empty justification before any locked
# partition can be materialized. A keyword argument is not an access control: the
# agent can read the source that defines it.
UNLOCK_ENV_VAR = "TCRI_UNLOCK_LOCKED_PARTITION"

# The unlock audit trail lives outside the repository on purpose. Inside it, it would
# sit in the agent's own working directory, where the audited party could read the
# mechanism and delete the record of using it. Outside is still not sufficient — a
# real trail is append-only or on a second machine — but it is not self-defeating.
UNLOCK_AUDIT_PATH = Path(
    os.environ.get("TCRI_UNLOCK_AUDIT_PATH", Path.home() / ".tcri" / "unlock-audit.jsonl")
)

# `lsdiag` missing-value sentinel.
MISSING_SENTINEL = 9999

# ------------------------------------------------------------------ sandbox
#
# The agent arm runs a headless coding agent in a container. These values are part of
# the protocol record; see agu-26/reports/agent-isolation.md.

SANDBOX_DIR = REPO_ROOT / "sandbox"

# Scratch space the containers mount. It sits outside the repository, so nothing under
# the study tree is ever a mount source, and under the home directory, which is what
# colima shares into its VM by default.
SANDBOX_SCRATCH_ROOT = Path(os.environ.get("TCRI_SCRATCH_ROOT", Path.home() / ".tcri" / "scratch"))

SANDBOX_IMAGES = {
    "agent": "tcri-agent:chunk1",
    "runner": "tcri-runner:chunk1",
    "egress": "tcri-egress:chunk1",
}
SANDBOX_NETWORK = "tcri-agent-net"
SANDBOX_EGRESS_CONTAINER = "tcri-egress"
SANDBOX_EGRESS_PORT = 8888

# Pinned agent model. A dated snapshot is recorded per attempt from the transcript,
# because an alias can resolve to different snapshots over time.
AGENT_MODEL = "claude-opus-5-5"

# The subscription token for the headless agent. Read from the environment, else from
# this file, which is kept outside the repository with owner-only permissions.
AGENT_TOKEN_ENV_VAR = "CLAUDE_CODE_OAUTH_TOKEN"
AGENT_TOKEN_PATH = Path.home() / ".tcri" / "oauth-token"

# Per-session limits for the agent container.
AGENT_TIMEOUT_SECONDS = 1200
AGENT_MEMORY = "4g"
AGENT_CPUS = "2"

# Per-candidate limits for the scoring container.
RUNNER_CPUS = "4"

# Shape of the synthetic smoke-test fixture. Its values are random draws and carry no
# study information; only the column count matches the real bundle.
SMOKE_FIT_ROWS = 2000
SMOKE_VAL_ROWS = 500
SMOKE_SEED = 20261014
