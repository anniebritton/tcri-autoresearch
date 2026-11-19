"""Canonical paths and study constants.

Every module resolves paths through this file so that no analysis code hard-codes a
location. Partition boundaries live here because they are protocol, not tuning.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = REPO_ROOT / "data"
DEV_SHIPS_DIR = DATA_ROOT / "dev-ships"
HURDAT2_DIR = DATA_ROOT / "hurdat2"
CAPTURE2026_DIR = DATA_ROOT / "capture2026"
IBTRACS_DIR = DATA_ROOT / "ibtracs"
LANDMASK_DIR = DATA_ROOT / "landmask"
LANDMASK_SHAPEFILE = LANDMASK_DIR / "ne_10m_land.shp"
IBTRACS_FILES = ("ibtracs.NA.list.v04r01.csv", "ibtracs.EP.list.v04r01.csv")

DERIVED_DIR = DATA_ROOT / "derived"
RUNS_DIR = REPO_ROOT / "runs"

DEV_SHIPS_FILES = {
    "AL": DEV_SHIPS_DIR / "lsdiaga_1982_2023_sat_ts_7day.txt",
    "EP": DEV_SHIPS_DIR / "lsdiage_1982_2023_sat_ts_7day.txt",
}

HURDAT2_FILES = {
    "AL": HURDAT2_DIR / "hurdat2-1851-2025-02272026.txt",
    "EP": HURDAT2_DIR / "hurdat2-nepac-1949-2025-02272026.txt",
}

# Chronological partitions of the developmental record. Bounds are inclusive season
# years. The 2026 partitions are not season ranges; see REALTIME_PARTITIONS.
PARTITIONS: dict[str, tuple[int, int]] = {
    "fit": (1982, 2015),
    "validation": (2016, 2020),
    "locked_test": (2021, 2023),
}

# The two 2026 analyses, built from the real-time path rather than the developmental
# record. `full_season_2026` is every eligible 2026 case; `prospective` is the subset of
# cases from cyclones whose genesis follows PROSPECTIVE_BOUNDARY_UTC. They are reported
# separately and never merged.
REALTIME_PARTITIONS = ("full_season_2026", "prospective")

# Partitions that candidate code and the agent may never observe, directly or through
# any returned statistic.
LOCKED_PARTITIONS = frozenset({"locked_test", "prospective", "full_season_2026"})

# Protocol-freeze decision time, ISO UTC, set at the freeze (docs/decision-log.md, 2026-11-05);
# no 2026 case can be scored while it is unset. Never backdate it.
PROSPECTIVE_FREEZE_UTC: str | None = "2026-11-05T22:00:00Z"

# Prospective boundary, ISO UTC: the end of the training-data cutoff month of AGENT_MODEL
# (June 2026 for claude-opus-5-5, per the "Training data cutoff" in Anthropic's Claude Opus 5.5
# model overview). A cyclone is prospective only if its genesis follows
# this time, so the agent's model cannot have seen it or its outcomes in training.
# Decided 2026-10-27 (docs/decision-log.md); it changes only if AGENT_MODEL changes.
PROSPECTIVE_BOUNDARY_UTC: str | None = "2026-07-01T00:00:00Z"

# Last eligible 2026 initialization, so its 24 h outcome occurs by 30 November 18 UTC.
LAST_ELIGIBLE_INIT_UTC = "2026-11-29T18:00:00Z"

# No 2026 score of any kind before this time, and none before the protocol freeze
# (docs/protocol.md, "Prospective Procedure" and "2026 Season Handling").
EARLIEST_2026_SCORING_UTC = "2026-12-02T00:00:00Z"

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

# ------------------------------------------------- frozen analysis choices
#
# Decided by Annie Britton, 2026-10-15, before any locked outcome was viewed. See
# docs/protocol.md, "Decisions Of 2026-10-15".

# Reliability-diagram bin edges: resolution where rare-event forecasts sit.
RELIABILITY_BIN_EDGES = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0)

# Cyclone-cluster bootstrap for paired Brier differences: 95 percent percentile interval.
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261015
INTERVAL_LEVEL = 0.95

# Modern-era subset: fit on fitting seasons from this year, when CIRA's developmental
# atmospheric predictors switch from CFSR reanalysis to operational GFS analyses.
MODERN_ERA_START = 2001

# Prospective floors are set so the expected cyclone-cluster interval half-width on the
# paired Brier difference is at most this; the 10-event floor is a declared convention.
PROSPECTIVE_TARGET_HALF_WIDTH = 0.01
PROSPECTIVE_MIN_EVENTS = 10

# Floors from the fitting-period subsampling simulation (`tcri floor-simulation`;
# docs/protocol.md, "2026 Season Handling"): the smallest grid points from which the expected
# half-width is below PROSPECTIVE_TARGET_HALF_WIDTH by more than two Monte Carlo
# standard errors under each of three simulation seeds. A skill claim needs both; the
# declared 10-event convention is far weaker than the simulated event floor.
PROSPECTIVE_SIMULATED_MIN_EVENTS = 70
PROSPECTIVE_MIN_CYCLONES = 45

# Every search run, agent, null, or scripted: at most this many rounds, stopping early
# after this many consecutive rounds without a Ladder improvement.
MAX_ROUNDS = 150
PATIENCE_ROUNDS = 50

# Synoptic initialization hours.
SYNOPTIC_HOURS = (0, 6, 12, 18)

# Basins in the primary population.
PRIMARY_BASINS = ("AL", "EP")

# HURDAT2 status codes treated as tropical at initialization.
TROPICAL_STATUS = frozenset({"TD", "TS", "HU"})

# Decimals of logged and reference scores. Released scores are rounded; rounding does
# not bound the label channel, the Ladder does (docs/safeguards.md).
SCORE_DECIMALS = 4

# Seed for assigning target cases to prediction batches and ordering rows within each
# batch. Recorded because scoring must stay reproducible; see `evaluator.cyclone_batches`
# for why candidates predict in batches of at most one case per cyclone.
PREDICT_BATCH_SEED = 20260819

# Prediction batches run concurrently, each in its own process or container.
PREDICT_WORKERS = 6

# Predictor-dependence measure (`tcri.artifacts.predictors_used`): fitting-partition rows
# sampled, and the seed for the sample and the column permutations.
ARTIFACT_SAMPLE_ROWS = 300
ARTIFACT_SEED = 20261105

# Permutation importance (`tcri.artifacts.permutation_importance`, decisions of 2026-11-09 and
# 2026-11-19): fit on fitting-partition seasons through this one, score the later fitting seasons.
IMPORTANCE_LAST_FIT_SEASON = 2010
IMPORTANCE_PERMUTATIONS = 5
# Versions of each target case per prediction batch: 2 + 141 * 5 versions in about 178 batches of
# about 12,000 rows, so a candidate's prediction memory is not tested at a batch size far beyond scoring's.
IMPORTANCE_VERSIONS_PER_BATCH = 4
# The two unchanged copies of the target cases must agree to this absolute tolerance.
IMPORTANCE_COPY_TOLERANCE = 1e-9
# Fit and prediction each get this much wall time; the prediction phase covers every version.
IMPORTANCE_TIMEOUT_SECONDS = 3600

# Environment variable that must carry a non-empty justification before any locked
# partition can be materialized. A keyword argument is not an access control: the
# agent can read the source that defines it.
UNLOCK_ENV_VAR = "TCRI_UNLOCK_LOCKED_PARTITION"

# The unlock audit trail lives outside the repository on purpose. Inside it, it would
# sit in the agent's own working directory, where the audited party could read the
# mechanism and delete the record of using it. Outside is still not sufficient (a
# real trail is append-only or on a second machine), but it is not self-defeating.
UNLOCK_AUDIT_PATH = Path(
    os.environ.get("TCRI_UNLOCK_AUDIT_PATH", Path.home() / ".tcri" / "unlock-audit.jsonl")
)

# ------------------------------------------------------------ 2026 capture
#
# The four NHC ATCF real-time sources the protocol requires, and the filenames kept
# from each: 2026 Atlantic, eastern-Pacific, and central-Pacific files only.
CAPTURE_BASE_URL = "https://ftp.nhc.noaa.gov/atcf/"
CAPTURE_SOURCES = {
    "lsdiag": r"^26\d{6}(AL|EP|CP)\d{2}26_lsdiag\.dat$",
    "stext": r"^26\d{6}(AL|EP|CP)\d{2}26_ships\.txt$",
    "aid_public": r"^a(al|ep|cp)\d{2}2026\.dat\.gz$",
    "btk": r"^b(al|ep|cp)\d{2}2026\.dat$",
}

# `lsdiag` missing-value sentinel.
MISSING_SENTINEL = 9999

# ------------------------------------------------------------------ sandbox
#
# The agent arm runs a headless coding agent in a container. These values are part of
# the protocol record; see docs/safeguards.md.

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
# Arms an agent run can belong to. `primary` is the preregistered agent arm and uses
# SANDBOX_IMAGES. `wide-memory` is the exploratory post-freeze arm declared on
# 2026-11-18 (docs/decision-log.md): LightGBM, XGBoost, CatBoost, and statsmodels are
# importable in its agent and runner images (`sandbox/Dockerfile.wide`, built on the
# primary images), and every session sees one entry for every prior attempt
# (`agent_loop.render_full_history`). It shares the egress proxy.
ARMS = ("primary", "wide-memory")
ARM_SANDBOX_IMAGES = {
    "primary": SANDBOX_IMAGES,
    "wide-memory": {
        "agent": "tcri-agent-wide:chunk1",
        "runner": "tcri-runner-wide:chunk1",
        "egress": SANDBOX_IMAGES["egress"],
    },
}
# The wide-memory arm's declared stopping rule: at most this many attempts, ending after
# this many consecutive rounds without a Ladder improvement.
WIDE_MEMORY_MAX_ROUNDS = 50
WIDE_MEMORY_PATIENCE_ROUNDS = 10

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

# Interpreter hash seed for every candidate process, so fit and each prediction batch
# iterate sets of strings in one order and a refit reproduces the scored model. The
# runner image sets the same value (`sandbox/Dockerfile`); the generator seed is
# `candidate_runner.SEED`.
RUNNER_HASH_SEED = "0"

# Shape of the synthetic smoke-test fixture. Its values are random draws and carry no
# study information; only the column count matches the real bundle.
SMOKE_FIT_ROWS = 2000
SMOKE_VAL_ROWS = 500
SMOKE_SEED = 20261014
