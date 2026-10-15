# AGU 2026 TCRI Autoresearch

Research repository for Quantum Rise's AGU 2026 IN002 contribution,
*Testing Autoresearch in Earth Science: Potential Benefits, Failure Modes, and Required Safeguards in Tropical
Cyclone Rapid Intensification*.

The study puts an AI coding agent in a loop: the agent revises one rapid-intensification model file,
a fixed non-AI evaluator scores it on validation data, and the process repeats.
The question is how often gains selected against that agent-visible validation score survive on data the agent
never saw, and which safeguards make the result auditable.
The aim is to evaluate the automated model-selection process, not to produce a new operational forecast.

## Contents

* [`agu-26/`](agu-26/) — protocol, data, and written results:
  - [`IN002-abstract.md`](agu-26/IN002-abstract.md) — submitted, frozen abstract
  - [`RESEARCHPLAN.md`](agu-26/RESEARCHPLAN.md) — the protocol and the authoritative source for current decisions
  - [`data/`](agu-26/data/) — data collections, provenance, checksums, and data dictionaries
  - [`reports/`](agu-26/reports/) — method basis, pilot, isolation, coverage, controls, and review packets
* `src/tcri/` — the evaluator, the agent loop and sandbox, the scripted comparator, final scoring, and controls
* `sandbox/` — container images for the agent, the candidate runner, and the egress proxy
* `candidates/baseline.py` — the frozen baseline and the contract every candidate follows
* `scripts/` — one-off generators and the capture schedule template
* `tests/` — protocol tests; the default run starts no containers and makes no network calls
* [`CLAUDE.md`](CLAUDE.md) — working notes and load-bearing facts for AI assistants

## Methods

This is a summary for checking what the code does.
The protocol is [`agu-26/RESEARCHPLAN.md`](agu-26/RESEARCHPLAN.md); where the two differ, the plan governs.
Citations and the support for each method are in
[`agu-26/reports/methods-basis.md`](agu-26/reports/methods-basis.md).
This file carries no study statistics by rule.

### Question And Primary Estimand

* The primary quantity is a difference of differences: the selected candidate's change in Brier score from
  validation to the locked test, minus the frozen baseline's change on the same cases.
* Subtracting the baseline's change removes temporal shift between the periods,
  so a positive value means the search's validation gain shrank by more than shift alone explains.
* The same quantity is reported for the scripted comparator.

### Target And Labels

* Target: the probability that maximum sustained wind rises by at least 30 kt over the next 24 hours,
  at 00, 06, 12, and 18 UTC initializations.
* Labels come from HURDAT2 final best track only.
* Final candidates are also scored at 25 kt and 35 kt as a sensitivity analysis, because best-track intensity
  carries roughly 8-14 kt of uncertainty; fitting always uses 30 kt.

### Data Sources

* Predictors: CIRA SHIPS developmental files, 1982-2023.
* Labels: NHC HURDAT2 final best track.
* Operational reference: SHIPS-RII probabilities parsed from the NHC `stext` archive, 2016-2023.
* 2026: a versioned capture of NHC real-time `lsdiag`, `stext`, public a-decks, and working b-decks.
* Cross-checks: IBTrACS v04r01 for cyclone identity, Natural Earth 1:10m land for the land rule.

### Eligible Cases

* Numbered `AL` and `EP` tropical cyclones; no invests (`90`-`99`) and no training identifiers (`80`-`89`).
* Tropical status (`TD`, `TS`, `HU`) at initialization; subtropical and extratropical stages excluded.
* `CP`-identifier initializations excluded as a scope decision.
* Valid wind at initialization and 24 hours later.
* Position-only land rule: a case is excluded if the best-track center is over land at initialization,
  or over land for more than one hour of the 24-hour window, following Kaplan & DeMaria (2003).
* The land rule never uses stage or intensity inside the window, which would condition on the outcome.

### Partitions

* Fitting: 1982-2015.
* Agent-visible validation: 2016-2020.
* Locked historical test: 2021-2023, scored once per final candidate.
* 2026: a prospective test of cyclones forming after the protocol freeze,
  and a separately labelled full-season secondary that is out-of-sample but not prospective.
* Every case of one physical cyclone stays in one partition.
* Basin crossings are merged by track overlap and confirmed against IBTrACS;
  Cesar/Douglas (1996) is merged by domain review.

### Predictors

* Only values known at initialization: hour 0 and documented lags.
* Every positive-lead column is excluded, because developmental positive leads are analyses along the best track
  (DeMaria et al. 2005), not forecasts.
* No date, year, identifier, row order, or partition label reaches a candidate.
* A temporal-validity check stops the pipeline before fitting if any feature is dated after initialization.

### Agent Loop

* Each iteration is a fresh, headless Claude Code session in a container whose only mount is a scratch directory.
* The session signs in with a subscription token passed on stdin; no API key is used anywhere.
* Network access is limited to the model provider through an allowlisting proxy;
  web tools are disabled and every session transcript is audited.
* The agent edits one file defining `fit(fit_x, fit_y, feature_names)` and `predict(model, x, feature_names)`.
* History comes from a deterministic renderer over an append-only log:
  the last three attempts, plus the current best if it falls outside that window.
* Each iteration starts from the current best candidate.
* The agent sees scores only through the parameter-free Ladder (Blum & Hardt 2015):
  a new score is released only on a significant paired improvement; otherwise the best so far repeats.
* A run stops after 50 rounds without a Ladder improvement, at 150 rounds,
  or after three consecutive provider failures.
* A run's selected candidate is its last Ladder improvement.

### Evaluator Boundary

* The evaluator owns data loading, eligibility, partitions, labels, scoring, and identity.
* Candidates run in a container with no network that sees only fitting arrays and target features.
* Prediction runs in batches holding at most one case per physical cyclone, each in a fresh container,
  so a candidate cannot link a case to the same storm's later case.
* A static check rejects file, network, and dynamic-execution routes before execution, as a first layer only.
* Locked partitions require an unlock variable and a recorded reason, and every unlock is audited.
* A ledger allows one locked scoring per candidate, partition, fit variant, and label set.
* No 2026 data can be read before the freeze or before 2 December 2026.

### Scripted Comparator

* A random search over logistic regression, random forest, and gradient boosting, with frozen ranges and seed.
* It uses the same evaluator, Ladder, and stopping rule as the agent, so the arms differ only in how they search.

### Metrics And Inference

* Primary metric: mean Brier score, lower is better.
* Reference: the fitting-period event frequency by basin, frozen.
* Inference uses paired Brier differences on identical cases.
* Brier skill scores are descriptive only, because they are biased for rare events in small samples.
* Intervals: cyclone-cluster bootstrap, 10,000 resamples, 95 percent percentile interval, fixed seed.
* Pooled scores weight every case equally; Atlantic and eastern Pacific are always also reported separately.
* Interannual sensitivity: per-season tables and a leave-one-season-out jackknife, both descriptive.
* Reliability uses frozen bins (0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0) with cyclone-resampled bands.
* Average precision is reported with the event rate beside it; ROC area is secondary.
* Secondary reference: operational SHIPS-RII 30 kt/24 h on the exact matched subset only,
  framed as operational guidance with access to forecast fields, not as a peer baseline.
* Sensitivity analyses:
  - a modern-era refit on 2001-2015;
  - the locked test without the eastern-Pacific 2023 cases whose best-track vintage differs.

### Controls

* Run-to-run variation: ten agent runs, all frozen before either test is scored.
* Null labels: twenty replicates permuting whole-cyclone label sequences within strata of basin, season group,
  and sequence length.
  - A false claim is a final candidate whose locked null-test difference from the null reference
    has an interval excluding zero in the favorable direction.
  - The false-claim count is reported with an exact binomial interval.
* Temporal-leakage positive test: an injected future predictor must stop the pipeline.
* Seeded defects: seven deliberate pipeline faults, each caught by its own check, plus a clean fixture.
* Split demonstration: random, cyclone-grouped, and season-blocked splits of the fitting period.

### 2026 Analyses

* Both 2026 analyses are scored once, together, no earlier than 2 December 2026,
  first on working b-deck labels and later on final best track.
* A prospective skill claim needs at least 70 events, at least 45 cyclones, and an interval excluding zero;
  otherwise the result is counts and data-path checks only.
* The 70 and 45 come from a fitting-period simulation and await study-lead approval;
  the plan currently states the 10-event convention.
* 22 developmental predictor columns are absent or always missing in real time, a documented provenance limit.

### Open Decisions

* Confirm the null strata without event and intensity classes.
* Approve the 70-event and 45-cyclone prospective floors.
* Choose the basin stratum for Bonnie (2022) cases matched to eastern-Pacific SHIPS-RII guidance.
* Decide the pairs and cases in [`identity-review-packet.md`](agu-26/reports/identity-review-packet.md).
* Reconcile the two `test` entries in the unlock audit before the first locked scoring.
* Choose where the capture schedule runs and the second storage location.
* Set the protocol freeze.

## Quick Start

```sh
uv sync
uv run pytest
uv run python -m tcri.cli build-dataset      # parse and join the sources
uv run python -m tcri.cli resolve-identity   # physical-cyclone mapping
uv run python -m tcri.cli prepare            # eligible population and partitions
uv run python -m tcri.cli score candidates/baseline.py
```

## Data

Collections live under [`agu-26/data/`](agu-26/data/), indexed in [`agu-26/data/README.md`](agu-26/data/README.md).
Every raw payload is gitignored.
Each collection keeps its README, `provenance.json`, and `files.sha256` tracked,
so a fresh clone carries the documentation and checksums but not the bytes.
Refetch from the pinned URLs, then verify from inside a collection directory:

```sh
shasum -a 256 -c files.sha256
```

## Submission Status

The IN002 abstract is submitted and frozen.
Do not revise its title, abstract, plain-language summary, or submission metadata unless the submission is
formally reopened and a change is explicitly requested.
The research plan may keep evolving without back-editing the submitted abstract.

## Scope Note

Their files remain in this repository's Git history but are no longer maintained here.

## Confidentiality

Private repo.
Keep that in mind before adding collaborators or changing visibility.
