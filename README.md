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

* [`agu-26/`](agu-26/): protocol, data, and written results
  - [`IN002-abstract.md`](agu-26/IN002-abstract.md): submitted, frozen abstract
  - [`RESEARCHPLAN.md`](agu-26/RESEARCHPLAN.md): the protocol and the authoritative source for current decisions
  - [`data/`](agu-26/data/): data collections, provenance, checksums, and data dictionaries
  - [`reports/`](agu-26/reports/): method basis, pilot, isolation, coverage, controls, and review packets
* `src/tcri/`: the evaluator, the agent loop and sandbox, the scripted comparator, final scoring, and controls
* `sandbox/`: container images for the agent, the candidate runner, and the egress proxy
* `candidates/baseline.py`: the frozen baseline and the contract every candidate follows
* `scripts/`: one-off generators and the capture schedule template
* `tests/`: protocol tests; the default run starts no containers and makes no network calls
* [`CLAUDE.md`](CLAUDE.md): working notes and load-bearing facts for AI assistants

## Methods

The authoritative protocol is [`agu-26/RESEARCHPLAN.md`](agu-26/RESEARCHPLAN.md),
and the verified basis for each method, with full references, is in
[`agu-26/reports/methods-basis.md`](agu-26/reports/methods-basis.md).

### Study Design

This study examines whether improvements that an autonomous coding agent finds by repeatedly querying a validation
score persist when the selected model is evaluated on data the agent never saw.
The prediction task is tropical cyclone rapid intensification (RI), chosen because it offers a rare-event probability
target, a long and well-documented predictor record, and an operational forecast product for comparison.
Two search processes are compared under identical conditions: an agent arm, in which a headless Claude Code session
revises a single candidate model file at each iteration, and a scripted arm, in which a fixed random search draws
from conventional model families.
Both arms receive the same feedback from the same evaluator, and the candidate each arm selects is scored once,
after selection, on a locked historical test period.

The primary estimand is a difference of differences.
For the candidate each arm selects, the change in mean Brier score from the agent-visible validation period to the
locked test period is computed, and the same change is computed for a frozen baseline model on identical cases;
the estimand is the selected candidate's change minus the baseline's change.
Subtracting the baseline's change is necessary because the two periods differ in climate, observing systems, and
analysis products, and a raw validation-to-test gap would combine that temporal shift with any overfitting caused by
repeated validation queries (Recht et al., 2019).
A positive value therefore indicates that the selected candidate's validation gain shrank on the locked test by more
than the shift between periods explains.

### Data

Predictors come from the Cooperative Institute for Research in the Atmosphere (CIRA) developmental files for the
Statistical Hurricane Intensity Prediction Scheme (SHIPS), covering the North Atlantic and eastern North Pacific from
1982 to 2023 (DeMaria & Kaplan, 1999; DeMaria et al., 2005).
Outcome labels come exclusively from the National Hurricane Center (NHC) HURDAT2 final best track
(Landsea & Franklin, 2013).
Operational SHIPS Rapid Intensification Index (SHIPS-RII) probabilities for 2016-2023 are parsed from the NHC `stext`
message archive and used as a secondary reference (Kaplan et al., 2010).
For the 2026 season, real-time SHIPS input files (`lsdiag`), SHIPS text output (`stext`), public a-decks, and working
best-track b-decks are captured from the NHC Automated Tropical Cyclone Forecasting (ATCF) server, retaining every
distinct version of each file.
Two further sources are used only as checks: International Best Track Archive for Climate Stewardship (IBTrACS)
v04r01 storm identifiers confirm the physical-cyclone mapping (Knapp et al., 2010), and Natural Earth 1:10m land
polygons define land for the eligibility rule.
Each collection is pinned by source URL, retrieval time, and SHA-256 checksum.

### Prediction Target and Case Selection

The target is the probability that maximum sustained wind increases by at least 30 kt over the 24 hours following a
00, 06, 12, or 18 UTC initialization.
This is the conventional RI threshold, derived as approximately the 95th percentile of Atlantic 24-h intensity change
(Kaplan & DeMaria, 2003) and applied to both basins in the operational index (Kaplan et al., 2010).
Because best-track intensity carries roughly 8-14 kt of uncertainty per fix (Landsea & Franklin, 2013;
Torn & Snyder, 2012), which is large relative to a 30 kt change, final candidates are also scored against 25 kt and
35 kt thresholds as a sensitivity analysis, while all fitting uses the 30 kt labels.

Eligible cases are initializations of numbered Atlantic (`AL`) and eastern Pacific (`EP`) tropical cyclones with
tropical status (TD, TS, or HU) at initialization and valid best-track wind both at initialization and 24 hours later.
Invests, internal training systems, subtropical and extratropical stages, and central Pacific (`CP`) identifiers are
excluded.
A position-only land rule follows Kaplan and DeMaria (2003): best-track positions are interpolated every ten minutes
across the outcome window and tested against the land mask, and a case is excluded if its center is over land at
initialization or for more than one hour of the window.
The rule deliberately omits the condition, used in the same literature, that the system remain tropical through the
window; because a system's stage 24 hours later is correlated with its intensity change, that condition would select
cases partly on their outcome, which is the defect that removed an earlier eligibility rule from this study.

### Partitions and Cyclone Identity

Cases are divided chronologically into four partitions: model fitting (1982-2015), agent-visible validation
(2016-2020), a locked historical test (2021-2023), and the 2026 season.
All cases from one physical cyclone are kept in one partition, since consecutive six-hourly cases from a single storm
share most of their outcome window and are not independent (Roberts et al., 2017).
Physical identity is resolved by merging Atlantic and eastern Pacific identifiers whose tracks coincide at a shared
synoptic time, which captures storms renumbered after crossing Central America.
The resulting mapping agrees with IBTrACS storm identifiers for every identifier from 1982 to 2023, and one sequential
hand-off without a shared fix (Cesar and Douglas, 1996) is merged by domain review.

### Predictors

Candidate models receive only information available at initialization: SHIPS predictors at hour zero and at
documented negative lags, plus a small set of derived fields such as initial intensity, position, and day of year.
All positive-lead columns are excluded, because in the developmental files they are computed from analyses along the
eventual best track rather than from forecasts (DeMaria et al., 2005) and would therefore introduce future
information.
Dates, years, identifiers, row order, and partition labels are withheld from candidates, and a temporal-validity check
stops the pipeline before any model is fitted if a feature carries a time after initialization.

### Autoresearch Loop

Each iteration of the agent arm is a fresh, headless Claude Code session running in a container whose only writable
mount is a scratch directory holding the current candidate, a task description, the predictor names, and a smoke test
on random arrays.
The session authenticates with a subscription token passed on standard input, reaches the network only through a
proxy that admits the model provider alone, and runs with web tools disabled.
Every transcript is retained and audited for file access outside the scratch directory, network commands, and
disallowed tools, and a session that fails the audit is logged but never scored.
Following the practitioner loop under study (Karpathy, 2026), each iteration starts from the best candidate so far,
and the agent edits one file that defines a `fit` function, which receives fitting data only and returns a model,
and a `predict` function, which applies that model to new cases.
Prior attempts reach each session through a deterministic renderer over an append-only log, which shows the three
most recent attempts and the current best when it falls outside that window, so every input a session sees can be
reconstructed from the log.

Scores reach the agent only through the parameter-free Ladder mechanism (Blum & Hardt, 2015).
A new validation score is released only when a candidate improves on the current best by more than one standard error
of the paired per-case loss difference; otherwise the previous best is repeated, which limits how much information
about the validation labels repeated queries can extract.
A run ends after 50 consecutive iterations without a released improvement, after 150 iterations, or after three
consecutive failed sessions, and its selected candidate is the last released improvement.

### Evaluator and Isolation

The evaluator, which the agent can neither read nor invoke, owns data loading, eligibility, partitioning, labels,
scoring, and cyclone identity.
Candidate code is executed in a separate container with no network access that sees only fitting arrays and target
features.
Prediction is carried out in batches containing at most one case per physical cyclone, each batch in a fresh
container.
This design closes a leak identified during development, in which a candidate given all validation cases at once
could match a case to the same storm's case 24 hours later and read its initial intensity, which reveals the label.
Access to the locked partitions requires an explicit unlock with a recorded reason, every unlock is written to an
audit log outside the repository, and a ledger permits each candidate to be scored at most once on each locked
partition.
No 2026 data can be read before the protocol freeze or before 2 December 2026.

### Scripted Comparator

Adaptive reuse of a validation score is not specific to language-model agents (Cawley & Talbot, 2010), so the
scripted arm provides a reference for how much validation-to-test divergence arises from ordinary automated tuning.
It is a random search (Bergstra & Bengio, 2012) over logistic regression, random forest, and gradient-boosted tree
configurations with frozen ranges and seed, and it receives the same evaluator, Ladder, and stopping rule as the agent
arm, so the two arms differ only in how candidates are proposed.
Because the agent can make open-ended code changes that no fixed family covers, the comparison describes the two
processes rather than estimating a causal agent effect.

### Verification and Inference

The primary metric is the mean Brier score (Brier, 1950), a strictly proper score for probability forecasts
(Gneiting & Raftery, 2007), computed against a reference forecast equal to the fitting-period event frequency in each
basin.
Inference uses paired Brier differences on identical cases rather than Brier skill scores, because the skill score is
a ratio estimator that is biased for rare events in small samples (Bradley et al., 2008); skill scores are reported
descriptively only.
Intervals come from a bootstrap that resamples whole physical cyclones (Hamill, 1999; Field & Welsh, 2007), with
10,000 resamples and a 95 percent percentile interval, because serial dependence between six-hourly cases would
otherwise make intervals too narrow (Wilks, 2010).
For the difference of differences, validation and locked-test cyclones are resampled independently, since the two
periods share no storms.
Pooled results weight every case equally, and Atlantic and eastern Pacific results are always reported separately.
Interannual variation is described through per-season paired differences and a leave-one-season-out jackknife, as a
season-level bootstrap would be degenerate with only three test seasons.
Calibration is assessed on frozen probability bins (0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, and 1.0) with
cyclone-resampled bands (Bröcker & Smith, 2007), average precision is reported beside the event rate
(Saito & Rehmsmeier, 2015), and ROC area is treated as secondary because it ignores calibration
(Mason & Graham, 2002).

Two further analyses are pre-declared.
The operational SHIPS-RII 30 kt/24 h probability is compared with each candidate on the exact subset of cases with a
matched probability; because the operational index averages its predictors over the forecast period and includes
subtropical cases, this comparison is framed as a reference against operational guidance rather than a like-for-like
baseline.
The primary analysis is also repeated with candidates refitted on 2001-2015, when the developmental predictors switch
to operational Global Forecast System (GFS) analyses, and with the eastern Pacific 2023 cases whose best-track version
differs from the retrieved HURDAT2 revision removed from the locked test.

### Historical Controls

Four controls are used to interpret the main result.
First, the agent arm is run ten times under the same configuration, and every final candidate is frozen before either
test is scored, so that run-to-run variation can be described.
Second, twenty null replicates permute whole-cyclone label sequences within exchangeability blocks defined by basin,
season group, and storm duration (Winkler et al., 2014), and each null run's selected candidate is scored once on the
locked null labels.
Following Freedman (1983), the count of false claims (final candidates whose locked null-test difference from the
reference has an interval excluding zero in the favorable direction) estimates how often selection on noise produces
apparent skill, and it is reported with an exact binomial interval (Clopper & Pearson, 1934).
Third, a temporal-leakage positive test and seven seeded pipeline defects confirm that each check fails when it should
and stays silent on a clean fixture.
Lastly, a split demonstration within the fitting period compares random case splitting, splitting grouped by cyclone,
and blocked splitting by season for a fixed model, illustrating why the study uses chronological, cyclone-grouped
partitions.

### 2026 Analyses

The 2026 season supports two analyses that are kept separate.
The prospective test contains cyclones that form after the protocol is frozen, whereas the full-season analysis
contains every eligible 2026 case and is labelled out-of-sample but not prospective, because those storms predate the
freeze and the investigators followed the season as it occurred.
Both are scored once, together, no earlier than 2 December 2026, first against working best-track labels and later
against final best track, since real-time intensity estimates during rapid intensity change frequently differ from
postseason values (Slocum et al., 2026).
A prospective skill claim requires at least 70 RI events, at least 45 cyclones, and a cluster interval on the paired
difference that excludes zero.
These floors come from a fitting-period simulation of interval width against event count and await study-lead
approval, as the research plan still states a 10-event convention; below them, the prospective analysis reports
counts and data-path checks only.

### Limitations

There are four main limitations to this design.
First, the developmental and real-time predictors differ in provenance: developmental fields are analyses along the
final best track, real-time fields use the operational track and forecast fields, and 22 developmental predictor
columns are absent or always missing in real time, so the prospective result cannot by itself isolate overfitting
from validation reuse.
Second, the agent's model and hidden system prompt cannot be pinned exactly, so results describe a time-bounded
evaluation of a particular service rather than a reproducible benchmark.
Third, labels require a best-track fix 24 hours after initialization, which removes storms that dissipate within the
window and makes the estimand conditional on survival.
Lastly, the null false-claim count, the run-to-run summary, and the prospective test rest on small numbers of
replicates or events and are interpreted descriptively.

## Open Protocol Decisions

These require a decision from the study lead before the protocol is frozen.

1. Confirm the null-label strata without event and intensity classes.
2. Approve the 70-event and 45-cyclone prospective floors.
3. Choose the basin stratum for Bonnie (2022) cases matched to eastern Pacific SHIPS-RII guidance.
4. Decide the pairs and cases in [`identity-review-packet.md`](agu-26/reports/identity-review-packet.md).
5. Reconcile the two `test` entries in the unlock audit before the first locked scoring.
6. Choose where the capture schedule runs and the second storage location.
7. Set the protocol freeze.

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
