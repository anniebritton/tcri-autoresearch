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
score persist on data the agent never saw, using tropical cyclone rapid intensification (RI) as the task because it
offers a rare-event probability target, a long predictor record, and an operational forecast for comparison.
Two search processes receive identical feedback from the same evaluator: an agent arm, in which a headless Claude Code
session revises one candidate model file per iteration, and a scripted arm, a random search over logistic regression,
random forest, and gradient-boosted trees (Bergstra & Bengio, 2012) that shows how much validation-to-test divergence
ordinary automated tuning produces (Cawley & Talbot, 2010).

The primary estimand is a difference of differences: the selected candidate's change in mean Brier score from the
agent-visible validation period to the locked test period, minus the same change for a frozen baseline on identical
cases.
Subtracting the baseline's change separates overfitting to the validation score from the shift in climate, observing
systems, and analyses between the two periods (Recht et al., 2019), so a positive value indicates that the selected
candidate's validation gain shrank by more than that shift explains.

### Data and Cases

Predictors come from the Cooperative Institute for Research in the Atmosphere (CIRA) developmental files for the
Statistical Hurricane Intensity Prediction Scheme (SHIPS), 1982-2023 (DeMaria et al., 2005), and labels come
exclusively from the National Hurricane Center (NHC) HURDAT2 final best track (Landsea & Franklin, 2013).
Operational SHIPS Rapid Intensification Index (SHIPS-RII) probabilities from the NHC `stext` archive provide a
secondary reference (Kaplan et al., 2010), and a versioned capture of NHC real-time products supplies the 2026 season.
The target is the probability that maximum sustained wind rises by at least 30 kt in the 24 hours after a synoptic
initialization, the conventional RI threshold (Kaplan & DeMaria, 2003), with 25 kt and 35 kt scored as sensitivity
thresholds because best-track intensity carries roughly 8-14 kt of uncertainty (Landsea & Franklin, 2013).

Eligible cases are numbered Atlantic and eastern Pacific tropical cyclones with tropical status and valid winds at
initialization and 24 hours later.
A position-only land rule excludes cases whose center is over land at initialization or for more than one hour of the
window (Kaplan & DeMaria, 2003), deliberately omitting the literature's requirement that the system remain tropical,
which would select cases on their outcome.
Candidates receive only predictors known at initialization, since positive-lead developmental columns are analyses
along the eventual best track (DeMaria et al., 2005), and never dates, identifiers, or row order.
Cases are divided chronologically (Figure 1), and every case from one physical cyclone stays in one partition because
consecutive six-hourly cases share most of their outcome window (Roberts et al., 2017); basin crossings are merged by
track overlap, a mapping that agrees with IBTrACS storm identifiers (Knapp et al., 2010).

```mermaid
%%{init: {"theme": "base", "themeVariables": {"taskBkgColor": "#dbeafe", "taskBorderColor": "#1d4ed8", "taskTextColor": "#000000", "taskTextOutsideColor": "#000000", "taskTextDarkColor": "#000000", "critBkgColor": "#fde2e2", "critBorderColor": "#b91c1c", "sectionBkgColor": "#ffffff", "altSectionBkgColor": "#f5f5f5", "sectionBkgColor2": "#ffffff", "gridColor": "#d1d5db", "fontSize": "16px"}, "gantt": {"barHeight": 34, "barGap": 10, "fontSize": 16, "sectionFontSize": 16, "leftPadding": 120, "topPadding": 30, "gridLineStartPadding": 20}}}%%
gantt
    dateFormat YYYY
    axisFormat %Y
    todayMarker off
    section Fitting
    1982-2015                      :fit, 1982, 2016
    section Validation
    2016-2020, agent-visible       :val, 2016, 2021
    section Locked test
    2021-2023, scored once         :crit, lock, 2021, 2024
    section 2026 season
    Scored after 2 December        :crit, rt, 2026, 2027
```

*Figure 1. Chronological partitions of the case record; the partitions in blue are available during the search, and
those in red stay locked until each final candidate is scored once.*

### Autoresearch Loop and Evaluator

Each iteration is a fresh, headless Claude Code session in a container whose only mount is a scratch directory
(Figure 2).
The session is offered six tools (Bash, Edit, Glob, Grep, Read, and Write), with web search and web fetch disabled
and no subagents, skills, or external tool servers, and its shell can reach no network host other than the model
provider, so the agent cannot consult the internet, public best-track archives, or any other outside source.
Every transcript is retained and audited, and a session that calls any other tool, touches files outside its scratch
directory, or attempts network access is logged but never scored.
Following the practitioner loop under study (Karpathy, 2026), the session starts from the best candidate so far and
edits one file defining `fit` and `predict` functions, while a deterministic renderer over an append-only log supplies
the three most recent attempts and the current best.
Within that file, the agent controls every modelling decision, whereas the evaluator holds the data, the target,
the feedback, and the computing environment fixed (Figure 3).
The evaluator, which the agent can neither read nor invoke, fits each candidate on the fitting period and predicts in
batches holding at most one case per physical cyclone, each in a fresh container, which closes a leak in which a
candidate could match a case to the same storm's case a day later and read the label from its intensity.
Scores reach the agent only through the parameter-free Ladder mechanism (Blum & Hardt, 2015), which releases a new
validation score only when a candidate beats the current best by more than one standard error of the paired per-case
loss difference and otherwise repeats the best, limiting what repeated queries reveal about the labels.
A run ends after 50 iterations without a released improvement or at 150, and its selected candidate is the last
released improvement, which is scored once on the locked test under an audited unlock and a score-once ledger.

```mermaid
flowchart TB
    subgraph ITER["One iteration, repeated up to 150 times per run and stopped after 50 without a Ladder gain"]
        direction LR
        S["Agent session<br/>edits candidate.py"]:::agent --> K["Static check<br/>and fit"]:::fixed
        K --> P["Batched prediction<br/>and Brier score"]:::fixed
        P --> L["Ladder"]:::fixed
        L -- "history" --> S
    end
    subgraph AFTER["After every run is frozen"]
        direction LR
        SEL["Selected candidate<br/>last Ladder gain of each run"]:::fixed --> RUNS["10 agent runs<br/>20 null-label runs<br/>1 scripted run"]:::fixed
        RUNS --> LOCK["Validation and locked test<br/>each candidate scored once"]:::locked
        LOCK --> OUT["Primary estimand and<br/>null false-claim count"]:::locked
    end
    ITER --> AFTER
    classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef fixed fill:#e5e7eb,stroke:#4b5563,color:#000
    classDef locked fill:#fde2e2,stroke:#b91c1c,color:#000
```

*Figure 2. Study procedure, in which each run repeats the iteration in the upper panel until its stopping rule is
met, and the selected candidates of every run are frozen before each is scored once on the validation and locked
test periods; the agent's step is shown in blue, the evaluator's fixed steps in grey, and the steps that touch locked
data in red, and the scripted arm follows the same path with a random draw from a fixed model family in place of the
agent session.*

```mermaid
flowchart LR
    subgraph IN["Fixed inputs"]
        direction TB
        SES["Agent session<br/>six local tools,<br/>no web or internet"]:::fixed
        DAT["Fitting cases<br/>1982-2015, predictors<br/>known at initialization"]:::fixed
    end
    subgraph CAND["Written by the agent"]
        direction TB
        FEA["Features and<br/>preprocessing"]:::agent
        MOD["Model family<br/>and training"]:::agent
        OUT["Probability<br/>output"]:::agent
        FEA --> MOD --> OUT
    end
    subgraph EVAL["Fixed by the evaluator"]
        direction TB
        EXE["Fit once, predict<br/>one case per cyclone"]:::fixed
        SCO["Validation Brier<br/>labels never shown"]:::fixed
        LAD["Ladder<br/>one released score"]:::fixed
        EXE --> SCO --> LAD
    end
    IN --> CAND --> EVAL
    classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef fixed fill:#e5e7eb,stroke:#4b5563,color:#000
```

*Figure 3. Construction of a candidate model within one iteration, with the steps the agent writes in `candidate.py`
shown in blue and the conditions fixed by the evaluator shown in grey; the agent changes only the contents of that
file, and every other element, including its tools, data, target, execution, and feedback, is held constant.*

### Verification and Inference

The primary metric is the mean Brier score (Brier, 1950), referenced to a frozen fitting-period event frequency in each
basin.
Inference uses paired Brier differences with a bootstrap that resamples whole cyclones 10,000 times and reports 95
percent percentile intervals (Hamill, 1999; Wilks, 2010); Brier skill scores are descriptive only, because they are
biased for rare events in small samples (Bradley et al., 2008).
Results are pooled with equal case weights and always also reported by basin, alongside per-season differences,
reliability on frozen probability bins (Bröcker & Smith, 2007), average precision beside the event rate, and ROC area
as a secondary measure.
Pre-declared secondary analyses compare candidates with operational SHIPS-RII guidance on the exact matched subset,
framed as guidance with access to forecast fields rather than a like-for-like baseline, and repeat the primary
analysis with a 2001-2015 refit and without the eastern Pacific 2023 cases whose best-track version differs.

### Controls and 2026 Analyses

Four controls frame the main result.
First, ten agent runs describe run-to-run variation.
Second, twenty null replicates permute whole-cyclone label sequences within blocks of basin, season group, and
duration (Winkler et al., 2014), and the number of null runs whose selected candidate appears skillful on the locked
null test estimates how often selection on noise produces apparent skill (Freedman, 1983), with an exact binomial
interval.
Third, a temporal-leakage test and seven seeded pipeline defects confirm that each safeguard fires when it should,
and lastly, a split demonstration contrasts random, cyclone-grouped, and season-blocked splits of the fitting period.

For 2026, a prospective test of cyclones forming after the protocol freeze is kept separate from a full-season
analysis that is out-of-sample but not prospective, because those storms predate the freeze.
Both are scored once, no earlier than 2 December 2026, first against working and later against final best track
(Slocum et al., 2026), and a prospective skill claim requires at least 70 events, 45 cyclones, and an interval
excluding zero, floors drawn from a fitting-period simulation that await study-lead approval.

### Safeguards Against p-Hacking

Two sources of analytic flexibility could produce a spurious result in this study.
The first is the search itself: an agent or a random search that queries the same validation score many times
explores a large garden of forking paths (Gelman & Loken, 2014) and will find configurations that fit the validation
labels by chance, which is the automated analogue of p-hacking (Simmons et al., 2011) and is the quantity the study
measures rather than a flaw to remove.
That flexibility is bounded by the Ladder, which releases only statistically significant improvements
(Blum & Hardt, 2015; Dwork et al., 2015), and it is measured directly by the null-label control and by the comparison
with the scripted arm.

The second source is the investigators, who could otherwise choose metrics, subsets, or candidates after seeing
outcomes.
To close that route, the primary estimand, metric, reference, interval method, probability bins, basin weighting,
sensitivity analyses, and prospective floors were fixed and dated in the research plan before any locked outcome was
computed, in the manner of a preregistration (Nosek et al., 2018), and the full protocol is frozen and time-stamped
before the prospective test begins.
Each final candidate can be scored on the locked test only once, under an audited unlock and a ledger that refuses
repeats, and all ten agent runs are frozen before either test is scored and are reported together, so no run can be
chosen for its test result.
Every iteration, including failed and audit-rejected sessions, is kept in an append-only log, secondary analyses are
reported descriptively, and 2026 storms that predate the freeze are labelled out-of-sample rather than prospective.
One choice that touches locked cases, the basin stratum for Bonnie (2022), remains open and must be settled before
locked scoring.
An earlier exposure is also recorded rather than hidden: the August pilot report lists the locked test's case count
and event rate, written before the rule against reporting locked statistics existed, although no candidate has been
scored on the locked test.

### Limitations

There are four main limitations.
First, developmental predictors are analyses along the final best track while real-time predictors use operational
tracks and forecast fields, and 22 developmental columns are unavailable in real time, so the prospective result
cannot by itself isolate overfitting.
Second, the agent's model and system prompt cannot be pinned exactly, so results describe a time-bounded evaluation
of one service rather than a reproducible benchmark.
Third, labels require a best-track fix 24 hours after initialization, which conditions the estimand on storm survival.
Lastly, the null count, the run-to-run summary, and the prospective test rest on few replicates or events and are
interpreted descriptively.

## Open Protocol Decisions

Each of the following requires a decision from the study lead before the protocol is frozen.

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

## Confidentiality

Private repo.
Keep that in mind before adding collaborators or changing visibility.
