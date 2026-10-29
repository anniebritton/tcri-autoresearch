# AGU 2026 TCRI Autoresearch

Research repository for Quantum Rise's AGU 2026 IN002 contribution,
*Testing Autoresearch in Earth Science: Potential Benefits, Failure Modes, and Required Safeguards in Tropical
Cyclone Rapid Intensification*.

The study puts an AI coding agent in a loop: the agent revises one rapid-intensification model file, a fixed non-AI
evaluator scores it on validation data, and the process repeats.
It asks how often gains selected against that agent-visible validation score survive on data the agent never saw,
and which safeguards make the result auditable.
The aim is to evaluate the automated model-selection process, not to produce a new operational forecast.

## Reading The Study

* [`docs/protocol.md`](docs/protocol.md): the protocol, including a step-by-step account of how a run proceeds, the
  open decisions, and the freeze gates.
* [`docs/agent-inputs.md`](docs/agent-inputs.md): the exact task text, starting code, feature names, smoke test,
  history format, and session settings the agent receives, with the reason for each.
* [`docs/safeguards.md`](docs/safeguards.md): the isolation the agent arm depends on, its evidence, and every defect
  found while building the harness.
* [`docs/methods-basis.md`](docs/methods-basis.md): the published basis for every non-agent method, with full
  references.
* [`docs/references.md`](docs/references.md): full citations for every source cited or reviewed.
* [`docs/decision-log.md`](docs/decision-log.md): design choices the study lead questioned or reversed, with what a
  reviewer may want to check.
* [`data/README.md`](data/README.md): every data collection, its provenance, and its parsing cautions.
* [`docs/abstract.md`](docs/abstract.md): the submitted, frozen AGU IN002 abstract.

No study run has started.
The documents hold rules and decisions; measured results come from the CLI and belong in the final report.

## Study Design

The study runs three search processes, each selecting a model against the same validation partition (2016-2020)
through the same evaluator and the same released scores, and each followed by a single scoring of its selected model
on the locked test partition (2021-2023), which was not used for fitting, selection, or feedback.

1. **Agent arm (ten runs).** A headless Claude Code session revises one candidate-model file per iteration.
2. **Scripted arm (one run).** A random search over logistic regression, random forest, and gradient-boosted trees
   shows how much validation-to-test change a conventional automated search produces, as a reference for the
   agent arm rather than a test of it.
3. **Null-label control (twenty runs).** The agent arm repeated after each cyclone's sequence of outcomes (whether
   each of its forecast cases intensified by at least 30 kt in 24 hours) is exchanged with that of another cyclone
   in the same basin, so the predictors no longer relate to the outcomes; it counts how often selection still
   produces an apparent gain on the locked test.

Predictors come from the CIRA SHIPS developmental files, 1982-2023, and labels from the NHC HURDAT2 final best track;
the target is the probability that maximum sustained wind rises by at least 30 kt in the next 24 hours.
The primary estimand is the selected model's change in mean Brier score from the validation to the locked test
partition, minus the same change for a frozen baseline on identical cases, which separates overfitting to the
validation score from change between the two periods; its uncertainty comes from resampling whole cyclones.
The released score is set by the Ladder (Blum & Hardt 2015), which reports a new score only when a candidate beats
the best so far by more than one standard error and otherwise repeats the best score; the protocol's
[Score Release](docs/protocol.md#score-release-the-ladder) section describes it.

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

```mermaid
flowchart TB
    subgraph AG["Agent arm: 10 runs"]
        direction LR
        A1["Agent session<br/>edits candidate.py"]:::agent --> A2["Evaluator scores;<br/>Ladder releases<br/>a score"]:::fixed
        A2 -- "until the<br/>stopping rule" --> A1
    end
    subgraph SC["Scripted arm: 1 run"]
        direction LR
        S1["Random draw from<br/>a fixed model family"]:::fixed --> S2["Evaluator scores;<br/>Ladder releases<br/>a score"]:::fixed
        S2 -- "until the<br/>stopping rule" --> S1
    end
    subgraph NU["Null-label control: 20 runs"]
        direction LR
        N1["Agent session<br/>edits candidate.py"]:::agent --> N2["Evaluator scores against<br/>reassigned labels;<br/>Ladder releases a score"]:::fixed
        N2 -- "until the<br/>stopping rule" --> N1
    end
    AG -- "selected models" --> L["Selected models and the<br/>frozen baseline scored once<br/>on the locked test, 2021-2023"]:::locked
    SC -- "selected model" --> L
    NU -- "selected models" --> LN["Selected models scored<br/>once on reassigned<br/>locked-test labels"]:::locked
    L --> R1["Primary estimand<br/>for each arm"]:::locked
    LN --> R2["Count of apparent<br/>gains without signal"]:::locked
    classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef fixed fill:#e5e7eb,stroke:#4b5563,color:#000
    classDef locked fill:#fde2e2,stroke:#b91c1c,color:#000
```

*Figure 2. The three search processes, which run independently against the same evaluator and the same released
scores; each run stops after 150 rounds or 50 rounds without a released improvement, keeps the last model the Ladder
released, and that model is scored once on the locked test.
Agent steps are shown in blue, fixed steps in grey, and locked scoring in red.*

```mermaid
flowchart LR
    subgraph W["Scratch directory, new each iteration"]
        direction TB
        T["TASK.md<br/>task text and history<br/>of released scores"]:::fixed
        C["candidate.py<br/>current best or<br/>the starting stub"]:::fixed
        F["features.csv<br/>name, definition,<br/>units, valid time"]:::fixed
        S["smoke_test.py<br/>crash check on<br/>random arrays"]:::fixed
    end
    W --> AG["Agent session<br/>six local tools,<br/>network to the<br/>model only"]:::agent
    AG --> R["candidate.py and<br/>RATIONALE.txt<br/>returned"]:::agent
    R --> E["Evaluator fits on 1982-2015,<br/>scores on 2016-2020;<br/>Ladder releases a score"]:::fixed
    E -- "released score enters<br/>the next history" --> W
    classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef fixed fill:#e5e7eb,stroke:#4b5563,color:#000
```

*Figure 3. What one agent session receives and returns: the scratch directory holds no data values, labels, case
identifiers, or scores other than released ones, and only the edited candidate and a one-sentence rationale leave
the session.*

## Repository Layout

* `docs/`: the protocol, the agent inputs, the safeguards record, the methods basis, the decision log, and the
  abstract.
* `data/`: the data collections, their provenance and checksums, and the field dictionaries.
* `src/tcri/`: the evaluator, the agent loop and sandbox, the scripted comparator, final scoring, and controls.
* `sandbox/`: container images for the agent, the candidate runner, and the egress proxy.
* `candidates/start.py`: the contract-only stub every agent run starts from.
* `candidates/baseline.py`: the frozen baseline, the reference in the primary estimand.
* `tests/`: protocol tests; the default run starts no containers and makes no network calls.
* `runs/`: study run logs, created by the first study run.
* [`AGENTS.md`](AGENTS.md): instructions for AI coding assistants working in this repository.

## Quick Start

```sh
uv sync
uv run pytest
uv run python -m tcri.cli build-dataset      # parse and join the sources
uv run python -m tcri.cli resolve-identity   # physical-cyclone mapping
uv run python -m tcri.cli prepare            # eligible population and partitions
uv run python -m tcri.cli score candidates/baseline.py --isolation docker
```

Raw data payloads are gitignored; each collection's pinned URLs and checksums are tracked, and
[`data/README.md`](data/README.md) explains how to refetch and verify them.

## Status

The IN002 abstract is submitted and frozen; the plan may evolve without back-editing it.
The protocol is not yet frozen, and its open decisions are listed in the plan.
This is a private repository; keep that in mind before adding collaborators or changing visibility.
