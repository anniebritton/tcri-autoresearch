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
* [`docs/identity-review/packet.md`](docs/identity-review/packet.md): the generated decision sheet for cyclone
  identity.
* [`docs/decision-log.md`](docs/decision-log.md): design choices the study lead questioned or reversed, with what a
  reviewer may want to check.
* [`data/README.md`](data/README.md): every data collection, its provenance, and its parsing cautions.
* [`docs/abstract.md`](docs/abstract.md): the submitted, frozen AGU IN002 abstract.

No study run has started.
The documents hold rules and decisions; measured results come from the CLI and belong in the final report.

## Study Design

Two search processes receive identical feedback from the same evaluator: an agent arm, in which a headless Claude Code
session revises one candidate file per iteration, and a scripted arm, a random search over logistic regression,
random forest, and gradient-boosted trees that shows how much validation-to-test divergence ordinary automated tuning
produces.
Predictors come from the CIRA SHIPS developmental files, 1982-2023, and labels from the NHC HURDAT2 final best track;
the target is the probability that maximum sustained wind rises by at least 30 kt in the next 24 hours.
The primary estimand is the selected candidate's change in mean Brier score from validation to locked test, minus the
same change for a frozen baseline on identical cases, which separates overfitting to the validation score from shift
between the two periods.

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
%%{init: {"flowchart": {"rankSpacing": 30, "nodeSpacing": 30, "padding": 10}}}%%
flowchart LR
    S["Agent session<br/>edits candidate.py"]:::agent --> E["Evaluator scores it;<br/>Ladder releases<br/>a score"]:::fixed
    E --> D{"Stop?<br/>150 rounds or<br/>50 with no gain"}:::fixed
    D -- "no: next iteration" --> S
    D -- "yes: keep last gain" --> R{"All runs done?<br/>10 agent, 20 null,<br/>1 scripted"}:::fixed
    R -- "no: next run" --> S
    R -- "yes" --> OUT["Each candidate scored<br/>once on the locked test;<br/>estimand computed"]:::locked
    classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef fixed fill:#e5e7eb,stroke:#4b5563,color:#000
    classDef locked fill:#fde2e2,stroke:#b91c1c,color:#000
```

*Figure 2. Study procedure as two nested loops: within a run, each iteration returns to a fresh agent session until
the stopping rule is met, and the run then keeps its last Ladder gain as its selected candidate; the procedure repeats
across ten agent runs, twenty null-label runs, and one scripted run, after which every selected candidate is scored
once on the locked test.
The agent's step is shown in blue, the evaluator's fixed steps in grey, and the locked scoring in red, and the
scripted run follows the same path with a random draw from a fixed model family in place of the agent session.*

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

## Repository Layout

* `docs/`: the protocol, the agent inputs, the safeguards record, the methods basis, the identity review, and the
  abstract.
* `data/`: the data collections, their provenance and checksums, and the field dictionaries.
* `src/tcri/`: the evaluator, the agent loop and sandbox, the scripted comparator, final scoring, and controls.
* `sandbox/`: container images for the agent, the candidate runner, and the egress proxy.
* `candidates/start.py`: the contract-only stub every agent run starts from.
* `candidates/baseline.py`: the frozen baseline, the reference in the primary estimand.
* `scripts/`: the identity review packet generator and the capture schedule.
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
