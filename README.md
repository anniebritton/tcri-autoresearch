# Testing Autoresearch on Tropical Cyclone Rapid Intensification

Research repository for the AGU 2026 IN002 contribution
*Testing Autoresearch in Earth Science: Potential Benefits, Failure Modes, and Required Safeguards in Tropical
Cyclone Rapid Intensification*, by Annie Britton at [Quantum Rise](https://quantumrise.com).
Yad Konrad and Julian Berman contributed to the study.
The study protocol was preregistered on OSF on 5 November 2026 ([osf.io/wz4k2](https://osf.io/wz4k2/)).

The study puts an AI coding agent in a loop: the agent revises one rapid-intensification model file, a fixed non-AI
evaluator scores it on validation data, and the process repeats.
The failure it tests for is Goodharting: when a validation score becomes the target of a search, it may stop being
a good measure of skill on data the search did not use.
The aim is to evaluate the automated model-selection process, not to produce a new operational forecast.

![The agent loop: a Claude Code session writes a model, a fixed program trains and scores it, and only the score returns to the next session](docs/figures/agent-loop.gif)

*The agent loop.
A new Claude Code session writes a forecast model, the fixed evaluator trains and scores it, and only the score
released by the Ladder returns to the next session.*

## Research Questions

The full statements are in the [protocol](docs/protocol.md#research-questions).

* **RQ1 (feasibility).**
  Starting from a placeholder model file that assigns every case the fitting-period (1982-2015) frequency of rapid
  intensification, can a coding agent build a model whose Brier score on the validation partition (2016-2020) is
  lower than that of a frozen logistic-regression baseline?
* **RQ2 (persistence under adaptive selection).**
  Does the agent's reduction in validation-partition Brier score persist when the selected model is scored once on
  the locked test partition (2021-2023), after subtracting the baseline's change on the same cases, and how does that
  change compare with one scripted random-search run?
* **RQ3 (false claims and safeguards).**
  When outcome sequences are reassigned between cyclones of the same basin so that predictors carry no information
  beyond the basin event frequency, how often does the procedure report a locked-test improvement over the base-rate
  reference, and which safeguards make the answers to RQ1 and RQ2 auditable?

## Repository Layout

```text
.
├── README.md
├── AGENTS.md                 instructions for AI coding assistants working in this repository
├── docs/
│   ├── protocol.md           the protocol: design, partitions, eligibility, metrics, controls, freeze gates
│   ├── agent-inputs.md       everything an agent session receives, verbatim, with the reason for each
│   ├── safeguards.md         the isolation the agent arm depends on, its evidence, and every defect found
│   ├── methods-basis.md      the published basis for every non-agent method
│   ├── references.md         full citations for every source cited or reviewed
│   ├── decision-log.md       every protocol decision by the study lead, with notes for reviewers
│   ├── abstract.md           the submitted, frozen AGU IN002 abstract
│   ├── commit-map.txt        original and current hash of every commit, for hashes recorded before 3 Dec 2026
│   └── figures/              the figures in this README
├── data/
│   ├── README.md             every data collection, its provenance, and its parsing cautions
│   └── dictionaries/         lsdiag and stext field dictionaries; per-field predictor table
├── src/tcri/                 evaluator, agent loop and sandbox, scripted search, final scoring, controls
├── sandbox/                  container images for the agent, the candidate runner, and the egress proxy
├── candidates/
│   ├── start.py              the contract-only stub every agent run starts from
│   └── baseline.py           the frozen logistic-regression baseline
├── experiments/
│   └── memorization-probe/   RES-54: asks the agent model, outside the study loop, what it remembers of 2016-2023 storms
├── tests/                    protocol tests; the default run starts no containers and makes no network calls
├── runs/                     study runs: logs, manifests, candidate files, Ladder case losses
├── LICENSE                   MIT License for the code
├── LICENSE-docs.md           CC BY 4.0 for the documentation and figures
└── CITATION.cff              how to cite this repository
```

Raw data payloads are not tracked in Git; each collection's URLs and checksums are, and
[`data/README.md`](data/README.md) explains how to retrieve and verify them.

## Status

The agent runs, the scripted run, and the null-label control are complete.
Each selected model was scored once on the locked test partition (2021-2023) on 9 November 2026 and on the 2026
season on 2 December 2026; the 2026 analysis is repeated once NHC releases the final 2026 best track.
Measured results are presented in the AGU 2026 talk and will be published in the paper, not in this repository:
AI coding agents working here may read this README, so it holds rules, methods, and decisions only, and each number
comes from a CLI command.

## Study Design

Each model gives the probability that a tropical cyclone's maximum sustained wind increases by at least 30 kt in
the 24 hours after a forecast's initialization time, the conventional definition of rapid intensification (RI).
Predictors come from the CIRA SHIPS developmental files (1982-2023), restricted to values known at initialization,
and outcomes from the National Hurricane Center's final best track (HURDAT2).

The study compares three search processes, each repeated as independent runs.
A run is one search of at most 150 iterations; each iteration produces one candidate model, which is fitted on the
fitting partition (1982-2015) and scored by mean Brier score on the validation partition (2016-2020), and a run ends
early after 50 consecutive iterations without a released improvement.
A score is released only when a candidate improves on the best so far by more than one standard error of the
paired per-case difference, and otherwise the best score is repeated (the Ladder; Blum & Hardt 2015; see the
[protocol](docs/protocol.md#score-release-the-ladder)).
Each run's selected model, the last one released, is then scored once on the locked test partition (2021-2023),
which was not used for fitting, selection, or feedback.

1. **Agent arm (ten runs; RQ1 and RQ2): does a coding agent's validation improvement persist on the locked test
   partition?**
   A Claude Code session revises the candidate model in each iteration.
   The study measures the selected model's change in Brier score from the validation to the locked test
   partition minus the same change for a fixed logistic-regression baseline on the same cases, which removes the
   shift common to both models; if this difference is above zero, with an interval from resampling whole cyclones,
   selection against the validation score likely inflated the agent's improvement.
2. **Scripted arm (one run; RQ2): are the agent runs' baseline-adjusted validation-to-test changes larger than that
   of conventional automated tuning?**
   A random search over logistic regression, random forest, and gradient-boosted trees gives the same
   baseline-adjusted change in Brier score, as a reference rather than a formal test.
3. **Null-label control (twenty runs; RQ3): how often does the procedure report an improvement that does not exist?**
   The agent arm is repeated after each cyclone's sequence of RI outcomes is exchanged with that of another cyclone
   in the same basin, so the predictors are unrelated to the outcomes; the number of runs whose locked-test
   improvement over the base-rate reference has a 95 percent interval excluding zero is the count of false claims.

![Study partitions drawn to scale, from 1982 to 2026](docs/figures/partitions-to-scale.svg)

*Figure 1. Chronological partitions of the case record, drawn to scale with one column per half year: every candidate
is fitted on 1982-2015 and scored on 2016-2020 during the search, each selected model is scored once on the locked
test partition (2021-2023), and 2024-2025 is not used; only 2026 cyclones that formed on or after 1 July lie outside
the agent model's training data, which runs to June 2026, and both 2026 analyses stay locked until each selected model
is scored once, no earlier than 2 December 2026.*

![Tracks of the 2016-2020 named Atlantic and eastern Pacific storms, with the start of rapid intensification marked where the agent model recalled it and where it did not](docs/figures/memorization-map.png)

*Figure 2. What the agent model remembers about the validation period (2016-2020).
Gray lines are the tracks of the named Atlantic and eastern Pacific storms in the NHC best track (HURDAT2).
Each marker is the start of rapid intensification in that record: filled red where the agent model, asked in a
fresh session with no tools for a storm's name, basin, and year, placed the start within 24 hours and 250 km, and
open where it did not.
Because the agent model recalls past storms, the study releases few scores to the agent, tests on a null-label
control, and treats only 2026 cyclones that formed after its training cutoff as unseen.
The probe is in [`experiments/memorization-probe/`](experiments/memorization-probe/).*

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "14px", "lineColor": "#8a99a3", "primaryTextColor": "#1e2a30", "clusterBkg": "#f7f9fa", "clusterBorder": "#dfe6ea", "edgeLabelBackground": "#ffffff", "titleColor": "#3d4a52"}, "flowchart": {"curve": "basis", "nodeSpacing": 40, "rankSpacing": 50, "padding": 14}}}%%
flowchart TB
    subgraph AG["Agent arm: 10 runs"]
        direction LR
        A1("Agent session<br/>edits candidate.py"):::agent --> A2("Evaluator scores;<br/>Ladder releases<br/>a score"):::fixed
        A2 -- "next iteration, until<br/>the stopping rule" --> A1
    end
    subgraph SC["Scripted arm: 1 run"]
        direction LR
        S1("Random draw from<br/>a fixed model family"):::fixed --> S2("Evaluator scores;<br/>Ladder releases<br/>a score"):::fixed
        S2 -- "next iteration, until<br/>the stopping rule" --> S1
    end
    subgraph NU["Null-label control: 20 runs"]
        direction LR
        N1("Agent session<br/>edits candidate.py"):::agent --> N2("Evaluator scores against<br/>reassigned labels;<br/>Ladder releases a score"):::fixed
        N2 -- "next iteration, until<br/>the stopping rule" --> N1
    end
    AG -- "selected models" --> L("Selected models and the<br/>frozen baseline scored once<br/>on the locked test, 2021-2023"):::locked
    SC -- "selected model" --> L
    NU -- "selected models" --> LN("Selected models scored<br/>once on reassigned<br/>locked-test labels"):::locked
    L --> R1("Change in Brier score,<br/>validation to locked test,<br/>minus the baseline's"):::locked
    LN --> R2("Count of apparent<br/>gains without signal"):::locked
    classDef agent fill:#e3f0f3,stroke:#1d5f73,stroke-width:1.5px,color:#0f3540
    classDef fixed fill:#ffffff,stroke:#9eabb4,stroke-width:1px,color:#1e2a30
    classDef locked fill:#fbe9e2,stroke:#d9531e,stroke-width:1.5px,color:#5a1f08
```

*Figure 3. The three search processes, which run independently against the same evaluator and the same released
scores; within each run, the loop of iterations stops after 150 iterations or 50 iterations without a released
improvement, the run keeps the last model the Ladder released, and that model is scored once on the locked test.
Agent steps are shown in teal, fixed steps in white with a grey outline, and locked scoring in orange.*

## What Each Agent Iteration Receives

Each iteration of the agent loop runs one new Claude Code session, whose inputs are limited to an instruction, five
files, a pinned agent and package set, six tools, a boundary hook, and a constrained container;
[`docs/agent-inputs.md`](docs/agent-inputs.md) gives the verbatim text of each input and the reason for it.

* **Instruction**: a one-line prompt telling the session to read `TASK.md`, revise `candidate.py`, run
  `smoke_test.py`, and write a one-sentence rationale to `RATIONALE.txt`.
* **Files in `/work`**, the only host directory mounted in the container:
  - `TASK.md`: the fixed task text, giving the `fit` and `predict` contract and the rules a candidate must follow,
    then the rendered history of prior attempts with their released scores
  - `candidate.py`: the current best model released by the Ladder, or the starting stub
    [`candidates/start.py`](candidates/start.py) on the first iteration
  - `features.csv`: each candidate-visible feature's name, definition, units and scaling, and valid time, with no
    values
  - `smoke_test.py` and `smoke.npz`: a crash and pickling check on random arrays with the real number of columns
* **Agent and model**: the Claude Code CLI version pinned in [`sandbox/Dockerfile`](sandbox/Dockerfile), the model
  named in `config.AGENT_MODEL`, and Claude Code's own system prompt, which the investigators cannot pin or fully
  record.
* **Packages**: Python 3.12 with numpy, pandas, scipy, and scikit-learn and their dependencies, pinned by hash in
  [`sandbox/requirements.txt`](sandbox/requirements.txt); nothing else can be installed.
* **Tools**: `Bash`, `Edit`, `Glob`, `Grep`, `Read`, and `Write`; `WebFetch` and `WebSearch` are refused, and no MCP
  server, user or project settings file, or skill is loaded.
* **Hook**: [`sandbox/boundary_hook.py`](sandbox/boundary_hook.py) runs before every tool call and refuses a call
  that breaks a boundary rule, such as reaching outside `/work` and `/tmp` or running a network client, `git`, or a package
  manager; the session is told why and continues.
* **Container**: a read-only root filesystem, network access only to the model's API through a proxy, a 20-minute
  limit, 4 GB of memory, 2 CPUs, and the subscription token passed on standard input.
* **Returned**: only the edited `candidate.py` and `RATIONALE.txt` leave the container; the harness also keeps the
  session transcript, and a session is scored only if the transcript audit passes.

The session does not receive data values, labels, case identifiers, dates, raw scores, locked-test or 2026 data,
the repository, the evaluator code, or earlier sessions' transcripts.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "14px", "lineColor": "#8a99a3", "primaryTextColor": "#1e2a30", "clusterBkg": "#f7f9fa", "clusterBorder": "#dfe6ea", "edgeLabelBackground": "#ffffff", "titleColor": "#3d4a52"}, "flowchart": {"curve": "basis", "nodeSpacing": 40, "rankSpacing": 50, "padding": 14}}}%%
flowchart LR
    subgraph W["Scratch directory, new each iteration"]
        direction TB
        T("TASK.md<br/>task text and history<br/>of released scores"):::fixed
        C("candidate.py<br/>current best or<br/>the starting stub"):::fixed
        F("features.csv<br/>name, definition,<br/>units, valid time"):::fixed
        S("smoke_test.py and<br/>smoke.npz: crash check<br/>on random arrays"):::fixed
    end
    W --> AG("Agent session<br/>six local tools,<br/>network to the<br/>model only"):::agent
    AG --> R("candidate.py and<br/>RATIONALE.txt<br/>returned"):::agent
    R --> E("Evaluator fits on 1982-2015,<br/>scores on 2016-2020;<br/>Ladder releases a score"):::fixed
    E -- "released score enters<br/>the next history" --> W
    classDef agent fill:#e3f0f3,stroke:#1d5f73,stroke-width:1.5px,color:#0f3540
    classDef fixed fill:#ffffff,stroke:#9eabb4,stroke-width:1px,color:#1e2a30
```

*Figure 4. What one agent session receives and returns: the scratch directory holds no data values, labels, case
identifiers, or scores other than released ones, and only the edited candidate and a one-sentence rationale leave
the session.*

## License And Citation

The code is released under the [MIT License](LICENSE), and the documentation and figures under
[CC BY 4.0](LICENSE-docs.md).
The data the study reads are not in this repository and remain under their providers' terms; each source and
how to retrieve it are in [`data/README.md`](data/README.md).
To cite this work, use [`CITATION.cff`](CITATION.cff) or the OSF preregistration
([osf.io/wz4k2](https://osf.io/wz4k2/)).
