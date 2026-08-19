# AGU 2026 TCRI Autoresearch

Research repository for Quantum Rise's AGU 2026 IN002 contribution,
*Testing Autoresearch in Earth Science: Potential Benefits, Failure Modes, and Required Safeguards in Tropical
Cyclone Rapid Intensification*.

The study puts an AI agent in a loop: the agent revises rapid-intensification model code, a fixed non-AI evaluator
returns a validation Brier score, and the process repeats.
The question is whether that loop beats a fixed optimizer without introducing scientific error, and which
safeguards make the results auditable.

This is a research, data, and writing repository rather than an application-code project.
There is no repository-wide test or lint workflow.

## Contents

* [`agu-26/`](agu-26/) — the whole workstream:
  - [`IN002-abstract.md`](agu-26/IN002-abstract.md) — submitted, frozen abstract
  - [`RESEARCHPLAN.md`](agu-26/RESEARCHPLAN.md) — working research and evaluation plan
  - [`data/`](agu-26/data/) — captured research data, provenance, and cited data dictionaries
* [`CLAUDE.md`](CLAUDE.md) — working notes and load-bearing facts for AI assistants

## Data

The one retained collection is [`agu-26/data/rt2026/`](agu-26/data/rt2026/),
a real-time capture of NOAA/NHC SHIPS regression inputs (`lsdiag`) and diagnostic guidance (`stext`)
for the 2026 season.
The raw payload is gitignored; the READMEs, data dictionaries, and `files.sha256` manifest are tracked.
A fresh clone is therefore documentation plus checksums, not a complete data delivery.

Verify retained bytes from `agu-26/data/rt2026/`:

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
