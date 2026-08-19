# AGU 2026 TCRI Autoresearch

Research repository for Quantum Rise's AGU 2026 IN002 contribution,
*Testing Autoresearch in Earth Science: Potential Benefits, Failure Modes, and Required Safeguards in Tropical
Cyclone Rapid Intensification*.

The study puts an AI agent in a loop: the agent revises rapid-intensification model code, a fixed non-AI evaluator
returns a validation Brier score, and the process repeats.
The question is whether that loop beats a fixed optimizer without introducing scientific error, and which
safeguards make the results auditable.

## Contents

* [`agu-26/`](agu-26/) — protocol, data, and written results:
  - [`IN002-abstract.md`](agu-26/IN002-abstract.md) — submitted, frozen abstract
  - [`RESEARCHPLAN.md`](agu-26/RESEARCHPLAN.md) — working research and evaluation plan
  - [`data/`](agu-26/data/) — captured research data, provenance, and cited data dictionaries
  - [`reports/`](agu-26/reports/) — identity inspection, provisional allowlist, and pilot report
* `src/tcri/` — the harness: evaluator, candidate boundary, scripted comparator, and agent loop
* `candidates/baseline.py` — the starting candidate and the contract every candidate follows
* `tests/` — protocol tests covering the boundary, partition integrity, and the allowlist
* [`CLAUDE.md`](CLAUDE.md) — working notes and load-bearing facts for AI assistants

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

Four collections live under [`agu-26/data/`](agu-26/data/): the CIRA developmental predictors, HURDAT2 final
best track, the 2026 real-time SHIPS capture, and the format documentation.

Every raw payload is gitignored. Each collection keeps its README, `provenance.json`, and `files.sha256`
tracked, so a fresh clone carries the documentation and the checksums but not the bytes. Refetch from the
pinned URLs, then verify from inside a collection directory:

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
