# AGENTS.md

Guidance for AI coding assistants working in this repository.

## What This Repository Is

The research repository for Quantum Rise's AGU 2026 IN002 contribution on autoresearch applied to tropical cyclone
rapid intensification (TCRI).
A coding agent edits one candidate-model file, a fixed non-AI evaluator fits and scores it, and only a single
aggregate score returns to the agent.
The study asks whether a reduction in validation-partition (2016-2020) Brier score that the agent achieves through
model selection persists when the selected model is scored once on the locked test partition (2021-2023), which was
not used for fitting, selection, or feedback, and which safeguards make that comparison auditable.
It evaluates the automated model-selection process, not a new operational forecast.

## Where Things Are

* [`README.md`](README.md): overview, repository layout, and study design figures.
* [`docs/protocol.md`](docs/protocol.md): the protocol and the authoritative source for current state.
  Read it before reasoning about partitions, eligibility, metrics, or the agent/evaluator boundary.
* [`docs/agent-inputs.md`](docs/agent-inputs.md): everything a headless session receives, verbatim.
  `tests/test_agent_inputs.py` fails when it drifts from the code, so update it with any change to the task text,
  instruction, smoke test, starting file, history renderer, static-check rules, tools, or feature list.
* [`docs/safeguards.md`](docs/safeguards.md): the isolation evidence and every defect found while building the
  harness.
* [`docs/methods-basis.md`](docs/methods-basis.md): the published basis for every non-agent method.
* [`docs/references.md`](docs/references.md): full citations for every source cited or reviewed, grouped by
  peer-review status, with the sources behind each decision.
* [`docs/decision-log.md`](docs/decision-log.md): every protocol decision by the study lead, including choices the
  study lead questioned, pushed back on, or reversed, each with a heads-up for reviewers.
  Append an entry in the format the log describes, and add a dated row to the protocol's decisions table, when the
  study lead makes or challenges a methodological decision; scheduling and who does which task are not logged.
* [`docs/abstract.md`](docs/abstract.md): the submitted AGU IN002 abstract.
  Frozen: do not revise its title, abstract, plain-language summary, or submission metadata unless the submission is
  formally reopened and the user explicitly requests a change.
* [`docs/commit-map.txt`](docs/commit-map.txt): the original and current hash of every commit; a hash recorded
  before 3 December 2026 names the original history and is looked up here.
* [`data/README.md`](data/README.md): every collection, its provenance, and its parsing cautions;
  `data/dictionaries/` holds the `lsdiag` and `stext` field dictionaries and `predictor-table.csv`, the per-field
  table of every candidate-visible feature, which must change with the feature list.
* `src/tcri/`: the harness.
  `evaluator.py` owns the boundary, `cases.py` eligibility and partitions, `allowlist.py` what a candidate may see,
  `agent_loop.py` and `scripted_search.py` the two arms, `headless.py` and `sandbox.py` the agent session and its
  containers, `transcript_audit.py` the per-session audit, `realtime.py` the 2026 tables, and `final_scoring.py` the
  one-time scoring of frozen candidates.
* `sandbox/`: the Dockerfile, pinned requirements exported from `uv.lock`, and the egress allowlist.
* `candidates/start.py`: the contract-only stub every agent run starts from.
* `candidates/baseline.py`: the frozen logistic reference in the primary estimand; never shown to the agent.
* `tests/`: protocol tests, one file per area, checking the claims the report will make.
  Tests that start containers or reach the network run only with `TCRI_DOCKER_TESTS=1`.
* `runs/`: study runs; each run's logs, manifests, candidate files, and the per-case validation Brier losses of the
  Ladder's best candidate are tracked, while prompts and console logs stay outside Git.
  Session transcripts are archived in the Quantum Rise OneDrive folder
  `QR Agents - Documents/Research/tcri-autoresearch/run-transcripts` and listed in `runs/transcripts.sha256`.
  The development pilots are archived at `~/.tcri/archive/pilot-runs-2026`.

## Running It

```sh
uv sync                                    # Python 3.12 environment from the lockfile
uv run pytest                              # protocol tests
uv run python -m tcri.cli build-dataset    # parse and join the sources
uv run python -m tcri.cli resolve-identity # physical-cyclone mapping
uv run python -m tcri.cli prepare          # eligible population, partitions, references
uv run python -m tcri.cli check-identity   # physical-cyclone mapping against IBTrACS
uv run python -m tcri.cli rii-coverage     # SHIPS-RII stext matched to eligible cases, 2016-2023
uv run python -m tcri.cli sandbox-build    # agent, runner, and egress images; needs colima running
uv run python -m tcri.cli score candidates/baseline.py --isolation docker
uv run python -m tcri.cli scripted-search --budget 150
uv run python -m tcri.cli agent-loop --iterations 10 --backend stub
uv run python -m tcri.cli agent-loop --iterations 10 --backend headless --workdir runs/<name>
uv run python -m tcri.cli sandbox-build --arm wide-memory  # exploratory arm's images, on top of the primary ones
uv run python -m tcri.cli agent-loop --arm wide-memory --backend headless --workdir runs/<name>
uv run python -m tcri.cli artifacts --workdir runs/<name>  # candidate size, family, literals, predictors used
uv run python -m tcri.cli artifacts --importance --workdir runs/<name>  # permutation importance of each Ladder release
uv run python -m tcri.cli split-demo       # fixed baseline under three splits of the fitting period
uv run python -m tcri.cli floor-simulation # prospective floors from fitting data only
uv run python -m tcri.cli capture          # versioned retrieval of the NHC real-time sources
uv run python -m tcri.cli build-realtime   # the locked 2026 tables, from the capture
uv run python -m tcri.cli score-final --partition validation --candidate NAME=PATH
uv run python -m tcri.cli estimand --validation <npz> --locked <npz>
uv run python -m tcri.cli reconcile-audit --entry-utc <utc> --reason <text>
uv run python -m tcri.cli acknowledge-interrupted --unlock-utc <utc> --reason <text>
```

Scripted search, the agent loop, and final scoring run every candidate in the runner container and refuse to run
otherwise; `score --isolation process` remains as a development tool and says so.
A workdir that already holds a run log is refused unless `--resume` is passed.
`score-final` on a locked partition needs the unlock described in the plan and is a one-time protocol event.

The `headless` backend runs one sandboxed Claude Code session per iteration, signed in with a Claude subscription
token from `claude setup-token`, read from `CLAUDE_CODE_OAUTH_TOKEN` or `~/.tcri/oauth-token`.
No API key is used anywhere in this study; do not add an API-key backend or pass `ANTHROPIC_API_KEY` into a container.
The `stub` backend needs no token and exists to exercise the harness; it still scores in the runner container, so it
needs colima running and a current runner image.
Stub results are not autoresearch results and must never be reported as such.

## Load-Bearing Study Facts

These are easy to get wrong by reasoning from general ML habits instead of the plan.

* Four chronological partitions: fitting 1982-2015, agent-visible validation 2016-2020, locked historical test
  2021-2023, and the 2026 season.
  All cases from one physical cyclone stay in one partition.
* The agent sees one Ladder score per candidate, released only on a significant paired improvement (Blum & Hardt
  2015); otherwise the best so far repeats.
  No case-level results, labels, identifiers, logs, or filesystem paths, and no locked data is ever mounted where the
  agent runs.
* The evaluator owns data loading, partitions, preprocessing, outcomes, scoring, and the physical-cyclone mapping.
  The agent edits one candidate-model file.
* Each iteration is a fresh agent session; prior attempts arrive through a deterministic renderer over an
  append-only log.
* Target: the probability that maximum sustained wind rises by at least 30 kt over the following 24 hours, at 00,
  06, 12, or 18 UTC initializations.
* Primary population: numbered `AL` and `EP` tropical cyclones, tropical status at initialization, valid winds at t=0
  and t+24, no `80`-`89` identifiers, and the position-only land rule.
  Invests, subtropical and extratropical stages, and `CP` initializations are excluded.
  The land rule tests best-track centers against Natural Earth 1:10m land, excluding a case over land at t=0 or for
  more than one hour of the window (`src/tcri/landmask.py`); it must never condition on stage or intensity inside the
  window, because the population would then depend on the outcome.
* Primary metric: mean Brier score against a frozen fitting-period event-frequency reference and, on the matched
  subset only, the operational SHIPS-RII probability.
  Inference uses paired Brier differences; skill scores are descriptive only.
* Primary estimand: the selected candidate's validation-to-locked-test change minus the frozen baseline's change on
  the same cases, so temporal shift is not mistaken for adaptive overfitting.
* Positive-lead columns are excluded: in developmental files they are post-initialization analyses along the best
  track, and in real-time `lsdiag` they describe an operational forecast track.
* Consecutive cases from one cyclone are not independent: uncertainty uses paired resampling by physical cyclone, and
  no season-level bootstrap is used.
* The prospective boundary is the end of the agent model's training-data cutoff month (`config.PROSPECTIVE_BOUNDARY_UTC`,
  June 2026 for the current model); move it only if the agent model changes.
  No 2026 case is scored before the protocol freeze or before 2 December 2026.

## No Study Statistics In Auto-Loaded Files

A coding agent run with this repository as its working directory auto-loads this file before it takes any action,
so anything written here reaches it with no code path, tool call, or log entry.
Partition sizes, event rates, reference values, or scores written here would hand an agent locked-partition
statistics and a target to beat.

Rule: no scores, partition sizes, event rates, or reference values in this file, in `README.md`, or in anything else
auto-loaded from the repository root.

A second rule applies while the study is in progress: Markdown documents hold rules, decisions, and methods, not
measured counts, coverage figures, costs, or scores, because those go stale as the data and code change.
Name the CLI command that produces a number instead of copying the number.
Protocol constants (thresholds, budgets, seeds, floors) and values from the literature are not measurements.
Measured results belong in the final report, written at the end, which must never be on a filesystem an agent can
reach.

## Qualitative Facts Established By The Build

* Only a few ocean and climatology rows carry -6 and -12 h values in the developmental record, and the 2026 real-time
  files leave those slots blank, so no lagged value is exposed; the evaluator drops columns with no observed value in
  the fitting partition, using that partition alone.
* The developmental files contain no invests and no `80`-`89` training systems; that problem is real-time only.
* Every basin crossing carries two ATCF identifiers detected at exactly 0.0 km, and no cross-basin pair falls between
  0 and 500 km, so the merge threshold is not load-bearing.
* The physical-cyclone mapping agrees with IBTrACS for every Atlantic and eastern-Pacific identifier from 1982 to 2023
  once IBTrACS is restricted to NHC-sourced rows, apart from the Cesar/Douglas merge made on domain review.
* Both 2026 partitions are built by `tcri build-realtime` from the `capture2026` capture, and both are locked; a
  case is prospective when its cyclone's genesis follows the prospective boundary.

## Working With The Data

* Join real-time `lsdiag` and `stext` on the 14-character stem, never on storm number alone; invest numbers `90`-`99`
  are reused.
* Preserve blank leading columns in the fixed-width files, and handle every missing-value sentinel listed in
  [`data/README.md`](data/README.md).
* Field-level interpretation belongs in the data dictionaries, not in analysis code or filenames.
* 2026 data come only from `tcri capture`, which versions every retrieval and never overwrites retained bytes.
  `rt2026/` is a manual snapshot fetched 2026-08-03 to 2026-10-14; no scored path reads it.
* An audit date is not a data date; do not extend a coverage endpoint because the live directories were checked later.

## Research, Not Software Development

This is a research project, not a software product.
Every result and method must be defensible, but get there with ordinary research practice rather than engineering:
try things in a scratch location, look at the output, throw away what was only a check, and rework when needed.

* Build only what the study's claims depend on; a one-off check (a plot, a quick script, a visual inspection) stays
  in scratch and is recorded as a sentence stating what was checked and what was found.
* Do not add generators, configuration layers, or tests for artifacts that do not need to persist.
* Tests guard the protocol's claims and the agent/evaluator boundary, not every helper.
* When in doubt, choose the simpler option and say what it does not cover.

## Writing

Every piece of writing in this repository, and every explanation of the study written for the study lead or for
reviewers, must let a reader with no prior knowledge of the work interpret it and reproduce the work.
Write as a peer-reviewed earth-science paper would: implicit or informal phrasing obscures what the study does.

* Name each quantity, dataset, partition, period, and procedure explicitly.
  Write "the reduction in validation-partition (2016-2020) Brier score of the selected model relative to the frozen
  baseline", not "a gain"; write "persists when scored on the locked test partition (2021-2023), which was not used
  for fitting, selection, or feedback", not "survives on unseen data".
* Define each term of art at first use (for instance the Ladder, the primary estimand, the null-label control, and the
  agent loop), and give each partition its years.
* State what was measured and how, rather than using metaphors such as "leak", "survive", or "carry information"
  without a definition.
* Phrase negatives with the subject stated and the verb negated: "outcomes were not read", "the literature reviewed
  does not specify", "a scoring ledger does not exist"; not "no outcome was read" or "no source specifies".
* Keep hedges and limitations; report a number with its uncertainty and method rather than replacing it with an
  adjective.
* Do not use em dashes or the word "genuinely".

## Conventions

* Follow the `markdown-style` skill for any Markdown here: one sentence per line, Title Case headings, `*` for
  first-level bullets.
* State provenance and limits explicitly; vague claims about data or results are a defect, not a style preference.
* Keep documentation in the files listed above rather than adding new ones.
* Name things for what they are; do not reintroduce event- or venue-named folders such as `agu-26/`.

## People

* Annie Britton (Quantum Rise): study lead and abstract author.
* The study lead reviewed the predictor allowlist and case-eligibility rules before the protocol freeze on
  5 November 2026; any later change to them needs her approval and a dated decision-log entry.
