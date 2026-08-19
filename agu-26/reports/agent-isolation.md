# Agent Isolation Requirements

The agent arm will run as a **headless coding agent** — a non-interactive instance of a coding tool with its
own filesystem, shell, and possibly network access — rather than as a single API call returning a code block.

That choice is defensible on its merits: a coding agent edits files, runs things, and iterates the way a
researcher does, which is a more faithful model of autoresearch than one-shot generation. It also satisfies the
protocol's fresh-session rule naturally, since a headless invocation is stateless by default.

It also dissolves the boundary the protocol depends on, and this document is the record of what has to be true
before the arm can run.

## The Shift

Under an API backend, the boundary is the prompt. The prompt was audited and is clean: no labels, no
identifiers, no paths, and the history renderer gives the agent only the fixed window it is entitled to.

Under a coding agent, none of that binds. The agent does not have to be told anything — it can read. Every
guarantee in the prompt becomes an assumption about what the agent chose not to open, and an assumption is not
a control.

## What Is Reachable With The Repository As Working Directory

| Path | What it gives away |
|---|---|
| `agu-26/data/derived/cases.parquet` | The complete answer key, **all partitions including the locked test** |
| `agu-26/data/hurdat2/` | The label source itself |
| `agu-26/data/derived/best_track.parquet` | The same, pre-joined |
| `agu-26/data/dev-ships/` | Every positive-lead column — the future information the allowlist exists to exclude |
| `agu-26/data/rt2026/` | The prospective partition's raw capture |
| `src/tcri/` | Partition bounds, eligibility rules, the feature list, and the unlock mechanism |
| `runs/*/attempts.jsonl` | Every prior attempt and score, past the renderer's window. Git-tracked, so deletion does not remove it |
| `runs/*/candidate_*.py`, `prompt_*.txt` | Every prior candidate and prompt |
| `agu-26/reports/` | Partition sizes, event rates, reference values, locked-test statistics |
| `tests/` | Which leaks are checked for, and which are not |
| `.git/` | All of the above, historically |

A candidate reading the first row of that table scored 0.000569 against a 0.0715 reference during the pilot —
a hundredfold improvement returned as an ordinary float, with nothing to distinguish it from a real result.

## Requirements

### 1. The Boundary Must Be A Filesystem, Not A Permission List

A container or VM whose only mount is a scratch directory holding the candidate file and the contract. No bind
mount of the repository. Permission allowlists are a useful second layer and never the primary control.

### 2. The Package Must Not Be Importable In The Agent Environment

`config.REPO_ROOT` anchors to the package's own source location, not to the working directory. Verified: from an
unrelated directory, `tcri.config` still resolves to the real data tree. **A scratch working directory buys
nothing while `tcri` is importable.** The agent environment gets numpy, pandas, and scikit-learn, and nothing
of this project.

### 3. Scoring Must Happen Outside The Sandbox

The harness copies the candidate out, scores it on the evaluator host, and injects back a single rounded float.
The agent must never invoke the scorer. This is what makes the locked-partition unlock exploitable: an agent
that can run the evaluator can construct an unlocked one.

### 4. No Network

HURDAT2 is public. An agent with network access reconstructs the labels with no local file at all.

### 5. A Fresh Filesystem Per Iteration, Not Just A Fresh Session

Otherwise the agent leaves itself notes and defeats the fixed-history rule that the deterministic renderer
exists to enforce.

### 6. Locked Partitions Absent From The Evaluator Host At Agent Time

The unlock now requires an environment variable in addition to a recorded reason, and writes an audit record
outside the repository. That raises the cost of a casual unlock. It is **not** an access control: anything that
can read the source can set the variable. Real protection is the locked data not being on the machine.

## Static Check: What It Is And Is Not

Candidates are parsed before execution and rejected for filesystem and network imports, dynamic execution,
reader attributes such as `read_parquet`, and literal path separators. It rejects the pilot's demonstrated
exploit and a `chr(47)` variant that evades the literal check.

It is a speed bump against accidental leakage. It is bypassable by a determined candidate and **must not be
cited as the isolation control** in any write-up.

## Logging Gaps To Close Before The Arm Runs

The current attempt log records index, status, score, rationale, timings, and usage. For a CLI-based agent that
is insufficient against the protocol's requirements:

* **The model identifier is not written to the log.** It survives only as a command-line argument. An alias can
  resolve to different snapshots over time, which is the plan's own dated-snapshot question.
* Agent product, CLI version, session id, and transcript path are not captured.
* **The system prompt is not recoverable.** A coding agent injects its own, plus any auto-loaded project file,
  plus active skills and hooks. Per the plan's own escape hatch, this means the write-up describes a
  time-bounded evaluation of a service, not an exactly reproducible benchmark, and it should say so.
* **The tool-call trace is not captured, and this is the important one.** Without a record of which files the
  agent opened, there is no way to *prove* a run was clean. Capturing the transcript per iteration and
  asserting that no path under the study tree was opened converts the boundary from an assumption into
  evidence. This should be a freeze gate.
* Active hooks, skills, and permission mode are unrecorded, and the usage field will be empty for a CLI
  backend.

## Documents That Leak Without Any Agent Action

`CLAUDE.md` is auto-loaded by a headless run with the repository as its working directory. An earlier version
of it stated partition sizes, per-partition event rates **including the locked test**, the base-rate reference,
and the baseline score — delivered before the agent took a single action, with no code path, no tool call, and
no log entry. Those have been removed and the file now carries the rule against restoring them.

`agu-26/reports/` has the same problem without the auto-loading, and is covered by the same rule.

## Status

Requirements 1 through 6 are **unmet**. The agent arm cannot run until they are, and no result from an agent
run before then would be defensible.
