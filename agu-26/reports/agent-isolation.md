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
reader and writer attributes such as `read_parquet`, `save`, `to_pickle`, and `write_text`, the same names imported
directly (`from numpy import load`), and literal path separators. It rejects the pilot's demonstrated exploit and a
`chr(47)` variant that evades the literal check.

It is a speed bump against accidental leakage. It is bypassable by a determined candidate and **must not be
cited as the isolation control** in any write-up.

It also rejects `global` and `nonlocal`, the visible forms of state carried from one `predict` call to the next.
A mutable module-level container defeats that check.
The control for cross-batch state in memory is that every prediction batch runs in a fresh process or container.
Only the container also removes files as a channel: on the host, a review on 2026-10-15 passed rows between batches
through files beside the batch directory and through the shared model pickle.
Every reported result is therefore scored in the runner container.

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

As of 2026-10-14, requirements 1 through 5 are met by `sandbox/` and `src/tcri/sandbox.py`, and 6 is met in part.
The arm has not yet run against the model, so none of this has been exercised by a real session.
An adversarial review of the first implementation found two high-severity holes, both closed before any session ran; they are recorded below because the failure modes will recur in any rebuild.

| Requirement | How it is met | Evidence |
|---|---|---|
| 1. Filesystem boundary | The agent container mounts one private scratch directory, created outside the repository per iteration, as `/work`; root is read-only and home is an empty tmpfs | `test_agent_container_sees_no_repository_or_home` |
| 2. Package not importable | Neither image contains `tcri`; the runner image contains only the standalone `candidate_runner.py` | `test_agent_image_cannot_import_the_package` |
| 3. Scoring outside the sandbox | The harness copies `candidate.py` out and scores it in runner containers with no network: one fits from the fitting bundle, then one fresh container per prediction batch mounts only that batch, which holds at most one case per physical cyclone | `test_runner_cannot_read_the_answer_key`, `test_runner_has_no_network`, `tests/test_batched_prediction.py` |
| 4. No network | The agent network is Docker-internal; its only exit is a proxy allowlisting `CONNECT api.anthropic.com:443` | `test_agent_container_reaches_only_the_model_provider` |
| 5. Fresh filesystem per iteration | A new container and a new scratch directory every iteration, both discarded | Structural; scratch directories are never reused |
| 6. Locked data absent at agent time | **Partly.** No container can reach the host disk, but the locked rows still exist on the evaluator host | Stated as a limitation, not claimed as met |

### Holes Found By Review And How They Were Closed

* **The agent's shell held the credential.**
  The first build passed the subscription token as an environment variable, which every shell command inherits.
  A command could start a second `claude` session with default tools, including server-side web search that the proxy cannot see, and the audit would not have seen its tool calls.
  With web access, initialization position, time, and intensity would identify validation cases in public best track.
  Now the token arrives on stdin and reaches the CLI as a file descriptor that is drained at startup.
  It is absent from every process's environment and command line, from home-directory files, and from `docker inspect`; the CLI, `node`, and `npm` are off the shell's `PATH`; and the session is offered only `Bash`, `Edit`, `Glob`, `Grep`, `Read`, and `Write`.
  The token still exists in the CLI's memory.
  The Docker VM's Yama `ptrace_scope` of 1 stops the agent's commands, which are the CLI's descendants, from reading it, and the scope is recorded in every run manifest because it is a VM property.
  `test_token_is_invisible_inside_the_agent_container` checks all of this with a probe token.
* **The host followed a symlink the candidate planted.**
  The runner returned predictions by leaving a file in its mount, and the host copied it with a call that follows links, so a candidate could make the host read any file under the home directory and return it as predictions.
  The same applied to `candidate.py` coming back from the agent container, which would have shown a host file to later sessions as prior code.
  Returned files are now opened without following links and accepted only as regular files below a size cap.
  `test_runner_cannot_return_a_symlink_to_a_host_file` covers it.

Lower-severity findings also closed: an audit-failed session's rationale no longer appears in later prompts; one candidate that crashes the evaluator no longer ends a run; scratch directories are owner-only and containers run as the host user; transcripts are kept out of Git and redacted of the token as a second layer; base images are pinned by digest.

### Unlock Audit Entries

The unlock audit at `~/.tcri/unlock-audit.jsonl` holds two entries, at 2026-10-15 01:47 and 02:31 UTC, both with reason `test`.
They were written while a builder was developing `tests/test_final_scoring.py`, by an earlier version of that test that unlocked a synthetic evaluator without redirecting the audit path.
The synthetic evaluator replaces the case table with generated data, so no real locked partition was materialized; the current tests leave the real audit unchanged, verified by hashing it before and after a run.
A repository-wide test fixture now redirects the audit, ledger, and final-scoring paths for every test, so this cannot recur.
No locked partition has been opened.

Locked scoring now requires the final-scoring ledger to account for every unlock in the audit, either through the scoring session that made it or through an explicit acknowledgement.
**The study lead must reconcile both entries before the first locked scoring**, or that scoring is refused:

```sh
uv run python -m tcri.cli reconcile-audit --entry-utc <utc> --reason <text>
```

`<utc>` is the entry's `utc` value exactly as it appears in the audit, and the command refuses a value that names no audit unlock or one already accounted for.
It appends an `audit_reconciled` event to the ledger and leaves the audit untouched.
The entries have not been reconciled; that is a statement only the study lead can make.

The same rule applies to any later unlock that never reaches scoring, such as a crash during data preparation.
`tcri score-final` holds the ledger lock from its pre-check through the unlock and the scoring, so concurrent sessions run one after another instead of each refusing the others' unlocks.

The ledger and the audit are both local files under `~/.tcri`.
The unlock audit is the authoritative record, because every unlock writes it.
Running with a different `HOME` or `TCRI_UNLOCK_AUDIT_PATH` starts a separate audit and ledger, and the code cannot prevent that.
It is detectable afterwards: every scoring output records the audit path, the ledger path, and the session's unlock time, and an output whose unlock is missing from the canonical audit was produced under another one.

### What Remains Open

* **The colima VM's SSH port is reachable from the agent network.**
  It accepts connections and requires a key the container does not have.
  It is extra attack surface, not a demonstrated path, and the audit fails any `ssh` command.
* **The transcript audit is evidence, not a control.**
  It fails sessions that try known routes and records everything else, but a session can disguise intent, for example by writing a script and running it.
  The controls are the container, the network policy, and the absent credential.
* **A session that cannot reach the provider retries for the full 20-minute timeout.** This costs wall time only.
* **Requirement 6** needs the evaluator to run from an exported open-partition bundle on a host without the locked data.
* **The runner image predates batched prediction.**
  `tcri sandbox-build` must be rerun before any scoring under `docker`.
  Until then the agent loop and final scoring refuse to start under `docker`, and the three runner-container tests skip.

The study's claims rest on the container and network boundary, not on the audit or the static check.
