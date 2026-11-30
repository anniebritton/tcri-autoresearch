# Safeguards

This document records what keeps the agent arm honest: the isolation it depends on and the evidence for each part,
the review findings that shaped it, and every defect found while building the harness.
The protocol it serves is [`protocol.md`](protocol.md).
It holds no measurements; the pilot runs that exposed these defects are archived outside the repository at
`~/.tcri/archive/pilot-runs-2026`, and their numbers remain in Git history.

## Isolation

The agent arm is a headless coding agent with its own shell and filesystem, not a single API call that returns a
code block.
That is a more faithful model of autoresearch, and it moves the boundary: under an API call the prompt is the
boundary, but a coding agent does not have to be told anything, because it can read.
With the repository as its working directory, an agent could reach the answer key for every partition
(`data/derived/`), the label source (`data/hurdat2/`), every positive-lead column (`data/dev-ships/`), the 2026
capture, the evaluator and its unlock mechanism (`src/tcri/`), every prior attempt (`runs/`), and all of it again
through `.git/`.
In the pilot, a candidate that read the case table returned a near-perfect score as an ordinary float, with nothing
to flag it.

### Requirements And Evidence

| Requirement | How it is met | Evidence |
| --- | --- | --- |
| 1. The boundary is a filesystem, not a permission list | The agent container mounts one private scratch directory, created outside the repository per iteration, as `/work`; root is read-only and home is an empty tmpfs | `test_agent_container_sees_no_repository_or_home` |
| 2. The package is not importable | Neither image contains `tcri`, which anchors to its own source location and would find the data tree from any directory; the runner holds only `candidate_runner.py` | `test_agent_image_cannot_import_the_package` |
| 3. Scoring happens outside the sandbox | The harness copies `candidate.py` out and scores it in runner containers with no network, one to fit and one fresh container per prediction batch | `test_runner_cannot_read_the_answer_key`, `test_runner_has_no_network`, `tests/test_batched_prediction.py` |
| 4. No network | The agent network is Docker-internal; its only exit is a proxy allowing `CONNECT api.anthropic.com:443`, since HURDAT2 is public | `test_agent_container_reaches_only_the_model_provider` |
| 5. A fresh filesystem per iteration | A new container and scratch directory every iteration, both discarded, so the agent cannot leave itself notes | Structural; scratch directories are never reused |
| 6. Locked data absent at agent time | Partly: no container can reach the host disk, but the locked rows still exist on the evaluator host | Stated as a limitation, not claimed as met; a separate evaluator computer was not adopted (decision log, 2026-10-27) |

The unlock requires an environment variable carrying a recorded reason and writes an audit record outside the
repository.
That raises the cost of a casual unlock but is not an access control, because anything that can read the source can
set the variable; real protection is the locked data not being on the machine.

### Holes Found By Review

An adversarial review of the first sandbox found two high-severity holes, both closed before any session ran.

* **The agent's shell held the credential.**
  The token was an environment variable, so a shell command could start a second `claude` session with default
  tools, including server-side web search the proxy cannot see.
  The token arrives on stdin and reaches the CLI as a file descriptor drained at startup; it is absent from every
  process environment, command line, home-directory file, and `docker inspect`, and the CLI, `node`, and `npm` are
  off the shell's `PATH`.
  The token still exists in the CLI's memory; the Docker VM's Yama `ptrace_scope` of 1 stops the agent's commands
  from reading it, and the scope is recorded in every run manifest.
  `test_token_is_invisible_inside_the_agent_container` checks all of this with a probe token.
* **The host followed a symlink the candidate planted.**
  Returned files were copied with a call that follows links, so a candidate could make the host read any file under
  the home directory and return it as predictions or as prior code.
  Returned files are opened without following links and accepted only as regular files under a size cap
  (`test_runner_cannot_return_a_symlink_to_a_host_file`).

Lower-severity findings were also closed: an audit-failed session's rationale does not reach later prompts; one
crashing candidate does not end a run; scratch directories are owner-only and containers run as the host user;
transcripts are kept out of Git and redacted of the token; base images are pinned by digest.

### Static Check And Transcript Audit

The static check rejects the modules, names, and reader and writer attributes listed in the task text
([`agent-inputs.md`](agent-inputs.md#the-task-text)), `global` and `nonlocal`, and literal path separators outside
docstrings.
It is a speed bump, not the isolation control, and must never be cited as one; a mutable module-level container,
for instance, defeats the `global` rule.
`tests/test_agent_inputs.py` checks that each clause of the task text lists exactly the check's modules, names, and
attributes, and that the examples the text gives are rejected.

A `PreToolUse` hook (`sandbox/boundary_hook.py`) refuses a tool call that takes a known route before it runs and
tells the agent why, so the session continues; the transcript audit applies the same rules from the same file,
records each refused call, and fails the iteration only if a rule-breaking call ran.
A real session on 2026-10-29 confirmed that the hook loads under the study's launch flags and that a refused call
does not run, and the agent loop refuses an agent image whose hook files differ from the checkout.
Both are pattern checks that a determined session could evade, so neither is cited as an isolation control.
The study's claims rest on the container, the network policy, and the absent credential.

### Unlock Audit Reconciliation

Locked scoring requires the final-scoring ledger to account for every unlock in the unlock audit
(`~/.tcri/unlock-audit.jsonl`), which every unlock writes and which is the authoritative record.
Only the study lead may reconcile an unlock that was not a scoring, with

```sh
uv run python -m tcri.cli reconcile-audit --entry-utc <utc> --reason <text>
```

where `<utc>` is the entry's `utc` value exactly as it appears in the audit; the command refuses a value that names
no unlock or one already accounted for, appends an `audit_reconciled` event to the ledger, and leaves the audit
untouched.
`tcri score-final` holds the ledger lock from its pre-check through the unlock and the scoring.
A locked session whose process is killed outright writes neither a scored nor a failed entry for the candidate it
was fitting, so the ledger would refuse that candidate for good although it was never scored.
Only the study lead may acknowledge such a session, with

```sh
uv run python -m tcri.cli acknowledge-interrupted --unlock-utc <utc> --reason <text>
```

where `<utc>` is the session's `unlock_utc` in the ledger.
The command holds the ledger lock, so no scoring session can still hold it, and the study lead confirms beforehand
that no runner container from the session is left.
It refuses a session that completed, ended with an error, or wrote an output file (including the baseline's stored
predictions), a session with no candidate left open, and a candidate already acknowledged once; otherwise it appends
one `final_scoring_interrupted` event per open candidate, after which that candidate may be scored once more.
A killed process also skips the cleanup of its temporary directories, which can hold the partition's features, so
the study lead deletes any `tcri-batches-*` and `tcri-candidate-*` directories the session left in `$TMPDIR`.
Running with a different `HOME` or `TCRI_UNLOCK_AUDIT_PATH` starts a separate audit, which the code cannot prevent
but which is detectable, because every scoring output records the audit path, the ledger path, and the session's
unlock time.
The two 2026-10-15 entries with reason `test` are reconciled
([`decision-log.md`](decision-log.md#2026-10-27-unlock-audit-entries)).

### The Exploratory Wide-Memory Arm

The wide-memory arm, declared on 18 November 2026
([`decision-log.md`](decision-log.md#2026-11-18-exploratory-wide-memory-arm)), runs in its own agent and runner
images (`sandbox/Dockerfile.wide`), which are the primary images with LightGBM, XGBoost, CatBoost, and statsmodels
added and the same mounts, network policy, users, and limits.
Each records the ID of the primary image it was built on, and the harness refuses an arm image whose base is no
longer the current primary image or that does not hold this checkout's runner or hook files.
`tcri score-final` refuses, before any unlock, a primary-arm session holding a candidate that refers to one of the
added libraries, which would fail in the primary runner and consume its one locked scoring, and a null replicate of
the other arm.
The static check adds rules against the added libraries' model-file methods and keywords for that arm's candidates;
a data file passed to a library by name is not caught, which reaches nothing under docker isolation because every
step mounts a fresh directory on a read-only root filesystem
([`agent-inputs.md`](agent-inputs.md#libraries-in-the-wide-memory-arm)).
The arm's history shows a failed candidate's exception type when it is one of twelve common built-in exceptions.
A candidate can choose which to raise, so each failed attempt can pass one of about a dozen names, chosen from what
the candidate sees in fit (fitting-partition features and labels) or in predict (one batch of validation features),
to later sessions outside the Ladder; validation labels never reach the runner, and the error message is never shown
([`agent-inputs.md`](agent-inputs.md#history-in-the-wide-memory-arm)).

### Open

* The colima VM's SSH port is reachable from the agent network; it requires a key the container does not have, and
  the audit fails any `ssh` command.
* A session that cannot reach the provider retries for the full session timeout, which costs wall time only; three
  consecutive failed sessions end the run.
* Requirement 6 is met only in part: the locked rows remain on the computer that runs the evaluator, so investigator
  access is recorded by the unlock audit and the final-scoring ledger rather than prevented.
* A host operating-system error during scoring, such as a full disk, is logged as a failed candidate rather than
  stopping the run, and the rendered history does not show the error text; on 5-6 November 2026 a full disk ended the
  first attempt at primary run 1 this way (decision log, 2026-11-06).
  The code is frozen, so colima is restarted and free disk space checked before each run instead.
* `score --isolation process` is a development tool: on that path batches of one scoring can share files, and
  writers the static check does not list, such as `shelve`, remain open; the container is the only boundary.

## Defects Found

These were found in pilot runs and adversarial reviews between August and October 2026, and each is fixed.
The first three, and the cross-batch linking leak, would each have invalidated the study's central claim.

* **Eligibility conditioned the population on the outcome.**
  A missing SHIPS `DELV` at +24 h was read as a land crossing, but `DELV` at that lead is the intensity change
  itself; most removed cases were far from land and had become remnant lows or extratropical by +24 h, removed cases
  were almost never events, and the removal rate rose across exactly the boundary the study measures.
  The position-only land rule replaced it.
* **The auto-loaded instructions file held locked-partition statistics.**
  It listed partition sizes, per-partition event rates including the locked test, the base-rate reference, and the
  baseline score; they were removed, `AGENTS.md` states the rule against restoring them, and no session's working
  directory is the repository.
* **The candidate could read the answer key off disk.**
  The candidate subprocess ran as the invoking user beside the labelled case table, and the exposed fields identify
  most validation cases uniquely even without it.
  The static check was added as a speed bump, and the container became the control.
* **Row order was a case identifier.**
  Validation rows arrived sorted by cyclone and time, so neighbouring rows shared a storm and an outcome predicted its
  neighbour's.
  Rows are now permuted with a recorded seed.
* **All validation cases in one call let a candidate link storms.**
  With `day_of_year`, `init_lat`, `init_lon`, and `init_intensity_kt`, a candidate could find each case's partner one
  day later in the same storm and read that partner's initial intensity, which is its own outcome.
  A candidate that fits nothing beat the baseline that way, and the gain would have survived on the locked test,
  corrupting the estimand rather than showing as overfitting.
  The contract became `fit` and `predict`, with prediction in batches of at most one case per cyclone, each in a fresh
  container; a second review showed that on the host, batches could still share rows through files, which is why
  every reported result is scored in the container.
  Rescored this way, the linking candidate does no better than a constant, and the baseline is unchanged.
* **The score itself was a label channel.**
  Brier expands to `mean(p²) − 2·mean(p·y) + mean(y)`, so each query returns a chosen linear functional of the labels,
  and at six decimals a probe recovered individual labels exactly.
  Rounding narrowed the channel but carries no bound, which is why the Ladder now decides what is released.
* **An evaluator rule the agent could not see.**
  In the headless pilot, a docstring reading "linear/boosted" was rejected by the path-separator rule, and the agent
  saw only `rejected_static_check`.
  Docstrings are now exempt, and the task text lists every rule the check enforces.
* **A session that never reached the model was scored.**
  A malformed token produced a session logged as `ok` with the untouched starting file's score; such sessions are now
  `agent_error` and unscored.
* **Undocumented fields reached candidate code.**
  The unconfirmed-source exclusion named rows that exist only in the 2026 capture, so it excluded nothing
  historically, while `X*` rows defined in no source were exposed; they are now excluded.
* **An empty column broke one model family and not another.**
  The lead rule produced columns with no observed value; gradient boosting failed in its binner while logistic and
  forest runs passed through an imputer that silently drops empty columns.
  The agent would have learned to avoid the family that produces the best score; the evaluator now drops such columns
  using the fitting partition alone.
* **Labels were exposed to an unhandled sentinel.**
  HURDAT2 carries `-99` beside the documented `-999`; none reached the case table, and any non-positive wind or
  pressure is now missing.
* **New-year-crossing cases were silently lost.**
  Zeta's January 2006 cases took the year from the season identifier and found no best-track match; the year now
  comes from the observation date, and the cases are recovered.
* **Basin-crossing deduplication discarded labelled records.**
  SHIPS writes byte-identical predictor blocks under both identifiers, so the tie-break always kept the Atlantic leg,
  even where only the Pacific leg had a label; a labelled record is now preferred first.
  The Atlantic tie-break also assigned eastern-Pacific cases of Bonnie (2022) and Otto (2016) to the Atlantic;
  the second step keeps the record for the basin the centre was in, from IBTrACS.
* **The first null generator kept learnable signal.**
  Stratifying on each cyclone's event class and initial intensity let a model fitted on null labels discriminate
  null-validation events, and initial intensity is itself a candidate feature; neither stratum is used, and grouping
  is by basin alone (decision log, 2026-10-27).

## Check Coverage

* The temporal-validity check is a name-level backstop inside `Evaluator.matrices`: it cannot catch a value parsed
  onto the wrong slot, which the time-alignment check covers, and it trusts derived fields to be valid at t=0.
* The provenance check detects an overwrite after the label join, not an a-deck substitution inside the best-track
  table; for developmental data the time-alignment check catches that incidentally, because the SHIPS header
  intensity is best track, but real-time data have no such cross-check.
* The partition-integrity check also rejects distinct physical identifiers sharing a best-track fix, which assertions
  keyed on `physical_id` alone would miss.
* The units check, the time-alignment check, and the timing part of the interval check read no outcome and run on
  every partition without an unlock; the provenance check and the label part of the interval check run only on
  partitions the evaluator may read.
* The evaluator is deterministic: the stub backend repeating earlier code reproduces earlier scores exactly.
  Before every fit and every prediction batch, the runner seeds Python's and NumPy's global generators
  (`candidate_runner.SEED`) and runs with a fixed hash seed (`config.RUNNER_HASH_SEED`), so a candidate that draws
  from those generators without a seed of its own, or that orders columns by iterating a set of names, also refits
  to the model the Ladder scored.
  A candidate that seeds itself from the clock or from operating-system entropy can still refit differently, so
  validation scoring compares each selected candidate's refit losses with the per-case losses the Ladder stored for
  it and records whether they match (`final_scoring.ladder_reproduction`).
* The memory limit is not enforced under macOS process isolation, where `RLIMIT_AS` raises and is swallowed; the
  container applies its own limit.
