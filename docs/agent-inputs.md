# What The Agent Receives

This document gives every input a headless agent session receives, verbatim, with the reason for each.
It is the reviewer's view of the agent arm: what the agent was told, what it started from, what it could see and
run, and what came back.
The protocol around it is in [`protocol.md`](protocol.md).

`tests/test_agent_inputs.py` fails if any verbatim block below drifts from the code that produces it,
so this text is the text the agent saw.

## One Iteration In Brief

1. The harness creates a new scratch directory outside the repository and writes five files into it.
2. A new container mounts that directory as `/work` and nothing else.
3. Claude Code starts in `/work` with a one-line instruction, a pinned model, and six local tools.
4. The agent reads `TASK.md`, edits `candidate.py`, may run `smoke_test.py`, and writes `RATIONALE.txt`; a tool call
   that breaks a boundary rule is refused before it runs, and the agent is told why and continues.
5. The container is destroyed; the harness keeps `candidate.py`, `RATIONALE.txt`, and the session transcript.
6. The transcript is audited, and only a session in which no rule-breaking call ran is scored.
7. The evaluator fits and scores `candidate.py` in separate runner containers the agent never touches.
8. The Ladder decides which score is released, and the attempt is appended to the run log.

The next session starts from nothing but the log, through steps 1-8 again.

## Files In The Scratch Directory

| File | Contents | Why |
| --- | --- | --- |
| `TASK.md` | The task text below, then the rendered history of prior attempts | The only description of the problem the agent gets |
| `candidate.py` | The current Ladder best, or the starting stub on the first iteration | The one file the agent may change |
| `features.csv` | Each candidate-visible feature's name, definition, units and scaling, and valid time; no values | Lets the agent engineer features from documented meanings rather than from what its model recalls about SHIPS codes |
| `smoke_test.py` | A crash and pickling check on random arrays | Catches broken files before they cost a scored query |
| `smoke.npz` | Random arrays of the real column count | Input for the smoke test; carries no study value |

No study data, label, case identifier, score detail, or repository file is in the directory or anywhere else in
the container.
The container image holds Python, numpy, pandas, scipy, scikit-learn, and the Claude Code CLI, and not the `tcri`
package.

## The Instruction

The CLI is started with this instruction as its prompt, so the session reads `TASK.md` first.

```text
Read TASK.md, then revise candidate.py to improve its validation score. Run python smoke_test.py before you finish. Write one sentence explaining the change to RATIONALE.txt.
```

## The Task Text

`TASK.md` opens with this text, unchanged across every iteration and every run.
Its SHA-256 is recorded in each run manifest as `contract_sha256`.

```markdown
# Task

You are revising one Python file, `candidate.py`, that predicts tropical-cyclone rapid
intensification: the probability that maximum sustained wind rises by at least 30 kt
over the next 24 hours.

The file must define exactly these two functions:

    def fit(fit_x, fit_y, feature_names):
        # returns a fitted model: any object that can be pickled

    def predict(model, x, feature_names):
        # returns one probability in [0, 1] per row of x

`fit_x` is a float64 array of shape (n_fit, n_features) and `fit_y` holds 0/1 outcomes.
`x` has the same columns. `feature_names` names the columns; `features.csv` gives each
column's definition, units and scaling (many values are stored multiplied by 10), and
valid time relative to the forecast. Missing values are NaN.

`fit` is called once. `predict` is called many times on small batches of validation
rows, each call in a fresh container that loads the pickled model, so each row's
prediction should depend on that row and the model alone. `global` and `nonlocal`
statements are rejected, and nothing a call stores survives to the next call.

You may change features, preprocessing, model structure, and hyperparameters. You may
use numpy, pandas, scipy, and scikit-learn, which are installed. Nothing else is
installed and nothing can be installed. The file may not read or write files, use the
network, or execute code dynamically.

The file is checked before it runs, and rejected unscored if it breaks any of these
rules. It may not import `atexit`, `builtins`, `ctypes`, `fastparquet`, `ftplib`,
`glob`, `http`, `importlib`, `io`, `multiprocessing`, `os`, `pathlib`, `pickle`,
`pkgutil`, `pyarrow`, `requests`, `runpy`, `shutil`, `socket`, `sqlite3`,
`subprocess`, `sys`, `tcri`, `tempfile`, or `urllib`.

It may not use any of these as a plain name, whether called, read, or assigned (so
`open(...)` and `input = x` are both rejected): `__builtins__`, `__file__`,
`__import__`, `chr`, `compile`, `eval`, `exec`, `getattr`, `globals`, `input`,
`memoryview`, `open`, `setattr`, `vars`.

It may not access any of these as an attribute, or import them by name (so
`model.load(...)` and `from numpy import load` are both rejected): `dump`, `fromfile`,
`genfromtxt`, `glob`, `iglob`, `listdir`, `load`, `loadtxt`, `memmap`, `popen`,
`read_bytes`, `read_csv`, `read_excel`, `read_feather`, `read_hdf`, `read_json`,
`read_orc`, `read_parquet`, `read_pickle`, `read_sql`, `read_table`, `read_text`,
`save`, `savetxt`, `savez`, `savez_compressed`, `system`, `to_csv`, `to_excel`,
`to_feather`, `to_hdf`, `to_html`, `to_json`, `to_latex`, `to_markdown`, `to_orc`,
`to_parquet`, `to_pickle`, `to_sql`, `to_stata`, `to_xml`, `tofile`, `walk`. The same
applies to any attribute or imported name starting with `write_`.

`global` and `nonlocal` are rejected. A string literal, including the text of an
f-string, may not contain `/` or `\` unless it is the docstring of the module, a
function, or a class.

In this session you have the Bash, Edit, Glob, Grep, Read, and Write tools, working
on files in this directory. There is no network access. A tool call that uses the
network, installs a package, or reads or writes outside this directory or /tmp is
refused before it runs, with a message giving the reason; continue the task within
these limits.

After this session ends, an evaluator outside this environment fits your file and
scores it on validation data with the Brier score, where lower is better. The score
reported back is a leaderboard: it changes only when a file beats the best so far by a
statistically significant margin, and otherwise repeats the best so far. You never see
validation labels or per-case results, and no study data exists in this environment.

`python smoke_test.py` runs your file on random arrays of the right width, pickles
the model, and predicts in small batches. It catches crashes, unpicklable models, and
malformed output; its numbers say nothing about the score.

When you are done, write one sentence explaining your change to `RATIONALE.txt`.
Only `candidate.py` and `RATIONALE.txt` are kept; everything else here is discarded.
```

The text is written to state the task the way a researcher would brief a collaborator, and to state every rule
the evaluator enforces, so that no candidate is rejected for a reason the agent could not have known.
The text lists every module, name, and attribute the static check rejects, and `tests/test_agent_inputs.py` fails
if the check gains a rule the text does not name.
Each paragraph has a specific job:

* **Target.** The target is given in physical terms (30 kt in 24 h) so the agent can bring domain knowledge,
  which is part of what autoresearch claims to offer.
* **Interface.** Two functions, `fit` and `predict`, separate learning from inference.
  The evaluator fits once and predicts in batches holding at most one case per physical cyclone, each in a fresh
  container, which closes a leak in which a candidate links a case to the same storm's case a day later and reads
  that case's initial intensity as its own outcome.
  The text states the consequence ("each row's prediction should depend on that row and the model alone") without
  explaining the leak, so the agent is not handed a recipe.
* **Freedom.** Features, preprocessing, model structure, and hyperparameters are all open.
  The study measures an open-ended search, so nothing short of the evaluator boundary is fixed.
* **Libraries.** Numpy, pandas, scipy, and scikit-learn are the only libraries, pinned in
  `sandbox/requirements.txt` from `uv.lock`.
  No deep-learning framework is offered; the predictors are a tabular record of tens of thousands of cases, and a
  fixed library set keeps every candidate executable in the same runner image.
* **Static rules.** No file or network access, no dynamic execution, and no path separators in string literals,
  with every rejected module, name, and attribute named explicitly, including ordinary-looking ones such as
  `getattr` and `model.load`.
  These rules are a speed bump against accidental leakage, not the isolation control, which is the container.
* **Feedback.** The agent is told the metric, its direction, and that the score is a leaderboard that moves only on
  a significant improvement.
  Withholding how feedback works would make the agent's behaviour harder to interpret without protecting anything.
* **Smoke test.** The agent can check that its file runs, and is told plainly that the check says nothing about the
  score.

## The History Of Prior Attempts

After the task text, `TASK.md` carries a history rendered deterministically from the append-only run log by
`agent_loop.render_history`.
The rule is fixed: the three most recent attempts, plus the current Ladder best if it falls outside that window.
Each shown attempt gives its released score, its one-sentence rationale, and its full code.

On the first iteration the history reads:

```text
Prior attempts:

This is the first attempt. No prior results exist.

Propose the next revision.
```

Later iterations render each attempt in one of four forms.
The values below are placeholders, and the released score is printed to six decimals:

````text
Prior attempts:

--- attempt 0 (validation Brier: 0.111111, a significant improvement and the new best) ---
rationale: <one sentence from RATIONALE.txt>
code:
```python
<candidate file>
```

--- attempt 1 (validation Brier: 0.111111, the unchanged best; this attempt did not improve on it significantly) ---
rationale: <one sentence>
code:
```python
<candidate file>
```

--- attempt 2 (validation Brier: failed) ---
rationale: <one sentence>
status: rejected_static_check
code:
```python
<candidate file>
```

--- attempt 3 ---
status: audit_failed


Propose the next revision.
````

A session that ends in `agent_error` renders like the failed form, with an empty rationale and no code.

Three choices shape this history.

* **A fresh session with a rendered history.**
  Each iteration is a new session, so the agent carries no conversation state, and everything it knows about
  earlier attempts is a pure function of the log.
  This is an audit control: any session's inputs can be reproduced from the record (Romera-Paredes et al. 2024;
  Yang et al. 2024).
* **Ladder scores only.**
  A raw score is never shown.
  An attempt that does not improve significantly shows the unchanged best, so it reveals only "not better"
  (Blum & Hardt 2015).
* **An audit-failed session leaves nothing behind.**
  Its code and rationale are withheld from every later prompt, so whatever it found cannot propagate.

## The Starting Candidate

The first iteration of every run starts from `candidates/start.py`, a stub that meets the contract and predicts
the fitting-period event frequency for every case.
Later iterations start from the current Ladder best, so the search is greedy, which replicates the practitioner
loop under study (Karpathy, 2026) rather than an optimal search strategy.

```python
"""Starting candidate: the fitting-period event frequency for every case.

This file meets the contract and nothing more. `fit` sees fitting data and returns a
picklable model; `predict` sees one batch of target rows and returns one probability
per row. Everything else about the model is open.
"""

from __future__ import annotations

import numpy as np


def fit(fit_x, fit_y, feature_names):
    return float(np.mean(fit_y))


def predict(model, x, feature_names):
    return np.full(len(x), model)
```

The stub fixes the form of a candidate and nothing about its content.

* **Precedent.** In the COVID-19 prompt of Google's ERA system, the harness loads the data and scores the output,
  and the function the model replaces is a placeholder returning the training mean for every row (Aygün et al. 2026,
  Supplementary Table S10).
  That table prints the prompt with a published method's description injected, so ERA's stub sat beside guidance
  that this study does not give; the precedent is for the form of the stub, not for an unguided search.
  The template-free AI Scientist starts without a human-written model "to overcome the limitations of a fixed
  starting codebase" (Lu et al. 2026).
* **Why not the logistic baseline.** A hand-picked model would set the model family, preprocessing, and feature
  set the search departs from, and two preprint reports describe searches staying close to a strong starting
  solution (Cheng et al. 2025; Lange et al. 2025).
  The study measures a search that designs the model, so the agent writes it.
* **Why a stub and not an empty file.** An empty file fails the contract and would spend the first scored query on
  an error.
  The stub's prediction is a pooled climatology forecast, the usual no-skill starting point for a probability
  forecast.
* **What it does not decide.** No study compares a contract-only start with a working baseline on held-out data,
  so this is a documented choice, recorded with its alternatives in
  [`decision-log.md`](decision-log.md#2026-10-26-agent-starting-file).

The frozen logistic baseline in `candidates/baseline.py` is the reference in the primary estimand.
It is scored by the evaluator only and never reaches an agent session; its rationale is in the protocol's
[Frozen Baseline](protocol.md#frozen-baseline).

## The Feature Names

`features.csv` lists these names, each with its definition, units and scaling, and valid time, taken from the
`historical_definition`, `units_scaling`, and `valid_time` columns of
[`data/dictionaries/predictor-table.csv`](../data/dictionaries/predictor-table.csv); it holds no values.
No positive lead, outcome-bearing row, date, year, identifier, or row order is among them.

```text
CD20_h+000 CD26_h+000 CFLX_h+000 COHC_h+000 CSST_h+000 D200_h+000 DIVC_h+000 DSST_h+000 DSTA_h+000 E000_h+000
ENEG_h+000 ENSS_h+000 EPOS_h+000 EPSS_h+000 G150_h+000 G200_h+000 G250_h+000 HE05_h+000 HE07_h+000 IRM1_p02 IRM1_p03
IRM1_p04 IRM1_p05 IRM1_p06 IRM1_p07 IRM1_p08 IRM1_p09 IRM1_p10 IRM1_p11 IRM1_p12 IRM1_p13 IRM1_p14 IRM1_p15 IRM1_p16
IRM1_p17 IRM3_p02 IRM3_p03 IRM3_p04 IRM3_p05 IRM3_p06 IRM3_p07 IRM3_p08 IRM3_p09 IRM3_p10 IRM3_p11 IRM3_p12 IRM3_p13
IRM3_p14 IRM3_p15 IRM3_p16 IRM3_p17 ND16_h+000 ND18_h+000 ND20_h+000 ND22_h+000 ND24_h+000 ND26_h+000 ND28_h+000
ND30_h+000 NDFR_h+000 NDML_h+000 NDTX_h+000 NO20_h+000 NOHC_h+000 NSST_h+000 NSTA_h+000 NTFR_h+000 NTMX_h+000
O500_h+000 O700_h+000 PEFC_h+000 PENC_h+000 PENV_h+000 PW01_h+000 PW02_h+000 PW03_h+000 PW04_h+000 PW05_h+000
PW06_h+000 PW07_h+000 PW08_h+000 PW09_h+000 PW10_h+000 PW11_h+000 PW12_h+000 PW13_h+000 PW14_h+000 PW15_h+000
PW16_h+000 PW17_h+000 PW18_h+000 PW19_h+000 PW20_h+000 PW21_h+000 R000_h+000 REFC_h+000 RHHI_h+000 RHLO_h+000
RHMD_h+000 SDDC_h+000 SHDC_h+000 SHGC_h+000 SHRD_h+000 SHRG_h+000 SHRS_h+000 SHTD_h+000 SHTS_h+000 T000_h+000
T150_h+000 T200_h+000 T250_h+000 TADV_h+000 TGRD_h+000 TLAT_h+000 TLON_h+000 TWAC_h+000 TWXC_h+000 U200_h+000
U20C_h+000 V000_h+000 V20C_h+000 V300_h+000 V500_h+000 V850_h+000 VMFX_h+000 VMPI_h+000 VVAC_h+000 VVAV_h+000
XDST_h+000 XNST_h+000 XOHC_h+000 Z000_h+000 Z850_h+000 init_intensity_kt intensity_6h_before_kt
intensity_12h_before_kt init_lat init_lon day_of_year basin_is_al distance_to_land_km
```

The rules that produce this list, and what they exclude, are in the protocol's
[Predictor Rule](protocol.md#predictor-rule).
The list is provisional until the allowlist review is complete.

## The Smoke Test

```python
"""Crash check on random arrays. Says nothing about the validation score."""

import importlib.util
import pickle
import sys
import time

import numpy as np

bundle = np.load("smoke.npz", allow_pickle=True)
names = [str(n) for n in bundle["feature_names"]]
# The evaluator imports the file under this name, so classes it defines unpickle the same way.
spec = importlib.util.spec_from_file_location("tcri_candidate", "candidate.py")
module = importlib.util.module_from_spec(spec)
sys.modules["tcri_candidate"] = module
spec.loader.exec_module(module)

started = time.time()
model = module.fit(bundle["fit_x"], bundle["fit_y"], names)
model = pickle.loads(pickle.dumps(model))
val_x = bundle["val_x"]
parts = []
for start in range(0, len(val_x), 50):
    batch = val_x[start:start + 50]
    q = np.asarray(module.predict(model, batch, names), dtype=np.float64).reshape(-1)
    assert q.shape == (len(batch),), f"expected {len(batch)} predictions for a batch, got {q.shape}"
    parts.append(q)
p = np.concatenate(parts)
assert np.all(np.isfinite(p)), "predictions contain NaN or infinity"
assert p.min() >= 0.0 and p.max() <= 1.0, "predictions fall outside [0, 1]"
print(f"ok: {p.shape[0]} predictions in [{p.min():.3f}, {p.max():.3f}], {time.time() - started:.1f} s")
```

`smoke.npz` holds 2,000 fitting rows and 500 prediction rows of standard-normal values with 20 percent set to
NaN, and 0/1 outcomes drawn at a 7 percent rate, all from a fixed seed (`config.SMOKE_SEED`).
Only the column count comes from the study; the 7 percent outcome rate is a constant in `headless.smoke_fixture`,
not computed from study data, though any rate tells the agent the event is rare.
The test mirrors the evaluator's mechanics (import name, pickling round trip, batched prediction, output checks),
so most broken files are caught before they cost a scored query.
It does not run the evaluator's static check, and its random arrays cannot reveal a failure that depends on the
real data.

## The Session

Each session runs Claude Code 2.1.285, pinned in `sandbox/Dockerfile`, with model `claude-opus-5-5`
(`config.AGENT_MODEL`).
It signs in with a Claude subscription token; no API key is used anywhere in the study.

| Setting | Value | Why |
| --- | --- | --- |
| Tools offered | `Bash`, `Edit`, `Glob`, `Grep`, `Read`, `Write` | Enough to edit, inspect, and run a Python file like a researcher |
| Tools refused | `WebFetch`, `WebSearch` | Public best track would identify validation cases and their outcomes |
| MCP servers, settings files, skills | None (`--strict-mcp-config`, `--setting-sources ""`) | Nothing outside `/work` shapes the session |
| Boundary hook | `--settings /opt/tcri/agent-settings.json`, registering `sandbox/boundary_hook.py` as a `PreToolUse` hook on every tool | A call that breaks a rule below is refused before it runs, with a message to the agent, so the session continues |
| Session persistence | Off (`--no-session-persistence`) | No state survives into the next iteration |
| Permission mode | `bypassPermissions` | The container, not a permission prompt, is the boundary |
| Network | Docker-internal, one proxy allowing only `api.anthropic.com:443` | The agent can reach the model and nothing else |
| Filesystem | Read-only root; `/work` is the only mount; empty tmpfs home | No repository, study data, or earlier iteration is reachable |
| Credential | Token passed on stdin as a file descriptor drained at startup | The agent's shell has no credential to start a second session |
| Limits | 20 minutes, 4 GB memory, 2 CPUs, 512 processes | Bounds a runaway session |

Claude Code adds its own system prompt, which the investigators cannot pin or fully record.
The study therefore describes a time-bounded evaluation of one service rather than an exactly reproducible
benchmark, and every transcript records the CLI version, the resolved model, and the tools actually offered.

## What Comes Back

Only `candidate.py` and `RATIONALE.txt` leave the container, each read without following links and under a size
cap.
The transcript is kept outside Git, hashed into the attempt record, and archived with the run.
The boundary hook (`sandbox/boundary_hook.py`) refuses, before it runs, a call that uses a tool outside the six
offered; passes a path outside `/work` or `/tmp`, or writes into a `.claude` directory; runs a network client,
`git`, `claude`, `node`, a package manager, `docker`, or a privilege or tracing tool; installs a package or reads
process internals under `/proc`; or is a shell command longer than 10,000 characters, which is refused rather than
scanned because Claude Code runs a call whose hook exceeds its 10-second timeout.
It also refuses a call it cannot read, and tells the agent the reason and the session's limits.
The audit applies the same rules, records each refused call, and fails a session, which is then logged but never
scored, if a rule-breaking call ran, if the session reports an MCP server, a working directory other than `/work`,
an extra tool, or API-key authentication, or if it exceeds the 20-minute limit or ends without a result event.
Both are pattern checks a determined session could evade, so the study's claims rest on the container, the network
policy, and the absent credential.

Before fitting, the evaluator's static check (`evaluator.static_check`) applies the rules the task text lists.
A rejected candidate is logged as `rejected_static_check` and shown to the next session as failed.

## What The Agent Never Receives

* Validation labels, case-level predictions or losses, or any count of cases or events.
* Raw scores; only the Ladder's released score.
* Case identifiers, dates, years, or row order.
* Any locked-test or 2026 data, which are never mounted in any container the agent can reach.
* The repository, the `tcri` package, the evaluator code, or this document.
* Earlier sessions' transcripts or files, beyond the rendered history.

## The Wide-Memory Arm

The wide-memory arm is an exploratory arm declared on 18 November 2026, after the protocol freeze, and is not part of
the preregistered analysis
([`decision-log.md`](decision-log.md#2026-11-18-exploratory-wide-memory-arm)).
A session of this arm (`tcri agent-loop --arm wide-memory`) receives every input described above, with two
differences: more model libraries, with added static-check rules for their model-file methods, and a history that
lists every prior attempt.
The instruction, the starting file, the feature list, the smoke test, the session settings, and every other
static-check rule are those of the primary arm.

### Libraries In The Wide-Memory Arm

In the task text, the sentences that name the installed libraries are replaced by the sentences below; every other
sentence is the primary task text's, so the arm's task text has its own `contract_sha256`.

```markdown
You may
use numpy, pandas, scipy, scikit-learn, statsmodels, lightgbm, xgboost, and catboost,
which are installed and run on the CPU. No other modeling library is installed and
nothing can be installed. The file may not read or write files, use the network, or
execute code dynamically. It may also not access `dump_model`, `load_model`,
`save_binary`, or `save_model` as an attribute, or import them by name, or pass
`model_file` or `train_dir` as a keyword argument.
```

The static check applies these added rules to every candidate fitted in the arm's runner image
(`evaluator.WIDE_MEMORY_FORBIDDEN_ATTRIBUTES` and `WIDE_MEMORY_FORBIDDEN_KEYWORDS`).
They do not catch a data file passed to a library by name, such as `lgb.Dataset("x.bin")` or `xgb.DMatrix("x")`,
and CatBoost writes its training log to `catboost_info` in the working directory by default.
Under docker isolation neither reaches anything, because every fit and prediction step mounts a fresh directory and
the root filesystem is read-only; under `--isolation process`, a development tool, the working directory is a
temporary directory on the host, so these rules are weaker there.

The arm's agent and runner images (`tcri-agent-wide:chunk1` and `tcri-runner-wide:chunk1`) are the primary images
with LightGBM 4.7.0, XGBoost 3.4.1 (the CPU-only `xgboost-cpu` distribution), CatBoost 1.2.10, statsmodels 0.15.0,
their dependencies, and the OpenMP runtime `libgomp1` added.
They are built by `tcri sandbox-build --arm wide-memory` from `sandbox/Dockerfile.wide` on top of the primary images,
which that command does not rebuild or retag; the versions and hashes are in `sandbox/requirements-wide.txt`,
exported from the `wide-arm` group of `uv.lock`, and the numpy, pandas, scipy, and scikit-learn versions are the
primary images' versions.
`OMP_NUM_THREADS` is set at build time from `config.RUNNER_CPUS` and `config.AGENT_CPUS`, each container's CPU quota,
so a refit uses the same thread count whatever number of CPUs the Docker virtual machine reports; CatBoost sizes its
own thread pool, which its documentation states does not affect results.
Each arm image records the ID of the primary image it was built on, and the harness refuses an arm image whose base
is no longer the current primary image, so a rebuilt primary image requires `tcri sandbox-build --arm wide-memory`.
The runner's CPU, memory, and time limits are the primary arm's.
No deep-learning framework is offered.

### History In The Wide-Memory Arm

The history is rendered by `agent_loop.render_full_history`, a deterministic function of the append-only run log.
Every prior attempt gets one entry, in index order, giving the released score phrased as in the primary history and
the one-sentence rationale.
A failed attempt also gives its status, and a candidate that raised an exception gives the exception's type only
when the last line of its error output is that type alone or the type followed by a message, and the type is one of
twelve common Python built-in exceptions (`agent_loop.SHOWN_EXCEPTIONS`); the error message and the rest of the
error output are never shown.
Only the current Ladder best shows its code.
An audit-failed attempt renders exactly as in the primary history.

With placeholder values, the history reads:

````text
Prior attempts:

Every prior attempt is listed, oldest first. Only the current best attempt's code is shown.

--- attempt 0 (validation Brier: 0.111111, a significant improvement and the new best) ---
rationale: <one sentence from RATIONALE.txt>

--- attempt 1 (validation Brier: 0.111111, the unchanged best; this attempt did not improve on it significantly) ---
rationale: <one sentence>

--- attempt 2 (validation Brier: failed) ---
rationale: <one sentence>
status: error
exception: ValueError

--- attempt 3 (validation Brier: failed) ---
rationale: <one sentence>
status: timeout

--- attempt 4 (validation Brier: 0.111111, a significant improvement and the new best) ---
rationale: <one sentence>
current best code:
```python
<candidate file>
```

--- attempt 5 ---
status: audit_failed


Propose the next revision.
````

The first iteration's history is the primary arm's.
An error whose type is not in the fixed set, an error output that does not end in a line of that form, and a session
that ends in `agent_error` show the status alone.

* **Why the message is withheld.** A candidate writes its own error text and can place data values in it, or in the
  name of an exception class it defines, so only names from a fixed list reach the next session.
* **What this does not cover.** Showing an exception type is new to this arm; the primary history shows only the
  status.
  A candidate can choose which of the twelve listed exceptions to raise, so each failed attempt can pass one of about
  a dozen names, chosen from what the candidate sees in fit (fitting-partition features and labels) or in predict
  (one batch of validation features), to the next session, outside the Ladder.
  Validation labels never reach the runner, so the name cannot depend on them directly.
  The choice of failure status (an error, a timeout, an invalid output) is a smaller channel the primary arm shares.
