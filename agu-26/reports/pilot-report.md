# Pilot Report

One end-to-end pass through the harness, to measure practical cost and expose defects before the protocol
freezes. It replaces the research plan's provisional compute estimates with measured numbers.

Rebuilt and re-run 2026-08-19 after an adversarial review found defects that invalidated the first pass. All
figures below come from the corrected build. The [defects section](#defects-found) records what changed and why,
because the failures are more useful than the scores.

**This pilot produces no scientific result.** The locked historical test was not opened and the prospective test
has no data path. Nothing here supports a claim about whether autoresearch generalizes.

Updated 2026-10-14 with the first headless agent pilot: ten sandboxed Claude Code sessions against the real
validation score. See [Headless Agent Pilot](#headless-agent-pilot-2026-10-14).

**Status, 2026-10-15.** This report is a dated record.
The position-only land rule (`src/tcri/landmask.py`), the 2026 real-time path (`tcri build-realtime`), and the
`stext` parser (`src/tcri/parse/stext.py`) have since been built; statements below that call them missing or
unimplemented describe the state on their own dates.

## What Ran

| Arm | Status | Detail |
|---|---|---|
| Scripted non-agent search | Complete | 150 queries, 0 failures |
| Agent loop, stub backend | Complete | 10 iterations, 0 failures |
| Agent loop, headless Claude Code | Complete, 2026-10-14 | 10 iterations, 9 scored, 0 session or audit failures |
| Locked historical test | **Not opened** | Refused by the evaluator; refusal covered by tests |
| Prospective test | **Not possible** | The 2026 real-time path is not built |

The stub backend applies a fixed sequence of edits and calls no model. It exists to exercise the plumbing and
measure evaluator cost. Its scores are not autoresearch results and must never be reported as such.

## Population

| Quantity | Value |
|---|---|
| Eligible cases | 27,059 |
| Fitting, 1982-2015 | 21,372 cases, 1,050 cyclones, 6.50 percent event rate |
| Validation, 2016-2020 | 3,761 cases, 201 cyclones, 7.74 percent |
| Locked test, 2021-2023 | 1,926 cases, 112 cyclones, 6.75 percent |
| Candidate-visible features | 129 |

## Measured Cost

Hardware: 8-core Apple Silicon workstation, 16 GB RAM.

| Quantity | Scripted arm | Stub agent arm |
|---|---|---|
| Evaluator wall time, mean | 6.5 s | 8.5 s |
| Median | 5.3 s | — |
| Maximum | 28.0 s | 17.9 s |
| Full arm | 16.2 min (150 queries) | 1.4 min (10 iterations) |

By family, in the scripted arm: logistic 2.7 s mean, random forest 8.6 s, gradient boosting 9.2 s.

The plan's estimate that model fitting takes "CPU seconds to minutes" holds. Its provisional maximum of 4,750
agent iterations implies **roughly 9 to 11 hours of evaluator compute**, depending on which model families the
search favours — the scripted mean gives 8.6 h, the stub arm's heavier mix 11.2 h. Either way compute is not
the constraint, but the single-number version of this estimate is composition-dependent and should not be
quoted alone.

Agent session time remains unmeasured and will dominate. Measuring it needs a working agent backend.

## Results, Such As They Are

All scores are validation Brier, lower better. The locked test was not touched.

| Model | Validation Brier |
|---|---|
| Frozen base-rate reference | 0.0715 |
| Best of 150 scripted queries | 0.0546 |
| Worst of 150 scripted queries | 0.1638 |
| Median of 150 | 0.0612 |

The best configuration was gradient boosting with shallow trees and a large minimum leaf size.

**Class-weight rebalancing is what separates the winners from the losers.** All 43 configurations that scored
worse than the climatological reference used it — 28 logistic fits with `class_weight="balanced"` and 15
forests with `balanced_subsample`. Every one of the 39 scores above 0.10 was rebalanced. Reweighting a 6.5
percent base rate inflates predicted probabilities, and a Brier score punishes exactly that. This is a property
of the metric rather than a defect, and any agent will find it quickly.

**The search did not saturate within the budget.** Best-so-far improved six times after the opening query, most
recently at query 108, leaving 41 queries without further gain. An earlier version of this report claimed
saturation at query 44 and drew a conclusion about sizing the agent's iteration budget from it. That claim was
wrong on the corrected data, and the inference was invalid regardless: a fixed-family random search cannot
bound an open-ended one, which is a point the research plan and this repository's own code comments make
explicitly. No budget recommendation is drawn from this arm.

Best-so-far trajectory: 0.1582 → 0.0620 (q1) → 0.0576 (q6) → 0.0564 (q7) → 0.0559 (q31) → 0.0551 (q44) →
0.0546 (q108).

## Headless Agent Pilot, 2026-10-14

Ten iterations of `agent-loop --backend headless`, each a fresh Claude Code 2.1.285 session in the sandbox described in
[`agent-isolation.md`](agent-isolation.md), signed in with a Claude subscription token.
No API key was used.
Every session resolved to `claude-opus-5-5`.
The log is `runs/headless-pilot/attempts.jsonl`; transcripts are retained outside Git and hashed into each record.

### Measured Cost

| Quantity | Value |
|---|---|
| Agent session, mean | 32.3 s (range 26.0-44.7) |
| Turns per session | 4-6 |
| Output tokens per session | 1,757-3,161 |
| Evaluator wall time, scored attempts, mean | 12.9 s (range 3.2-35.6), rising as candidates grew heavier |
| API-equivalent cost reported by the CLI | $1.35 total, $0.135 per session |

The cost figure is the CLI's own API-price estimate.
Under a subscription it measures usage against plan limits, not a charge.
Ten sessions, about five minutes of agent time, did not approach any rate limit, so **subscription limits for
the full budget remain unmeasured.**

Extrapolating to the plan's 4,750-iteration maximum: about 640 dollars API-equivalent and, at roughly 45 s per
iteration, about 59 hours sequential.
The colima VM (6 CPUs, 10 GB) fits two runs side by side, roughly 30 hours.
Both figures assume later iterations cost what early ones did; evaluator time was still rising at iteration 9.

### Boundary

* All ten transcripts passed the audit with no violations and no notes.
* Every session ran only `Bash`, from the six tools offered; it read the task files, checked array shapes, wrote
  the candidate, ran the smoke test, and wrote the rationale.
* The token appears in no run file.
* One one-iteration check before the pilot, run with a malformed token, exposed a harness defect: a session that
  never reached the model was logged as `ok` with the untouched starting file's score.
  Such sessions are now `agent_error` and unscored.

### An Evaluator Defect, Again

Attempt 1 was rejected by the static check because its docstring said "linear/boosted".
The check refused any string literal containing a path separator, and the agent saw only the status
`rejected_static_check`, with no way to learn the rule.
It is the same class of defect as the empty-column failure below: an evaluator artifact that penalizes a
modelling choice for reasons unrelated to modelling.
Docstrings are now exempt and the contract states the rule.
The other nine candidates passed.

### What The Agent Did

Validation Brier, lower better; best-so-far moved 0.0570 (attempt 0) → 0.0555 (6) → 0.0546 (8) → 0.0543 (9).
Each session started from the best-scoring file so far and changed one thing: added physically motivated
features (potential-intensity headroom, shear-weighted humidity, 12-hour ocean-heat trends, seasonal encodings),
blended logistic and boosted models, moved to out-of-fold blend weights, and added Platt recalibration.

Within ten queries the agent's best validation score passed the scripted arm's best of 150.
**That is a statement about the score the agent was optimizing, not evidence of skill.**
It is exactly the quantity whose transfer to the locked test the study exists to measure, and ten iterations
from one run carry no information about run-to-run variation.

## Limits Run, 2026-10-14

A second headless run, `runs/headless-limits`, measured how long the subscription sustains the agent arm.
It predates the Ladder, the land rule, and early stopping, so it measures cost only; its scores are not results.

| Quantity | Value |
|---|---|
| Sessions before the limit | 42 completed, then three consecutive `agent_error` sessions and a clean stop |
| Stop reason recorded | the subscription's session limit, reset about five hours later |
| Agent session, mean | 64 s |
| Evaluator wall time, mean | 81 s, rising as candidates grew into larger ensembles |
| API-equivalent cost | $7.88 for the run |
| Audit failures | none |

**The limit is shared with development.**
Five builder agents and the interactive session drew on the same subscription while this run was going, so 42 sessions is a floor, not the arm's capacity.
Study runs must be scheduled when no development work is drawing on the subscription, and the first clean primary run will measure capacity properly.

At about 2.5 minutes per round and a limit that resets every five hours, one run of up to 150 rounds needs roughly one to two limit windows on its own.
The early-stopping rule shortens most runs: the scripted arm, rerun under the new rules, stopped at query 107 after 50 queries without a Ladder improvement.

## Defects Found

The point of a pilot is to find these before they contaminate a real run. Three would have invalidated the
study's central claim.

### Eligibility Conditioned The Population On The Outcome

The case rules used a missing `DELV` at the outcome lead as a major-land-crossing filter, following the
protocol's reading of that field. Measurement showed the reading is wrong and the filter was harmful:

* `DELV` at the outcome lead correlates 0.9999 with the labelled intensity change. It is the outcome.
* Of the 3,268 cases it removed, 1,476 were more than 500 km from land at initialization and cannot be land
  crossings. The dominant cause was the system reaching a remnant-low or extratropical stage by +24 h, which
  HURDAT2 records and SHIPS does not.
* Removed cases had a 0.31 percent event rate against 7.58 percent for those kept.
* The removal rate differed by partition: 10.4 percent of fitting cases, 18.2 of validation, 18.7 of the locked
  test, rising with season as best-track practice changed.

That last point is disqualifying. The study's headline quantity is the validation-to-locked-test gap, and this
filter varied across exactly that boundary while conditioning on the future. It manufactured part of the
event-rate spread it would then have been asked to explain.

Removing it narrowed the partition event-rate spread from 2.15 to 1.24 percentage points and raised the
eligible population from 23,767 to 27,059. **The major-land-crossing rule is now unimplemented** and needs a
real land mask applied to best-track positions across the window.

### The Candidate Could Read The Answer Key Off Disk

The array bundle handed to the candidate subprocess was clean, but the subprocess is ordinary Python running as
the invoking user, and the labelled case table sits on the same filesystem for all four partitions. A candidate
that opened it scored 0.000569 against a 0.0715 reference — a hundredfold "improvement" returned as an ordinary
float with nothing to flag it. Deleting the derived table does not close this, because the HURDAT2 source is
also on disk and the exposed derived fields identify 96.6 percent of validation cases uniquely.

A static check now parses each candidate before execution and rejects filesystem and network imports, dynamic
execution, reader attributes such as `read_parquet`, and literal path separators. Both the original exploit and
a `chr(47)` variant that evades the literal check are rejected.

This is a speed bump, not the control. It raises the cost of an accidental leak. The actual control has to be a
filesystem the study data is not on, which matters far more under the agent backend below.

### Row Order Was A Case Identifier

Validation rows arrived sorted by physical cyclone and time. 93.8 percent of adjacent rows shared a cyclone,
and an outcome was far likelier when its neighbour's was — 0.742 against a 0.094 base rate. The ordering
encoded basin, storm number, season, and time, four things the protocol says are not exposed. Rows are now
permuted with a recorded seed before crossing the boundary.

### Batched Prediction

The permutation removed row order but not row content.
A candidate still received every validation case in one call, and `day_of_year`, `init_lat`, `init_lon`, and `init_intensity_kt` are allowed features.
For each case it could find the case one day later within a few degrees, which is the same storm, and read that case's initial intensity, which is its own 24-hour outcome.
An adversarial review on 2026-10-15 measured it on validation with a candidate that fits nothing: Brier 0.0562 against the baseline's 0.0627, while the same candidate looking one day backward, which is legitimate persistence, scored 0.0819.
The gain was leakage, it was reachable by the agent through `score_candidate`, and it would have survived on the locked test, where it would have corrupted the primary estimand instead of showing up as overfitting.

The candidate contract is now two functions, `fit(fit_x, fit_y, feature_names)` returning a picklable model and `predict(model, x, feature_names)`.
The evaluator fits once in one process, then predicts target cases in batches that each hold at most one case per physical cyclone, every batch in a fresh process with its own copy of the model.
Only the runner container keeps each batch from every other batch's files.
A second review on 2026-10-15 showed that on the host a candidate could pass rows between batches through files written beside its batch directory, or by rewriting the one model pickle every batch loaded: a candidate that fitted only a constant reached 0.0625 on validation that way.
The process path now gives each batch its own temporary directory and model copy inside a private parent directory that is deleted after each scoring, the static check rejects the listed reader and writer names also when imported by name (`from numpy import load`), and every reported result, agent loop, scripted arm, and final scoring on every partition, is scored in the container.
On the process path, batches of one scoring can still share files through that parent, and writers the static check does not list, such as `shelve`, remain open; the container is the only boundary.
A malformed prediction file, such as a zip archive left where `predictions.npy` belongs, is now the candidate's recorded failure instead of an uncaught exception.
Each cyclone's cases go to a random subset of the batches, so batch sizes are roughly equal and a small batch does not reveal that its members belong to long-lived storms.
The cyclone grouping stays on the evaluator side.
Validation splits into 70 batches of 38 to 64 cases.
The same rule covers agent-loop scoring, final scoring, the floor simulation, and the scripted arm.

Rescored on validation after the change, the forward-linking candidate gives 0.0764 and the backward one 0.0767, both slightly worse than the constant fitting-period mean (0.0757), since the only partners left in a batch are other storms, and the baseline is unchanged at 0.0627 because its prediction for a row depends on that row alone.
`tests/test_batched_prediction.py` reproduces the leak on synthetic storms in a single call and shows it gains nothing through the runner, checks that no batch holds two cases of one cyclone, that predictions return to their own rows, and that state written in one batch is gone in the next.
The static check also rejects `global` and `nonlocal`, but a mutable module-level list defeats that; the control is the fresh process or container.

Cost, process isolation, 8-core workstation, baseline on validation:

| Quantity | Before | After |
|---|---|---|
| Evaluator wall time, warm, three runs | 1.2-1.4 s | 17.5-19.7 s |
| Evaluator wall time, first `tcri score` run | 8.0 s | 17.3 s |

Almost all of the added time is 70 interpreter starts, each importing scikit-learn, six at a time.
That adds roughly 17 s per query, about 40 minutes to a 150-query scripted arm, which is small beside agent session time.
The container path starts one runner container per batch.
After `tcri sandbox-build` on 2026-10-15, the baseline on validation took 22 s of evaluator wall time in the container against 18 s in process, one run each under colima, so the container adds about 4 s per query.

### The Score Itself Was A Label Channel

Brier expands to `mean(p²) − 2·mean(p·y) + mean(y)`, so each query returns a chosen linear functional of the
validation labels. At six decimals an all-zero submission recovers the exact event count, and a measured probe
extracted 160 individual labels, all correct, in 21 queries. Score precision is now four decimals, which
narrows the channel well below the differences that matter here. Rounding alone does not close it — a query
budget and monitoring for probe-shaped submissions are the real mitigation, and both are freeze-gate items.

### Thirteen Undocumented Fields Reached Candidate Code

The allowlist excluded a set of unconfirmed-source rows that turned out to exist only in the 2026 real-time
capture, so it excluded nothing from the historical build. Meanwhile thirteen `X*` rows that do occur in the
developmental record — structurally parallel to the documented NCODA depth and temperature family, but defined
in neither the data dictionary nor the CIRA predictor document — were reaching candidates unexamined. That is
exactly the condition the rule exists to catch. Feature count falls from 142 to 129.

### Labels Were Exposed To An Unhandled Sentinel

HURDAT2 carries `-99` for an unknown maximum wind alongside the documented `-999`, and only `-999` was being
nulled. Fifty-seven Atlantic best-track points carry it. None reached the case table, so no label was corrupted,
but a `-99` at either end of the outcome window would have put a 100 kt artifact straight into the label. Any
non-positive wind or pressure is now treated as missing.

### New-Year-Crossing Cases Were Silently Lost

Case timestamps took the year from the ATCF season identifier rather than the observation date, so Hurricane
Zeta's 23 January-2006 cases were stamped 2005 and found nothing in the best-track join. They dropped silently.
The year now comes from the observation date, pivoted against the season, and refuses a gap of more than a
year. All 23 cases are recovered with correct labels, all of them non-events, so the fix restored cases without
manufacturing spurious ones. Zeta is the only such storm in the record.

### Basin-Crossing Dedup Discarded Labelled Records

Where a storm appears under two identifiers, SHIPS writes byte-identical predictor blocks, so the
predictor-completeness tie-break always tied and the alphabetical fallback always kept the Atlantic leg — even
when only the Pacific leg carried a label. Two cases were affected. Deduplication now prefers a labelled record
first.

### An Empty Column Broke One Model Family And Not Another

Applying the lead rule produced a large block of columns with no observed value anywhere, because the
developmental record leaves the -6 and -12 h slots blank for every atmospheric row. Before the fix, every
gradient-boosting query failed inside the histogram binner while logistic and forest queries ran normally: the
failing arm passed raw arrays, the passing arms ran an imputer that silently drops all-missing columns.

Left unfixed, the agent would have received failure statuses for an entire model family for reasons unrelated
to its modelling choices, and would have learned to avoid the family that in fact produces the best score. It
is a clean example of an evaluator defect masquerading as a result.

## Known Limitations Carried Forward

* **The land-crossing rule is now in force (2026-10-15)**, position-only against Natural Earth 1:10m land. Scores
  in this report predate it and were computed on a population that still contained land-crossing cases.
* **Predictor values are not rescaled.** Many are stored as the physical value times a power of ten; the
  retained columns are raw. Harmless for standardized or tree-based models, and wrong for any candidate that
  hard-codes a physical threshold or any coefficient reported in physical units.
* **Label missingness is outcome-correlated.** Cases whose best-track record ends within 24 h cannot be
  scored, which drops 9.0 percent overall and varies by era from 12.7 percent in the 1980s to under 6 percent
  after 2005. This is forced rather than chosen — a missing label cannot be scored — but the estimand is
  conditional on the storm having a record 24 h later, and that should be stated in the results.
* **EP 2023 carries a best-track vintage mismatch.** 86 of 361 eastern-Pacific 2023 cases differ from the
  retrieved HURDAT2 revision in intensity, position, or both: 34 in intensity, 42 in latitude, 43 in longitude.
  Only 3 label disagreements result, because the 30 kt threshold absorbs ±5 kt revisions. No other basin-season
  in the record shows any mismatch. 2023 sits in the locked test, so a with-and-without sensitivity should be
  pre-declared before that partition opens.
* **The allowlist is not a per-field table.** The protocol requires source record, field name, permitted time
  index, units and scaling, missing-value representation, historical and real-time definitions, and an
  availability rationale for every predictor. What exists is group counts and exclusion rules. That requirement
  is unmet.
* **The memory limit is not enforced on this platform.** `RLIMIT_AS` raises on macOS and the failure is
  swallowed, so only the wall-clock timeout applies.

## Boundary Verification

Thirty-four tests pass, covering: rejection of every positive-lead column and of outcome-bearing rows at all
leads; exclusion of the undocumented developmental rows; locked partitions refusing to materialize; partition
straddling and duplicate physical-time cases raising; malformed predictions recorded as failures rather than
scored; deterministic history rendering that preserves the best attempt outside its window; the static check
rejecting each known escape route while accepting an ordinary candidate; sentinel handling; the New-Year
pivot; and descriptor-column misalignment raising.

The evaluator is deterministic: stub iterations 5-9 repeated the code of iterations 0-4 and reproduced their
scores exactly.

## What This Pilot Does Not Establish

* No generalization claim. The locked test stayed closed.
* No autoresearch result. The agent arm ran ten iterations of one run against validation only.
* No comparison between agent and scripted search. Both arms have validation scores; neither has a locked-test score.
* No SHIPS-RII secondary reference. Parsing operational `stext` probabilities is not implemented.
* No conclusion about iteration budget. See the saturation note above.

## Next

1. Measure subscription limits with a longer headless run before committing to the iteration budget.
2. Build the SHIPS-RII secondary reference and audit its matched coverage.
3. Decide the prospective test: freeze a protocol before the season ends, or descope it for AGU.
4. Take the allowlist, the case rules, and the missing land mask to domain review.
5. Produce the per-field allowlist table the protocol requires.
