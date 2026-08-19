# Pilot Report

One end-to-end pass through the harness, run 2026-08-19 to measure practical cost and expose defects before the
protocol freezes. It replaces the research plan's provisional compute estimates with measured numbers.

**This pilot produces no scientific result.** The locked historical test was not opened, the prospective test
has no data path yet, and the agent arm did not run against a real model. Nothing here supports a claim about
whether autoresearch generalizes.

## What Ran

| Arm | Status | Detail |
|---|---|---|
| Scripted non-agent search | Complete | 150 queries, 0 failures |
| Agent loop, stub backend | Complete | 10 iterations, 0 failures |
| Agent loop, real model | **Not run** | No `ANTHROPIC_API_KEY` in the environment |
| Locked historical test | **Not opened** | Correctly refused by the evaluator |
| Prospective test | **Not possible** | The 2026 real-time path is not built |

The stub backend applies a fixed sequence of edits and calls no model. It exists to exercise the plumbing and
measure evaluator cost. Its scores are not autoresearch results and must never be reported as such.

## Measured Cost

Hardware: 8-core Apple Silicon workstation, 16 GB RAM. Fitting partition 19,124 cases by 142 features.

| Quantity | Measured |
|---|---|
| Evaluator wall time, mean | 6.7 s per query |
| Median | 5.0 s |
| Maximum | 39.3 s |
| Full 150-query arm | 16.8 min |
| Logistic family | 2.8 s mean |
| Random forest family | 9.1 s mean |
| Gradient boosting family | 9.4 s mean |

The plan's estimate that model fitting takes "CPU seconds to minutes" holds. Its provisional maximum of 4,750
agent iterations implies roughly **8.8 hours of evaluator compute**, which is not a constraint.

Agent session time remains unmeasured, and the plan is right that it will dominate. Measuring it needs provider
access; that is the single missing input for a real budget.

## Results, Such As They Are

All scores are validation Brier, lower better. The locked test was not touched.

| Model | Validation Brier |
|---|---|
| Frozen base-rate reference | 0.085559 |
| Baseline logistic candidate | 0.071909 |
| Best of 150 scripted queries | 0.066276 |
| Worst of 150 scripted queries | 0.180753 |

The best configuration was gradient boosting with a slow learning rate, shallow trees, and strong
regularization. Every family beat the climatological reference except badly calibrated logistic fits.

Two observations worth carrying forward:

**Class-weight balancing destroys the score.** The worst result, 0.180753, is more than twice the reference.
Every score above 0.10 came from a `class_weight="balanced"` logistic fit. Reweighting a 7 percent base rate
inflates predicted probabilities, and a Brier score punishes exactly that. Any agent will discover this
quickly; it is a property of the metric, not a bug.

**The search saturated early.** Best-so-far improved eight times, the last at query 44. The remaining 106
queries produced nothing. That is a useful prior for sizing the agent's iteration budget: if a random search
over a frozen family exhausts itself in about 45 queries, a 150-iteration agent arm spends most of its budget
past the point of measurable gain on this task.

Best-so-far trajectory: 0.180753 → 0.073874 (q1) → 0.073786 (q2) → 0.068938 (q6) → 0.068201 (q7) →
0.067648 (q16) → 0.067152 (q41) → 0.066276 (q44), then flat through q149.

## Defects Found

The point of a pilot is to find these before they contaminate a real run.

### 218 All-Empty Feature Columns

Applying the lead rule produced 218 columns with no observed value anywhere. In the developmental record most
environmental rows begin at hour 0 and leave the -6 and -12 h slots blank, so those lag columns are empty by
construction.

This is a genuine constraint on the protocol, not just a coding defect. The plan anticipated "documented lags,
such as `t=0`, `t=-6`, and `t=-12`." In this source, lags exist only for track and ocean-analysis rows. Every
atmospheric predictor — shear, humidity, thermodynamics — is initialization-only.

Fixed by dropping features with no observed value in the **fitting** partition, decided on the fitting
partition alone so the choice never inspects validation or locked data. Feature count falls from 360 to 142.

### An Empty Column Broke One Model Family And Not Another

Before the fix, every gradient-boosting query failed with `ValueError: window shape cannot be larger than input
array shape`, raised inside the histogram binner, while logistic and random-forest queries ran normally.

The asymmetry was the interesting part. The failing arm passed raw arrays to the estimator; the passing arms
ran a `SimpleImputer` first, which silently drops all-missing columns. The same latent defect was invisible in
one pipeline and fatal in another.

Left unfixed, this would have biased a real run badly: the agent would have received failure statuses for an
entire model family for reasons unrelated to its modelling choices, and would have learned to avoid a family
that in fact produces the best score on this task. It is a clean example of an evaluator defect masquerading as
a result, which is what the study is meant to detect.

### Basin-Crossing Duplication

Five storms contributed 150 duplicate `(physical cyclone, time)` rows through appearing in both basin files.
Resolved by the deduplication rule; see [`identity-inspection.md`](identity-inspection.md).

## Boundary Verification

The claims the report will make are covered by tests in `tests/test_boundary.py`, all passing:

* every positive-lead column is rejected by the allowlist;
* outcome-bearing rows are rejected at all leads;
* locked partitions refuse to materialize, and unlocking requires a recorded reason;
* a cyclone straddling two partitions raises, as does a duplicate physical-time case;
* malformed predictions — wrong shape, non-finite, out of range — are recorded as failures rather than scored;
* history rendering is deterministic and preserves the best attempt outside its window.

The boundary is the array bundle handed to the candidate subprocess, which contains fitting features, fitting
labels, and validation features. Validation labels are never written to it. Locked rows remain in the
evaluator's own dataframe because the integrity assertions must see every case.

The evaluator is deterministic: stub iterations 5-9 repeated the code of iterations 0-4 and reproduced their
scores exactly.

This is a boundary, not a security sandbox. It limits address space and wall time and keeps locked arrays out
of reach, but candidate code is ordinary Python running as the invoking user. The threat model is investigator
error and accidental leakage, not a hostile candidate.

## What This Pilot Does Not Establish

* No generalization claim. The locked test stayed closed, which is the correct outcome.
* No autoresearch result. The agent arm did not run against a model.
* No comparison between agent and scripted search. Only one arm ran.
* No SHIPS-RII secondary reference. Parsing operational `stext` probabilities from the MESSAGES archive is not
  implemented, and its matched coverage for 2016-2023 is unmeasured.

## Next

1. Provide provider credentials and run the agent arm to measure session time, token cost, and failure rate.
2. Build the SHIPS-RII secondary reference and audit its matched coverage.
3. Build the 2026 real-time path so a prospective partition can exist.
4. Take the allowlist and case rules to domain review; see [`allowlist.md`](allowlist.md).
5. Reconsider the iteration budget in light of the saturation observed here.
