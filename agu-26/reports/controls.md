# Historical Controls

Built 2026-10-14 against the protocol's "Historical Controls" section.
Every number here comes from the fitting (1982-2015) and validation (2016-2020) partitions or from synthetic
fixtures.
No locked-test or prospective row was scored, and the unlock variable was never set.

## Constrained Null Labels

Implemented in `src/tcri/nulls.py`; the strata, merge rule, and unequal-length mapping are written into the plan.
Frozen cut points from fitting and validation cyclones: length quartiles 9, 16, and 27 cases; event classes
none, 1-4 events, and 5 or more.

Fitting partition, replicate 0: 50 strata; 973 of 1,025 cyclones sit in a full-key stratum, and the rest merge to
coarser levels (34 at basin, season group, and length; 6 at basin and length; 12 at basin alone).
Every per-stratum event count is preserved exactly, and so is each basin's, with a basin-crossing cyclone counted
in the basin of its first case (3 such cyclones in fitting and validation).
Real fitting and validation labels hold 503 event runs; three null replicates hold 531, 555, and 548, the excess
coming from runs split at seams of the concatenate-and-cut alignment.

### Does A Null Carry Real Signal?

The baseline candidate was fitted on null fitting labels and scored on null validation labels, against the null
basin base-rate reference (the same as the real one to four decimals, since basin event counts are preserved).

| Labels | Replicate | Baseline Brier | Reference Brier | Paired difference | Cyclones keeping any-event status |
| --- | --- | --- | --- | --- | --- |
| Real | — | 0.0627 | 0.0757 | -0.0129 | 100% |
| Null, all five stratifiers | 0 | 0.0763 | 0.0757 | +0.0007 | 95.0% |
| Null, all five stratifiers | 1 | 0.0744 | 0.0757 | -0.0013 | 94.3% |
| Null, all five stratifiers | 2 | 0.0755 | 0.0757 | -0.0002 | 94.4% |
| Null, without event class | 0 | 0.0770 | 0.0757 | +0.0013 | 62.9% |
| Null, without event class | 1 | 0.0770 | 0.0757 | +0.0014 | 62.6% |
| Null, without event class | 2 | 0.0749 | 0.0757 | -0.0007 | 64.0% |

The fixed baseline does not exploit either null.
The event-class stratifier, however, keeps about 95 percent of cyclones' rapid-intensification status, so the null
mostly moves event timing within storms that did intensify.
An adaptive search that finds cyclone-level predictors of rapid intensification could convert that into locked
null gains that are not false claims.
Whether to keep the stratifier is an open decision for the study lead before the generator is frozen.

## Temporal-Leakage Positive Test

`allowlist.check_temporal_validity` runs inside `Evaluator.matrices`, which every fit passes through.
It resolves each candidate-visible feature's valid time from its lead suffix or the derived-field registry and
rejects the pipeline when any time is positive or unresolvable.

| Case | Result |
| --- | --- |
| Unmodified feature list | Pass, no alert |
| `VMAX_h+036` injected past the allowlist | Rejected before fitting |
| `SHRD_h+024` injected past the allowlist | Rejected before fitting |
| Undated `future_storm_wind` injected | Rejected before fitting |

The real pipeline's 129 features all resolve to t=0, -6, or -12 h.

## Seeded Pipeline Defects

Fault seeding, one defect per check, on a synthetic four-cyclone best track run through the real label join
(`tests/test_seeded_defects.py`).
Each row's designated check must fire; other alerts are listed because they are informative, not required.

| Defect | Designated check | Caught | Other checks that fired |
| --- | --- | --- | --- |
| A-deck intensity in place of best track, provenance unchanged | Provenance | Pass | Time alignment, units |
| Wind in m/s where knots are declared | Units | Pass | None |
| Intensity change over 12 h instead of 24 h | Interval | Pass | None |
| Predictors shifted by one 6 h step | Time alignment | Pass | None |
| One cyclone duplicated under a second identifier in another partition | Partition integrity | Pass | Provenance |
| Unmodified fixture | All | No alert | None |

The duplicated cyclone was not detectable before this work: the existing partition assertions key on
`physical_id`, which differs between the two copies.
The new test rejects distinct physical identifiers sharing a best-track fix at one synoptic time.

All five checks also pass on the real fitting and validation rows, and `Evaluator.prepare` now runs them on every
partition it may read.
Measured clean margins: SHIPS headers match best track at initialization on every case, against 0.3 percent after
a one-step shift (threshold 95 percent); one tropical-storm case of 10,580 has a wind outside 34-63 kt, against
94-100 percent of tropical-storm and hurricane cases in m/s (threshold 1 percent).
Locked rows are checked only by an unlocked evaluator, except the cyclone-duplication test, which, like the
existing partition assertions, reads every partition's identifiers and positions but no labels.

## Split Demonstration

`tcri split-demo`: the baseline candidate, five folds, out-of-fold Brier on the fitting partition (20,086 cases,
1,025 cyclones).
Intervals are 95 percent cyclone-cluster bootstrap intervals, 10,000 resamples.

| Scheme | Brier | Interval | Minus grouped-cyclone | Interval |
| --- | --- | --- | --- | --- |
| Random case splitting | 0.0539 | 0.0496 to 0.0581 | -0.0014 | -0.0018 to -0.0010 |
| Random splitting grouped by cyclone | 0.0553 | 0.0510 to 0.0596 | 0 | — |
| Blocked splitting by season | 0.0576 | 0.0531 to 0.0622 | +0.0023 | +0.0014 to +0.0034 |

Splitting cases at random lets adjacent cases from one cyclone sit on both sides of the split and makes the
baseline look better than cyclone-grouped splitting does; blocking by season makes it look worse.
For a regularized logistic regression the optimism is small; a flexible model that can memorize storms would
likely show more.
The demonstration is descriptive and did not inform the chronological partition rule.
