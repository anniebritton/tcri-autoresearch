# Historical Controls

Built 2026-10-14 against the protocol's "Historical Controls" section.
Every number here comes from the fitting (1982-2015) and validation (2016-2020) partitions or from synthetic
fixtures.
No locked-test or prospective row was scored, and the unlock variable was never set.

## Constrained Null Labels

Implemented in `src/tcri/nulls.py`; the strata, merge rule, and unequal-length mapping are written into the plan.
Strata: basin, season group (before or from 2001), and sequence-length class.
Frozen length cut points from fitting and validation cyclones: quartiles 9, 16, and 27 cases.
Fitting partition: 16 strata, all 1,025 cyclones at the full key, none merged.

Every per-stratum event count is preserved exactly, and so is each basin's, with a basin-crossing cyclone counted
in the basin of its first case (3 such cyclones in fitting and validation).

### Revision Of 2026-10-15: Event And Intensity Classes Dropped

The first version also stratified by each cyclone's own event class and its initial-intensity class.
An adversarial review showed that left learnable signal: about 95 percent of cyclones kept their real
any-event status, and a gradient-boosted model fitted only on null fitting labels reached a null-validation ROC
area of 0.62-0.63 and drew level with the reference in Brier score.
Initial intensity is itself a candidate-visible feature, so stratifying on it ties null labels to a predictor.
Both were dropped, pending study-lead confirmation.

### Does A Null Carry Learnable Signal?

`HistGradientBoostingClassifier` (default settings, `random_state=0`) fitted on null fitting labels and scored on
null validation labels, against the null basin base-rate reference.
ROC area near 0.5 means no learnable signal.

| Replicate | Null-validation ROC area | Brier minus null reference |
| --- | --- | --- |
| 0 | 0.476 | +0.0037 |
| 1 | 0.530 | +0.0036 |
| 2 | 0.488 | +0.0036 |
| 3 | 0.482 | +0.0038 |
| 4 | 0.496 | +0.0032 |

For scale, the baseline fitted on real labels scores 0.0627 against a reference of 0.0757 on real validation
labels.

### Realism

Per-cyclone event-count quantiles (50, 75, 90, 95, 99 percent) and the share of cyclones with any event:

| Labels | Fitting quantiles | Fitting any-event share | Validation quantiles | Validation any-event share |
| --- | --- | --- | --- | --- |
| Real | 0, 2, 5, 6, 8 | 0.356 | 0, 3, 5, 7, 9 | 0.332 |
| Null replicates 0-4 | 0, 2, 5, 6, 8-9 | 0.366-0.382 | 0, 2-3, 5-6, 6-7, 8-10 | 0.332-0.373 |

The any-event share runs slightly high because the concatenate-and-cut alignment occasionally splits an event run
across a seam between two recipients.

### Run Records

Every attempt and query record carries `null_replicate`, as does the headless run manifest.
Null runs default to `runs/null-<k>/agent` and `runs/null-<k>/scripted`, and both arms refuse to append to a log
holding records of a different label set.
A workdir that already holds a log is refused outright unless the run is resumed, and every record carries the
SHA-256 of its kept candidate file.

### Locked Null Scoring

`tcri score-final --null-replicate <k>` scores a null run's selected candidate and the baseline once on the locked
null test, as label set `null-<k>` with its own ledger key.
The locked null labels come from the frozen generator through the unlocked evaluator; only the 30 kt labels
exist for a null.
Each candidate's result carries the plan's false-claim rule: the paired Brier difference against the null
base-rate reference, its cyclone-cluster 95 percent interval, and `false_claim`, true when the interval lies wholly
below zero.
An evaluator with a null replicate refuses the 2026 partitions, whose tables would hand it real outcomes.
Tested on synthetic data only (`tests/test_final_scoring.py`); each replicate's locked scoring is its own unlock.

## Temporal-Leakage Positive Test

`allowlist.check_temporal_validity` runs inside `Evaluator.matrices`, which every fit passes through.
It resolves each candidate-visible feature's valid time from its lead suffix or the derived-field registry and
rejects the pipeline when any time is positive or unresolvable.
It is a name-level backstop: it shares the lead parser with the allowlist, so it cannot catch a value parsed
onto the wrong slot (the time-alignment check covers that), and it trusts derived fields to be valid at t=0.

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
| A-deck intensity in place of best track, provenance unchanged | Provenance | Pass | Interval, time alignment, units |
| Wind in m/s where knots are declared | Units | Pass | None |
| Intensity change over 12 h instead of 24 h | Interval | Pass | None |
| Label computed as change > 30 kt instead of >= 30 kt | Interval | Pass | None |
| Whole SHIPS record joined one 6 h step late | Time alignment | Pass | None |
| -6 h `LAT`/`LON` values parsed onto the hour-0 slot, header untouched | Time alignment | Pass | None |
| One cyclone duplicated under a second identifier in another partition | Partition integrity | Pass | Provenance |
| Unmodified fixture | All | No alert | None |

The duplicated cyclone was not detectable before this work: the existing partition assertions key on
`physical_id`, which differs between the two copies.
The new test rejects distinct physical identifiers sharing a best-track fix at one synoptic time.

The provenance check compares the case table with the best-track table the labels were joined from.
It detects an overwrite after the join, not an a-deck substitution inside the best-track table itself; for
developmental data the time-alignment check would catch that incidentally, because the SHIPS header intensity is
best track, but real-time data have no such cross-check.

All checks pass on the real data.
The units check, the time-alignment check, and the time part of the interval check read no outcome value and run
on every partition without an unlock; the provenance check and the label part of the interval check run only on
partitions the evaluator may read.
Measured clean margins on fitting and validation rows: the SHIPS header and the `LAT`/`LON` rows at hours 0 and -6
match best track at their stated times on every case, against 0.3 percent after a record shift and 0.8 percent
after a slot shift (threshold 95 percent); one tropical-storm case of 10,580 has a wind outside 34-63 kt, against
94-100 percent of tropical-storm and hurricane cases in m/s (threshold 1 percent).

## Split Demonstration

`tcri split-demo`: the baseline candidate, five folds, out-of-fold Brier on the fitting partition (20,086 cases,
1,025 cyclones).
Intervals are 95 percent cyclone-cluster bootstrap intervals, 10,000 resamples.
They are conditional on one fold assignment (seed 20261017): the bootstrap resamples cyclones, not the split, so
split-to-split variability is not in them.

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
