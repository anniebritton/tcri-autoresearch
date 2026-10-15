# Prospective Floor Simulation

Run 2026-10-15 on the fitting partition (1982-2015) only.
No validation, locked-test, or prospective case was read.
Produced by `uv run python -m tcri.cli floor-simulation` with default settings, code in `src/tcri/floor_simulation.py`.

## Result

* The expected cyclone-cluster 95 percent half-width on the paired Brier difference falls below the 0.01 target
  (`PROSPECTIVE_TARGET_HALF_WIDTH`) by more than two Monte Carlo standard errors, under all three simulation seeds,
  from **70 events** and from **45 physical cyclones**.
* Written to `src/tcri/config.py` as `PROSPECTIVE_SIMULATED_MIN_EVENTS = 70` and `PROSPECTIVE_MIN_CYCLONES = 45`.
* `PROSPECTIVE_MIN_EVENTS = 10` stays as the declared reporting convention.
  At 10 events the expected half-width is about 0.019, nearly twice the target, so 10 events supports counts and
  data-path checks, not a skill claim.
* A skill claim on the prospective test therefore needs at least 70 events, at least 45 cyclones,
  and an interval excluding zero.
  The post-freeze 2026 window is expected to fall well short of both floors.
* The two floors are not redundant.
  Subsamples reaching 70 events hold about 55 cyclones on average, and 45 cyclones hold about 58 events,
  so either can bind in a given season.

## Method

* **Forecasts.**
  The baseline candidate (`candidates/baseline.py`) is refitted once per fitting season with that season held out
  (leave-one-season-out, 34 folds), through the evaluator's ordinary candidate boundary (`Evaluator.predict`),
  which now fits once and predicts batches holding at most one case per cyclone, each in a fresh process.
  The floors were computed when that boundary instead permuted target rows with a fixed seed; the baseline's
  prediction for a row depends on that row alone, so the change leaves its forecasts, and these floors, as they were.
  Each held-out season is predicted by a model that never saw it.
* **Reference.**
  The base-rate reference is recomputed per fold as the per-basin event frequency of the other 33 seasons,
  so the reference does not see the season it scores either.
* **Quantity.**
  Paired Brier difference, baseline minus reference, on identical cases: the quantity a prospective skill claim tests.
* **Subsampling by season.**
  Fitting seasons are drawn in random order without replacement.
  Each drawn season contributes all its cyclones in chronological order of their first case,
  and the subsample stops at the first cyclone that brings the event count to at least k, or at exactly n cyclones.
  Within-season covariation, such as an active or a quiet year, is kept.
* **Interval.**
  Cyclone-cluster percentile bootstrap, 95 percent, as frozen for the study, with 2,000 resamples per replicate
  instead of 10,000; the reported quantity is a mean over 1,000 replicates, not one interval.
* **Monte Carlo error.**
  Each grid point reports the standard error of the mean half-width over its replicates.
  The simulation runs under three seeds, `20261016`, `20261017`, and `20261018`.
* **Floor rule.**
  The smallest grid value from which every larger grid value has mean half-width plus two Monte Carlo standard errors
  below 0.01, under every seed.
  An earlier 200-replicate, single-seed run that pooled cyclones across seasons gave 60 events and 50 cyclones;
  60 events was within Monte Carlo error of the target and is superseded.

## Fitting-Period Sample

* 20,086 cases, 1,366 events, 1,025 physical cyclones, 34 seasons.
* Leave-one-season-out paired difference, baseline minus fold reference: -0.0078.

## Half-Width Against Events

Mean half-width with its Monte Carlo standard error under each seed; the other columns are from the first seed.

| Target k | Seed 1 | Seed 2 | Seed 3 | Mean events | Mean cyclones | Mean seasons | 10th-90th percentile | Excludes zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.0165 ± 0.0005 | 0.0153 ± 0.0004 | 0.0154 ± 0.0004 | 6.8 | 6.2 | 1.00 | 0.0025-0.0398 | 0.40 |
| 10 | 0.0183 ± 0.0004 | 0.0188 ± 0.0004 | 0.0190 ± 0.0004 | 12.3 | 10.7 | 1.00 | 0.0072-0.0358 | 0.18 |
| 15 | 0.0164 ± 0.0003 | 0.0161 ± 0.0003 | 0.0165 ± 0.0003 | 16.9 | 13.6 | 1.03 | 0.0069-0.0258 | 0.22 |
| 20 | 0.0147 ± 0.0002 | 0.0151 ± 0.0002 | 0.0151 ± 0.0003 | 22.2 | 17.4 | 1.02 | 0.0052-0.0255 | 0.22 |
| 25 | 0.0129 ± 0.0002 | 0.0127 ± 0.0002 | 0.0131 ± 0.0002 | 26.5 | 20.6 | 1.05 | 0.0058-0.0201 | 0.18 |
| 30 | 0.0126 ± 0.0002 | 0.0128 ± 0.0002 | 0.0127 ± 0.0002 | 32.0 | 23.8 | 1.11 | 0.0053-0.0213 | 0.23 |
| 40 | 0.0107 ± 0.0002 | 0.0109 ± 0.0002 | 0.0112 ± 0.0002 | 42.3 | 32.2 | 1.55 | 0.0046-0.0160 | 0.34 |
| 50 | 0.0105 ± 0.0001 | 0.0103 ± 0.0001 | 0.0103 ± 0.0001 | 51.8 | 39.6 | 1.79 | 0.0061-0.0150 | 0.35 |
| 60 | 0.0097 ± 0.0001 | 0.0095 ± 0.0001 | 0.0098 ± 0.0001 | 62.0 | 46.9 | 2.02 | 0.0058-0.0140 | 0.42 |
| 70 | 0.0091 ± 0.0001 | 0.0089 ± 0.0001 | 0.0089 ± 0.0001 | 72.0 | 54.8 | 2.28 | 0.0055-0.0128 | 0.45 |
| 80 | 0.0085 ± 0.0001 | 0.0083 ± 0.0001 | 0.0084 ± 0.0001 | 81.9 | 61.8 | 2.49 | 0.0051-0.0117 | 0.54 |
| 90 | 0.0081 ± 0.0001 | 0.0080 ± 0.0001 | 0.0081 ± 0.0001 | 92.1 | 69.3 | 2.79 | 0.0052-0.0108 | 0.56 |
| 100 | 0.0075 ± 0.0001 | 0.0075 ± 0.0001 | 0.0076 ± 0.0001 | 102.0 | 77.5 | 3.03 | 0.0050-0.0101 | 0.60 |
| 120 | 0.0071 ± 0.0001 | 0.0069 ± 0.0001 | 0.0070 ± 0.0001 | 122.0 | 91.7 | 3.51 | 0.0049-0.0096 | 0.68 |
| 150 | 0.0063 ± 0.0001 | 0.0062 ± 0.0001 | 0.0064 ± 0.0001 | 152.1 | 114.5 | 4.24 | 0.0045-0.0083 | 0.80 |
| 200 | 0.0055 ± 0.0000 | 0.0055 ± 0.0000 | 0.0055 ± 0.0000 | 202.0 | 151.6 | 5.47 | 0.0042-0.0071 | 0.93 |
| 300 | 0.0045 ± 0.0000 | 0.0046 ± 0.0000 | 0.0045 ± 0.0000 | 301.9 | 226.9 | 7.96 | 0.0036-0.0056 | 0.99 |

At 60 events seed 3 gives 0.00980 ± 0.00012, within two standard errors of the target, which is why the floor is 70.
The 110, 130, 140, 175, and 250 grid points are in the JSON output and continue the same decline.

## Half-Width Against Cyclones

| Cyclones | Seed 1 | Seed 2 | Seed 3 | Mean events | Mean seasons | 10th-90th percentile | Excludes zero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.0178 ± 0.0004 | 0.0174 ± 0.0004 | 0.0175 ± 0.0004 | 5.4 | 1.00 | 0.0035-0.0434 | 0.33 |
| 10 | 0.0144 ± 0.0003 | 0.0145 ± 0.0003 | 0.0139 ± 0.0003 | 10.9 | 1.00 | 0.0046-0.0283 | 0.33 |
| 20 | 0.0127 ± 0.0002 | 0.0130 ± 0.0002 | 0.0127 ± 0.0002 | 26.4 | 1.00 | 0.0057-0.0215 | 0.29 |
| 30 | 0.0116 ± 0.0002 | 0.0115 ± 0.0002 | 0.0115 ± 0.0002 | 40.3 | 1.40 | 0.0052-0.0208 | 0.29 |
| 35 | 0.0105 ± 0.0001 | 0.0106 ± 0.0001 | 0.0105 ± 0.0001 | 45.5 | 1.85 | 0.0052-0.0151 | 0.29 |
| 40 | 0.0100 ± 0.0001 | 0.0097 ± 0.0001 | 0.0101 ± 0.0001 | 51.5 | 1.98 | 0.0054-0.0147 | 0.36 |
| 45 | 0.0093 ± 0.0001 | 0.0093 ± 0.0001 | 0.0095 ± 0.0001 | 58.4 | 2.00 | 0.0056-0.0136 | 0.39 |
| 50 | 0.0089 ± 0.0001 | 0.0090 ± 0.0001 | 0.0089 ± 0.0001 | 65.1 | 2.04 | 0.0056-0.0121 | 0.42 |
| 60 | 0.0083 ± 0.0001 | 0.0083 ± 0.0001 | 0.0083 ± 0.0001 | 78.9 | 2.46 | 0.0051-0.0120 | 0.47 |
| 80 | 0.0073 ± 0.0001 | 0.0072 ± 0.0001 | 0.0071 ± 0.0001 | 106.3 | 3.08 | 0.0051-0.0099 | 0.61 |
| 100 | 0.0065 ± 0.0001 | 0.0066 ± 0.0001 | 0.0066 ± 0.0001 | 131.0 | 3.88 | 0.0048-0.0085 | 0.68 |
| 150 | 0.0055 ± 0.0000 | 0.0055 ± 0.0000 | 0.0055 ± 0.0000 | 199.7 | 5.46 | 0.0042-0.0069 | 0.86 |
| 200 | 0.0048 ± 0.0000 | 0.0048 ± 0.0000 | 0.0048 ± 0.0000 | 265.5 | 7.12 | 0.0038-0.0058 | 0.96 |
| 300 | 0.0039 ± 0.0000 | 0.0039 ± 0.0000 | 0.0039 ± 0.0000 | 398.1 | 10.45 | 0.0033-0.0045 | 1.00 |

The "excludes zero" column is the fraction of replicates whose interval excludes zero.
It is a rough power figure for an effect of the fitting-period size, not a property of the floors.

## Limits

* **Small samples understate the half-width.**
  At k = 5 the mean half-width is lower than at k = 10, and its 10th percentile is near zero.
  With a handful of cyclones the cluster bootstrap cannot express between-cyclone variation,
  which is the few-clusters failure Cameron et al. (2008) describe.
  The floor rule requires every larger grid value to clear the target, so this artifact cannot set a floor.
* **One candidate.**
  The baseline's spread stands in for the selected candidates'.
  A sharper candidate can have larger per-case loss differences against the reference and may need more events.
* **Whole seasons, not late seasons.**
  A drawn season contributes cyclones from its start; the 2026 post-freeze window holds only late-season storms,
  whose event mix may differ.
* **Fitting-period climate and data vintage.**
  The 1982-2015 developmental record, pooled over both basins, may differ from a 2026 sample dominated by one basin
  and scored on real-time `lsdiag` predictors.
* **Grid resolution.**
  The floors are grid points, so the true crossing lies between the previous grid point and the reported one
  (60-70 events, 40-45 cyclones).
