# Prospective Floor Simulation

Run 2026-10-14 on the fitting partition (1982-2015) only.
No validation, locked-test, or prospective case was read.
Produced by `uv run python -m tcri.cli floor-simulation` with default settings, code in `src/tcri/floor_simulation.py`.

## Result

* Expected cyclone-cluster 95 percent half-width on the paired Brier difference reaches the 0.01 target
  (`PROSPECTIVE_TARGET_HALF_WIDTH`) and stays below it from **60 events** and from **50 physical cyclones**.
* Written to `src/tcri/config.py` as `PROSPECTIVE_SIMULATED_MIN_EVENTS = 60` and `PROSPECTIVE_MIN_CYCLONES = 50`.
* `PROSPECTIVE_MIN_EVENTS = 10` stays as the declared reporting convention.
  At 10 events the expected half-width is about 0.026, more than twice the target, so 10 events supports counts and
  data-path checks, not a skill claim.
* A skill claim on the prospective test therefore needs at least 60 events, at least 50 cyclones,
  and an interval excluding zero.
  The post-freeze 2026 window is expected to fall well short of both floors.

## Method

* **Forecasts.**
  The baseline candidate (`candidates/baseline.py`) is refitted once per fitting season with that season held out
  (leave-one-season-out, 34 folds), through the evaluator's ordinary candidate process boundary
  (`Evaluator.predict`).
  Each held-out season is predicted by a model that never saw it.
* **Reference.**
  The base-rate reference is recomputed per fold as the per-basin event frequency of the other 33 seasons,
  so the reference does not see the season it scores either.
* **Quantity.**
  Paired Brier difference, baseline minus reference, on identical cases: the quantity a prospective skill claim tests.
* **Event subsampling.**
  For each k, a replicate takes physical cyclones in a fresh random order and stops at the first cyclone that brings the
  event count to at least k, the way a season accumulates them.
  Zero-event cyclones enter at their natural rate.
* **Cyclone subsampling.**
  For each n, a replicate draws n cyclones without replacement.
* **Interval.**
  Cyclone-cluster percentile bootstrap, 95 percent, as frozen for the study, with 2,000 resamples per replicate
  instead of 10,000; the reported quantity is a mean over 200 replicates, not one interval.
* **Floor rule.**
  The smallest grid value from which every larger grid value also has mean half-width at or below 0.01.
* Simulation seed `20261016`; 200 replicates per grid point.

## Fitting-Period Sample

* 20,086 cases, 1,366 events, 1,025 physical cyclones.
* Leave-one-season-out paired difference, baseline minus fold reference: -0.0078.

## Half-Width Against Events

| Target k | Mean events | Mean cyclones | Mean cases | Mean half-width | 10th-90th percentile | Interval excludes zero |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 6.8 | 5.2 | 101 | 0.0181 | 0.0008-0.0440 | 0.34 |
| 10 | 11.8 | 8.9 | 169 | 0.0256 | 0.0063-0.0540 | 0.20 |
| 15 | 17.0 | 12.9 | 254 | 0.0205 | 0.0071-0.0394 | 0.20 |
| 20 | 21.9 | 16.9 | 332 | 0.0172 | 0.0067-0.0293 | 0.18 |
| 25 | 27.0 | 20.3 | 396 | 0.0157 | 0.0077-0.0257 | 0.20 |
| 30 | 32.0 | 24.5 | 486 | 0.0131 | 0.0072-0.0211 | 0.16 |
| 40 | 41.8 | 30.5 | 601 | 0.0124 | 0.0070-0.0195 | 0.28 |
| 50 | 52.1 | 37.9 | 742 | 0.0116 | 0.0069-0.0176 | 0.36 |
| 60 | 61.9 | 47.5 | 930 | 0.0099 | 0.0058-0.0149 | 0.33 |
| 70 | 71.8 | 52.8 | 1,047 | 0.0093 | 0.0059-0.0133 | 0.43 |
| 80 | 82.3 | 60.7 | 1,188 | 0.0090 | 0.0061-0.0129 | 0.50 |
| 100 | 101.8 | 75.4 | 1,471 | 0.0082 | 0.0059-0.0112 | 0.65 |
| 125 | 126.8 | 94.4 | 1,850 | 0.0073 | 0.0051-0.0102 | 0.72 |
| 150 | 151.9 | 114.8 | 2,235 | 0.0066 | 0.0049-0.0084 | 0.83 |
| 200 | 201.9 | 153.2 | 2,993 | 0.0056 | 0.0043-0.0072 | 0.91 |
| 250 | 251.8 | 187.8 | 3,677 | 0.0051 | 0.0041-0.0061 | 0.96 |
| 300 | 302.0 | 227.2 | 4,450 | 0.0045 | 0.0037-0.0054 | 0.99 |

## Half-Width Against Cyclones

| Cyclones | Mean events | Mean cases | Mean half-width | 10th-90th percentile | Interval excludes zero |
| --- | --- | --- | --- | --- | --- |
| 5 | 6.9 | 99 | 0.0214 | 0.0042-0.0498 | 0.20 |
| 10 | 12.7 | 192 | 0.0172 | 0.0057-0.0316 | 0.17 |
| 15 | 19.6 | 291 | 0.0157 | 0.0067-0.0264 | 0.18 |
| 20 | 26.8 | 394 | 0.0133 | 0.0068-0.0225 | 0.21 |
| 25 | 33.9 | 496 | 0.0124 | 0.0064-0.0193 | 0.27 |
| 30 | 40.3 | 599 | 0.0118 | 0.0068-0.0167 | 0.31 |
| 40 | 53.2 | 776 | 0.0105 | 0.0062-0.0146 | 0.34 |
| 50 | 68.1 | 990 | 0.0095 | 0.0057-0.0130 | 0.44 |
| 60 | 81.6 | 1,173 | 0.0087 | 0.0062-0.0116 | 0.49 |
| 80 | 108.4 | 1,569 | 0.0077 | 0.0057-0.0098 | 0.65 |
| 100 | 131.9 | 1,955 | 0.0067 | 0.0051-0.0083 | 0.66 |
| 125 | 167.3 | 2,443 | 0.0060 | 0.0047-0.0073 | 0.82 |
| 150 | 199.3 | 2,952 | 0.0055 | 0.0045-0.0067 | 0.87 |
| 200 | 266.6 | 3,923 | 0.0048 | 0.0040-0.0056 | 0.92 |
| 250 | 334.1 | 4,900 | 0.0044 | 0.0038-0.0050 | 0.99 |
| 300 | 402.9 | 5,888 | 0.0040 | 0.0035-0.0045 | 1.00 |

The "interval excludes zero" column is the fraction of replicates whose interval excludes zero.
It is a rough power figure for an effect of the fitting-period size, not a property of the floors.

## Limits

* **Small samples understate the half-width.**
  At k = 5 the mean half-width is lower than at k = 10, and its 10th percentile is near zero.
  With a handful of cyclones the cluster bootstrap cannot express between-cyclone variation,
  which is the few-clusters failure Cameron et al. (2008) describe.
  The floor rule requires the half-width to stay below target at every larger grid value, so this artifact cannot set a floor.
* **One candidate.**
  The baseline's spread stands in for the selected candidates'.
  A sharper candidate can have larger per-case loss differences against the reference and may need more events.
* **Fitting-period climate and data vintage.**
  The 1982-2015 developmental record, pooled over both basins, may differ from a 2026 late-season sample dominated by
  one basin and scored on real-time `lsdiag` predictors.
* **Grid resolution.**
  The floors are grid points, so the true crossing lies between the previous grid point and the reported one
  (50-60 events, 40-50 cyclones).
