# Research Plan: Testing An Agent-Run Prediction Loop On Rapid Intensification

This plan is written for an Earth scientist with applied machine-learning experience. The related
[AGU IN002 abstract](IN002-abstract.md) has been submitted and is frozen. This working plan may evolve, but changes
to it must not be back-propagated into the submitted abstract unless the submission is formally reopened.

## Research Question

When a coding agent repeatedly changes a model to improve one validation score, how often do the selected gains
survive evaluation on data the agent never saw?

The prediction task is tropical-cyclone rapid intensification. It provides a rare-event probability target,
well-documented predictors, and operational guidance for a secondary comparison. The aim is to evaluate the
automated model-selection process, not to produce a new operational forecast.

The design measures transfer from agent-visible validation data to untouched historical and prospective data. It
does not identify a single cause when transfer fails. Adaptive validation reuse, sampling variation, changing
observing and modeling systems, revised labels, and environmental nonstationarity can all contribute.

### Primary Estimand

Decided 2026-10-15. A raw validation-to-test gap cannot separate adaptive overfitting from change between
2016-2020 and 2021-2023; most of the accuracy drop on a fresh ImageNet test set came from distribution shift, not
from adaptive reuse (Recht et al. 2019). The primary quantity is therefore a difference of differences: the
selected candidate's change in Brier score from validation to locked test, minus the frozen baseline candidate's
change on the same cases. The same quantity is reported for the scripted arm's selected candidate. Every term is a
paired Brier difference on identical cases, with cyclone-cluster intervals. A positive value means the search's
validation gain shrank on the locked test by more than temporal shift alone explains.

## Data Partitions

Four chronological partitions have distinct roles.

* **Model fitting, 1982-2015.** Every candidate model is fitted on these cases.
* **Agent-visible validation, 2016-2020.** The agent receives one aggregate score after each candidate. It never
  receives case-level results or labels.
* **Locked historical test, 2021-2023.** The evaluator scores each selected final model once. No result from this
  partition is returned to the agent or used to change the protocol.
* **Prospective test, 2026.** Eligible cases initialized after protocol publication are scored once after the
  predeclared cutoff. This small sample tests the real-time data path and documents later label revisions; it is
  not expected to provide a precise forecast-skill estimate.

The locked historical test replaces the earlier proposal for multiple nested retrospective agent searches. It
provides an immediate untouched result without multiplying the agent-run budget.

All cases from one physical cyclone belong to one partition. Chronological boundaries determine the partition;
the physical-cyclone identifier prevents duplication and handles any system that crosses a basin or calendar
boundary.

## Target And Eligible Cases

At each 00, 06, 12, or 18 UTC initialization, the model estimates the probability that maximum sustained wind
will increase by at least 30 kt over the following 24 hours.

The proposed primary population is:

* numbered tropical cyclones in the Atlantic (`AL`) or eastern Pacific (`EP`);
* tropical status at initialization;
* initial center over water;
* valid maximum-wind estimates at initialization and 24 hours later;
* no crossing of a major land mass during the 24-hour outcome window; and
* no internal or training identifiers in the `80`-`89` range.

Invests, subtropical stages, extratropical stages, and central-Pacific initializations are excluded from the
primary analysis. A basin-crossing cyclone remains one physical system, but only cases initialized under an
in-scope basin identifier are scored. A tropical-cyclone scientist must approve these rules before the protocol
is frozen.

The exact water/land implementation is not yet frozen. SHIPS supplies `DTL`, the distance to major land, and sets
`DELV` to `9999` for intervals that cross a major land mass. The case rules must state the exact field, sign
convention, threshold, and any independent land mask used for the initial-over-water test.

**History, 2026-08-19: the `DELV` land-crossing rule was removed.** Using a missing `DELV` at the
outcome lead as the land-crossing signal was tried and removed. Measurement showed that field is missing mainly
when the system has reached a remnant-low or extratropical stage by +24 h, not when land is crossed: 1,476 of the
3,268 cases it removed were more than 500 km from land at initialization, and `DELV` at the outcome lead
correlates 0.9999 with the labelled intensity change. The filter therefore conditioned the population on the
outcome, and it did so unevenly — removing 10.4 percent of fitting cases, 18.2 of validation, and 18.7 of the
locked test, a spread that would have manufactured part of the validation-to-locked-test gap this study exists to
measure. Removing it narrowed the partition event-rate spread from 2.15 to 1.24 percentage points.

From then until the position-only rule below was implemented, the primary population contained land-crossing
cases.
That rule is now in force in `src/tcri/landmask.py`, on the historical and the 2026 paths alike.

**Decided 2026-10-15: a position-only land rule.** Best-track positions are interpolated hourly from t=0 to t+24 h and
tested against a named land mask; a case is excluded if the center is over land at t=0 or for more than one hour
within the window, following Kaplan & DeMaria (2003)'s one-hour tolerance. The literature's companion condition,
that the system also remain tropical through t+24 h, is deliberately not adopted: it conditions the population on
the outcome, the defect that removed the `DELV` rule. `DTL > 0` is retired, since no source supports it as an
over-water test and `DTL` measures distance to major land only.

The outcome is a probability, not a binary forecast. Consecutive cases from the same cyclone overlap and are not
treated as independent observations.

The 30 kt threshold is the conventional definition (Kaplan & DeMaria 2003; Kaplan et al. 2010). It was derived as
approximately the 95th percentile of Atlantic 24-h intensity change and sits at the 94th percentile in the Atlantic
and the 92nd in the eastern Pacific. Best-track intensity carries roughly 8-14 kt of uncertainty per fix (Landsea &
Franklin 2013; Torn & Snyder 2012), which is large against a 30 kt difference. Final candidates are therefore also
scored with 25 kt and 35 kt thresholds as a sensitivity analysis. Candidates are fitted once, on the 30 kt labels;
only the scoring threshold changes.

## Predictor Rule

The candidate model may receive only information available at forecast issuance.

The protocol will publish a field-level allowlist containing, for every predictor:

* source record and field name;
* permitted time index;
* units and scaling;
* missing-value representation;
* historical and real-time definitions; and
* the reason the value was available at initialization.

The default rule excludes every positive-lead column from the developmental files. Those columns contain
post-initialization analyses centered along the best track, whereas positive-lead columns in real-time `lsdiag`
files describe forecast conditions along an operational track. Treating them as interchangeable would introduce
future information historically and a provenance mismatch prospectively.

Allowed time indices are therefore limited to initialization and documented lags, such as `t=0`, `t=-6`, and
`t=-12`, subject to field-level review. Absolute date, year, ATCF identifier, row number, partition label, and
other direct case identifiers are not exposed to candidate code. Basin and day of year may be allowed because
they are available at issuance and have a physical climatological interpretation; that choice is frozen in the
allowlist.

Missingness is itself time-dependent because satellite and ocean predictors were introduced at different dates.
Missing-value indicators are permitted, but the report must show performance by era and repeat the primary
analysis on a modern-era subset chosen before the locked test is opened.

## Data Sources

### SHIPS Developmental Predictors

The [SHIPS development data page](https://rammb2.cira.colostate.edu/research/tropical-cyclones/ships/development_data/)
at CIRA is the index. The exact files are:

* Atlantic: [`lsdiaga_1982_2023_sat_ts_7day.txt`](https://rammb-data.cira.colostate.edu/ships/data/AL/lsdiaga_1982_2023_sat_ts_7day.txt)
* Eastern Pacific: [`lsdiage_1982_2023_sat_ts_7day.txt`](https://rammb-data.cira.colostate.edu/ships/data/EP/lsdiage_1982_2023_sat_ts_7day.txt)
* Predictor documentation: [`ships_predictor_file.pdf`](https://rammb-data.cira.colostate.edu/ships/data/ships_predictor_file.pdf)

The record ends in 2023. Both files were accessible without authentication on 4 August 2026. The Atlantic file
is 358,758,792 bytes and the eastern-Pacific file is 438,633,202 bytes, for a total of 797,391,994 bytes
(approximately 798 MB or 760 MiB) of fixed-width text. They have not yet been downloaded into this workspace.
The protocol records the exact downloaded bytes, retrieval time, SHA-256 hash, and source-documentation version
because predictor definitions and upstream analysis systems change through the record.

### Historical Labels

Historical labels come from final best track in the [NHC HURDAT2 directory](https://www.nhc.noaa.gov/data/hurdat/):

* Atlantic: [`hurdat2-1851-2025-02272026.txt`](https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-02272026.txt)
* Eastern and central Pacific: [`hurdat2-nepac-1949-2025-02272026.txt`](https://www.nhc.noaa.gov/data/hurdat/hurdat2-nepac-1949-2025-02272026.txt)
* Format: [`hurdat2-format-nov2019.pdf`](https://www.nhc.noaa.gov/data/hurdat/hurdat2-format-nov2019.pdf)

All three endpoints were accessible without authentication on 4 August 2026 and cover every proposed historical
partition. The files have not yet been downloaded into this workspace. Filenames include a revision date, so the
protocol pins both the filename and content hash. The join must also check whether later HURDAT2 revisions changed
an intensity or position used when CIRA constructed the developmental record.

### Historical Operational SHIPS Archive

NHC also retains operational SHIPS products in the
[`archive/MESSAGES/`](https://ftp.nhc.noaa.gov/atcf/archive/MESSAGES/) tree, with annual directories from 1999
through 2025. These annual archives include both `lsdiag` and `stext`; examples are the
[2023 `lsdiag` archive](https://ftp.nhc.noaa.gov/atcf/archive/MESSAGES/2023/lsdiag/) and
[2023 `stext` archive](https://ftp.nhc.noaa.gov/atcf/archive/MESSAGES/2023/stext/).

This makes historical operational-provenance checks possible for 2016–2023. Availability is not complete:
`stext` and `lsdiag` counts diverge for some years, and some probability tables contain missing sentinels. The
SHIPS-RII comparison therefore uses an explicitly matched case subset rather than assuming one-to-one coverage.

### Real-Time 2026 Sources

The [NHC ATCF server](https://ftp.nhc.noaa.gov/atcf/) provides:

* [`lsdiag/`](https://ftp.nhc.noaa.gov/atcf/lsdiag/): real-time SHIPS input fields by cyclone and synoptic time;
* [`stext/`](https://ftp.nhc.noaa.gov/atcf/stext/): human-readable SHIPS output and RI probability tables;
* [`aid_public/`](https://ftp.nhc.noaa.gov/atcf/aid_public/): a-decks containing operational guidance; and
* [`btk/`](https://ftp.nhc.noaa.gov/atcf/btk/): working b-decks containing the current best-track estimate.

The annual MESSAGES archive improves recoverability but does not replace real-time capture. Files can be corrected
or replaced before the annual archive is assembled, so only versioned in-season retrievals establish which bytes
were available at a particular time.

The 3 August capture contains 314 `lsdiag` and 308 `stext` data files from 6 March through 2 August, totaling
8,271,713 bytes. All 622 manifest checksums passed on 4 August, and the filename sets matched the live NHC
directories at the time of the audit. They are stored under `agu-26/data/rt2026/` and excluded from Git. Since 15 October,
`tcri capture` versions all four sources under `agu-26/data/capture2026/`; a launchd schedule is written but not
installed. The 2026 real-time data path is described in [`reports/realtime-path.md`](reports/realtime-path.md).

The recurring capture must version all four sources. A-decks and b-decks are cumulative but can be corrected;
fetching only the end-of-season copy would not preserve what was available earlier. Each run retains the bytes,
request URL, UTC retrieval time, file size, and checksum.

### Cyclone Identity

An ATCF identifier is not always a physical-cyclone identifier. Invest numbers are reused, named systems are
renumbered, and basin crossings can produce a second ATCF identifier.

Before building a large reconstruction pipeline, inspect the developmental files and quantify:

* whether invest and named-system phases both occur under separate identifiers;
* whether duplicate cases exist after the HURDAT2 join; and
* which basin crossings affect an in-scope case.

Use authoritative keys where available: [IBTrACS v04r01](https://www.ncei.noaa.gov/products/international-best-track-archive)
`SID` and `USA_ATCF_ID` for cross-basin identity, and the [NHC ATCF index](https://ftp.nhc.noaa.gov/atcf/index/)
for current-system metadata. Both sources are public and require no registration. Neither guarantees a complete
invest-to-named-storm mapping, so use position-and-time overlap only for unresolved cases. Publish the resulting
mapping, its method for each cyclone, and an ambiguity flag. A domain scientist reviews every ambiguous match.

The evaluator asserts that no physical-cyclone identifier occurs in more than one partition and that no
physical-time case occurs twice.

### Availability Status As Of 15 October 2026

| Role | Source | Status |
| --- | --- | --- |
| Historical SHIPS features, 1982–2023 | CIRA developmental files | Retrieved and hashed 2026-08-19 (`data/dev-ships/`); parsed and joined |
| Historical labels, 1982–2023 | NHC HURDAT2 | Retrieved and hashed 2026-08-19 (`data/hurdat2/`); parsed, joined, and checked by the seeded-defect checks |
| Historical operational SHIPS fields | NHC MESSAGES `lsdiag`, 2016–2023 | Verified remotely; not retrieved, since the developmental files are the historical predictor source |
| Historical SHIPS-RII probabilities | NHC MESSAGES `stext`, 2016–2023 | Retrieved and hashed 2026-10-15; matched coverage measured in [`reports/rii-coverage.md`](reports/rii-coverage.md) |
| 2026 real-time SHIPS features | Live NHC `lsdiag` | Manual snapshot through 2 August (`data/rt2026/`); versioned capture from 2026-10-15 (`data/capture2026/`), parsed by the locked real-time path |
| 2026 SHIPS-RII probabilities | Live NHC `stext` | Manual snapshot through 2 August; versioned capture from 2026-10-15; the 2026 matched comparison is not built |
| 2026 public a-decks | Live NHC `aid_public` | Versioned capture from 2026-10-15 (`data/capture2026/`); schedule not installed |
| 2026 working labels | Live NHC `btk` | Versioned capture from 2026-10-15 (`data/capture2026/`); parsed by the locked real-time path |
| Physical-cyclone identity | Track co-location, cross-checked against IBTrACS v04r01 `SID` | Mapping agrees with IBTrACS for 1982-2023 (2026-10-15); two sequential hand-offs and same-basin review pairs still require domain review |
| Final 2026 labels | Future HURDAT2 release | Not yet available |
| 2026 developmental/operational comparison | Future CIRA developmental release | Not yet available; release date unknown |

No verified endpoint above requires authentication or a manual data application. "Verified remotely" does not
mean ready for analysis: the exact bytes still have to be downloaded, hashed, parsed, and joined successfully.

## Evaluation Metrics

For outcomes `y_i` and predicted probabilities `p_i`, the primary metric is mean Brier score:

`BS = mean((p_i - y_i)^2)`

Lower is better. Report the candidate's score and its paired difference from two references:

1. **Primary reference:** the event frequency in the fitting period, estimated separately by basin and frozen
   before validation.
2. **Secondary reference:** the operational SHIPS-RII probability of a 30 kt increase in 24 hours, parsed from the
   `stext` probability table, on the exact subset of cases matched to the same initialization and outcome. This is
   operational guidance, not a peer baseline: the RII averages shear, humidity, divergence, and ocean heat content
   over t=0 to t+24 h from forecast fields (Kaplan et al. 2010), information the candidate allowlist forbids, and its
   development sample includes subtropical cases the primary population excludes. The `SHIPS-RII` row, not
   `Consensus`, is used. The matched subset's event rate is reported beside the full population's.

The [ATCF technology list](https://ftp.nhc.noaa.gov/atcf/docs/nhc_techlist.dat) identifies `RI30` as the 30 kt in
24 h rapid-intensification aid, but ordinary a-deck `RI30` rows do not safely expose the probability needed for a
Brier score. The probability is taken from the matching operational `stext` table. This is SHIPS guidance
available to NHC, not the official NHC intensity forecast. The primary analysis never changes its case population
because the SHIPS-RII probability is missing; the secondary comparison reports the matched subset and coverage
by year and basin. Absence of DTOPS from the technology list means only that it was not found as an ATCF aid, so
the study does not name DTOPS as a baseline without a verified source.

Inference uses paired Brier differences on identical cases. The Brier score is an unbiased estimator; the Brier
skill score is a ratio estimator and is biased for rare events in small samples (Bradley et al. 2008), so skill
scores are reported descriptively and never tested.

Also report calibration by probability bin, precision-recall summaries with the event rate beside every
precision-recall area, and event counts. ROC area is secondary because it does not show the positive predictive
value produced by a rare-event forecast. Probability-bin edges are frozen before outcomes are viewed, and
reliability-diagram uncertainty is computed by cyclone-cluster resampling, because consistency bars that assume
independent cases are too narrow for 6-hourly cases from one storm (Bröcker & Smith 2007; Wilks 2010).

Uncertainty for score differences uses paired resampling by physical cyclone (Hamill 1999; Field & Welsh 2007).
Consecutive cases share 18 of 24 outcome hours, and forecasts become independent only 12-24 h apart (Aberson 2021).
A season-level bootstrap is not used: it is degenerate over the three locked-test seasons and impossible over one
prospective season. Interannual sensitivity is instead shown by a per-season table of paired differences and a
leave-one-season-out jackknife, both descriptive. The protocol fixes the interval method, resample count, and
basin weighting before locked outcomes are viewed.

The full basis for each metric and interval method, with verified citations, is in
[`reports/methods-basis.md`](reports/methods-basis.md).

## Agent And Evaluator Boundary

The agent may edit one candidate-model file. The evaluator owns data loading, partitions, preprocessing,
outcomes, scoring, and the physical-cyclone mapping.

Candidate code receives the fitting data through a fixed interface. The evaluator applies the fitted model to
validation cases and returns one rounded aggregate score. It does not expose validation labels, case-level
scores, identifiers, logs, or filesystem paths. Locked historical and prospective data are not mounted in the
agent environment.

Each iteration starts a fresh agent session. A deterministic renderer supplies the prior attempt number, code,
aggregate score, and short rationale from an append-only log. The history rule is fixed; no unbudgeted history
ablation is part of the primary study.

**Score release (decided 2026-10-15).** The agent receives the output of the parameter-free Ladder mechanism (Blum &
Hardt 2015, Algorithm 2), not the raw score. A new score is released only when a candidate's mean Brier score is
below the current best by more than one standard error of the paired per-case loss difference; it is rounded to
1/n. Otherwise the current best is released again. The comparison uses the unrounded best, because Brier losses are
continuous; a single-case probe sits exactly on the threshold and never releases. The formal bound in that paper is
for the fixed-step variant, whose step at this sample size would be as large as the score; the parameter-free
variant is the one its authors ran in practice and is cited as such. The scripted arm selects through the same
Ladder, so each arm's selected final candidate is its last Ladder improvement.

Before protocol publication, record:

* agent product, CLI or API version, and exact model identifier;
* whether the provider offers a dated model snapshot;
* system and user prompts available to the investigators;
* environment lockfile and permitted libraries;
* random-seed policy;
* score precision;
* CPU, memory, wall-time, and output limits;
* handling of invalid probabilities, exceptions, timeouts, and failed fits; and
* iteration budget and stopping rule.

If the model or hidden system prompt cannot be pinned, the report describes a time-bounded evaluation of that
service rather than an exactly reproducible benchmark.

## Comparison With Non-Agent Search

Adaptive reuse is not unique to language-model agents. To avoid attributing generic model selection to the
agent, run a scripted search over a frozen family of common models and hyperparameters using the same validation
score and query budget.

The scripted search cannot perfectly match the agent's open-ended code changes. It is a reference for how much
validation/test divergence appears under ordinary automated tuning, not a causal estimate of an "agent effect."
The model family, parameter ranges, random-search seed, and number of score queries are frozen before either
locked test is opened.

## Historical Controls

### Run-To-Run Variation

Run the primary agent protocol ten times with the same configuration and allowed seed policy. Report the
distribution of final validation scores, locked historical-test scores, score differences, selected model
families, and failed iterations.

All ten final candidates are frozen before either untouched test is scored, and every candidate is scored once
on each test. No candidate is selected after historical-test or prospective results are known. The protocol
predeclares the across-run summary and designates one run by seed for any single-model diagnostic figures.

This variation is specific to the recorded agent and protocol. It is used to interpret other observed gaps, not
as a universal property of coding agents.

### Constrained Null Labels

Twenty null replicates provide a descriptive frequency, not a precise or general false-positive rate.

The null generator is written in the exchangeability-block terms of Winkler et al. (2014), implemented in
`src/tcri/nulls.py`.
Consecutive cases from one cyclone share most of their outcome window, so cases are never permuted individually.
The exchangeability block is the physical cyclone: its eligible cases in time order, within one partition.
Blocks are exchangeable only within a stratum, and the permutation is a whole-block permutation of label sequences.

Each cyclone is stratified by three attributes:

* basin of its first eligible case;
* season group, before or from 2001, when CIRA's developmental analyses switch from CFSR to operational GFS; and
* sequence-length class, cut at the quartiles of fitting and validation cyclone lengths.

A stratifier is admissible only if the reference already conditions on it or candidate features cannot predict
it; otherwise the null labels keep learnable signal and a locked null gain is not a false claim.
Event and intensity classes were dropped on 2026-10-15 UTC after a review showed they left learnable signal; pending study-lead confirmation.
With them, a gradient-boosted model fitted on null fitting labels reached a null-validation ROC area near 0.63;
without them, five replicates give 0.48 to 0.53.

The length cut points are estimated once from fitting and validation rows; locked rows never enter them.

**Sparse-stratum merge rule.** A stratum must hold at least five cyclones.
Within each partition, cyclones are grouped by the full key and every group of at least five is final.
The remainder are regrouped after dropping season group, then length class, each time keeping groups that reach
five.
Whatever remains is grouped by basin alone, whatever its size.
Basin is never dropped, so each partition's event count by basin is preserved exactly, with a basin-crossing
cyclone counted in the basin of its first case, and the frozen base-rate reference is essentially unchanged under
the null.

**Unequal lengths.** Within a stratum, recipients are taken in identifier order and donors in a seeded random
order.
The donors' sequences are concatenated and cut into consecutive pieces of the recipients' lengths.
When all lengths in a stratum are equal this is exactly a whole-block permutation; otherwise each recipient
receives one contiguous run of the concatenation, which can span a seam between two donors.
The stratum event count is preserved exactly and serial structure is preserved except at seams.
Strata by exact length were rejected because long-lived, event-rich cyclones would be singletons that keep their
real labels.

Replicate `r` of a partition is seeded with `[20261016, r, partition index]`.
The evaluator's `null_replicate` option replaces the fitting and validation labels with a replicate, so a null
agent or scripted run optimizes the null validation score through the unchanged boundary.
Locked null labels are generated by the same procedure only by an unlocked evaluator; otherwise locked labels are
blanked.

Every attempt and query record carries its `null_replicate`, null runs default to `runs/null-<k>/`, and a run
refuses to append to a log holding records of a different label set.

For each replicate:

1. generate null labels separately for the fitting, validation, and locked historical-test partitions using the
   same frozen procedure;
2. let the agent optimize only the null validation score;
3. select the final candidate under the ordinary stopping rule; and
4. score that candidate once on the locked null test (`tcri score-final --null-replicate <k>`).

The protocol defines a false claim using locked-test performance, not improvement on the score the agent has
repeatedly queried. Report the count, denominator, and an exact binomial interval. The result is conditional on
the agent, prompt, model version, null generator, query budget, and decision rule.

### Temporal-Leakage Positive Test

Add one predictor explicitly dated after the 24-hour outcome window. The temporal-validity check should reject
the pipeline before model fitting. This is a positive test of the check, not evidence about agent performance.

### Seeded Pipeline Defects

This is fault seeding, not mutation testing (Jia & Harman 2011): one hand-written defect per check shows that
each check can fire, not how adequate the set of checks is.
Seed one defect for each check:

* replace a best-track intensity field with an operational a-deck field without updating provenance metadata,
  caught by the provenance check, which requires every label field to be reproducible from its declared
  best-track source (it detects an overwrite after the join, not a substitution in the best-track table itself);
* supply a wind-speed field in meters per second where knots are declared, caught by the units check, which
  requires tropical-storm and hurricane winds to fall in their knot ranges;
* calculate an intensity-change field over the wrong interval, caught by the interval check, which requires
  exactly 24 h between initialization and outcome, the change to equal the difference of the two winds, and the
  scored label to equal the change thresholded at 30 kt (a second seeded defect computes the label with `>`);
* shift predictor timestamps by one six-hour step, caught by the time-alignment check, which requires the SHIPS
  record's header and its `LAT`/`LON` rows at hours 0 and -6 to match best track at their stated times (seeded
  twice: a whole record joined to the wrong time, and -6 h values parsed onto the hour-0 slot); and
* duplicate one physical cyclone under two identifiers across an intentionally malformed split fixture, caught
  by the partition-integrity check, which rejects distinct physical identifiers sharing a best-track fix.

The checks run in `Evaluator.prepare`: those that read no outcome value on every partition, the rest on
partitions the evaluator may read. The fixture and defects are in `tests/test_seeded_defects.py`.
On the 2026 path the outcome-free checks run when `tcri build-realtime` builds the tables, with alignment taken
from the real-time `TLAT`/`TLON` rows at a wider tolerance, and label provenance and identity run on every locked
read (`reports/realtime-path.md`).
Each result is pass or fail. Run the checks on the unmodified fixture and report any unexpected alert. Detection
and false-alarm rates require multiple independent defects and clean fixtures and are not claimed here.

### Split Demonstration

The core study uses chronological partitions only. A separate descriptive demonstration within the 1982-2015
fitting period compares a fixed model under:

* random case splitting, which intentionally allows adjacent cases from one cyclone on both sides;
* random splitting grouped by physical cyclone; and
* blocked splitting by season.

Only the latter two enforce physical-cyclone grouping. This demonstration uses no agent runs and does not choose
the core partition rule after seeing results.

## Developmental And Real-Time Provenance

The developmental and prospective inputs differ in ways the study cannot remove:

* developmental fields are centered on final best track and draw on historical analyses;
* real-time fields use the operational storm state and forecast track; and
* working b-deck outcomes can change during post-season reanalysis.

The prospective result therefore cannot by itself identify adaptive validation overfitting.

For 2026 cases available both before and after protocol publication, retain the operational `lsdiag` file. When
a 2026 developmental record becomes available, match cases and compare only fields with the same documented
definition and time index. Report field-level differences, missingness, and the change in model probability.
Do not promise a spring 2027 developmental comparison unless the file has actually been released.

Score prospective outcomes first against the frozen working b-deck capture and later against final best track.
Report which labels changed and how score differences moved.

## Prospective Procedure

Freeze and time-stamp the protocol before the first eligible prospective initialization. The frozen artifact
contains the predictor allowlist, data partitions and hashes, case rules, scoring code, null procedure, decision
rules, physical-cyclone mapping, agent configuration, environment lockfile, and iteration budget.

The last eligible initialization is 29 November 2026 at 18 UTC, allowing its 24-hour outcome to occur by 30
November at 18 UTC. Do not score the prospective test before 2 December, and only then after confirming that all
expected b-deck and guidance records have been captured. The exact dates are frozen in the protocol.

The prospective analysis reports counts and uncertainty without claiming that one season establishes forecast
skill or a general validation-to-test relationship. Its main value is demonstrating the real-time data path and
quantifying working-versus-final-label changes.

### 2026 Season Handling

Decided 2026-10-14. The protocol is not yet frozen, so the post-freeze window covers at most the last weeks of the
season, after most eastern-Pacific activity has ended. The Atlantic season has also been quiet: the real-time
capture through 14 October holds 9 numbered Atlantic systems against a 1982-2015 fitting-period median of 13
eligible cyclones per season, while the eastern Pacific, with 21 numbered systems against a median of 17, has
not been. The post-freeze sample is therefore expected to hold few rapid-intensification events whatever the
activity level.

Two analyses are reported, and they are never merged or relabeled:

1. **Prospective test.** Unchanged in definition: eligible cases initialized after the protocol freeze, scored
   once no earlier than 2 December. A skill claim requires all of: at least 10 rapid-intensification events, at
   least a minimum number of physical cyclones, and a cyclone-cluster interval on the paired Brier difference that
   excludes zero. Otherwise the report gives counts, data-path checks, and working-versus-final label changes only.
   The 10-event floor is a declared reporting convention, not a statistical threshold; rare-event skill typically
   needs a few hundred forecast pairs (Bradley et al. 2008). Before the freeze, both floors are justified by a
   simulation that subsamples fitting-period seasons to k events and reports the expected interval half-width
   against k, and the cyclone floor is set from it (Cameron et al. 2008).
2. **Full-season 2026 secondary.** Every eligible 2026 case, scored once, through the same real-time data path,
   by the same frozen final candidates. It is labeled out-of-sample and **not prospective**, because its storms
   predate the freeze and the investigators followed the season as it happened. It provides a larger sample,
   expected to be dominated by the eastern Pacific, and is reported by basin with event counts.

For both, no 2026 score of any kind is computed before the freeze, and both are scored in the same single session
after 2 December. The fitting-period base-rate reference is applied unchanged; a season whose event frequency
differs from the fitting period moves the reference's score too, so results are read as paired differences
against that reference on identical cases, never as raw Brier scores compared across seasons.

## Data Capture And Provenance

A scheduled workflow captures `lsdiag`, `stext`, public a-decks, and working b-decks at least weekly and once more
after the final eligible outcome. It runs on the repository's default branch and has a monitored failure alert.

For every retrieval, retain:

* the exact payload bytes in a dated, versioned archive;
* source URL and UTC retrieval time;
* HTTP metadata when available;
* byte count and SHA-256 checksum; and
* an append-only manifest entry.

A checksum commit is an index and integrity check, not proof that the bytes came from NHC. Scientific
verification requires access to the retained payload and retrieval metadata. At least two storage locations are
maintained, and a restoration check is recorded after each dated archive is created.

## Compute And Feasibility

The parsed science data fit comfortably on a workstation and model fitting should require CPU seconds to
minutes. Agent sessions, not numerical computation, dominate wall time.

Batched prediction, one cyclone-separated batch per predict step, adds about 17 s per evaluator query under process
isolation, measured on 2026-10-15 across the 70 validation batches.
Every reported query runs in the runner container instead, where each batch is one container start.
Measured once on 2026-10-15 with the frozen baseline on validation, six predict workers, under colima: 22 s of
evaluator wall time in the container against 18 s in process, so the container adds about 4 s per query to the
batched cost, under 10 minutes over a 150-query arm.
A larger model is copied into every batch's container, so this figure does not bound a large ensemble.

Provisional agent-iteration budget:

* primary variation arm: 10 runs × 150 iterations = 1,500;
* constrained nulls: 20 runs × 150 iterations = 3,000;
* temporal-leakage positive test: at most 150 iterations, although a correct check should stop before fitting;
* five seeded defects: at most 20 iterations each = 100; and
* scripted non-agent search: 150 evaluator queries without agent sessions.

The maximum agent total is 4,750 iterations. Locked-test scoring adds no agent iterations. Before committing to
the full experiment, run one end-to-end pilot and replace these estimates with measured tokens, elapsed time,
failure rate, and provider limits. If the budget must be reduced, preserve the primary repeats and locked test;
reduce the number of null replicates while reporting the resulting wider interval.

## Decisions Of 2026-10-15

Dates in this plan are UTC; these decisions were made on the evening of 14 October 2026, US Eastern time.
Made by Annie Britton, study lead and domain reviewer, before any locked outcome was viewed. Values that code reads
are frozen in `src/tcri/config.py`; the basis for each method is in
[`reports/methods-basis.md`](reports/methods-basis.md).

| Topic | Decision |
| --- | --- |
| Land tolerance | Keep Kaplan & DeMaria (2003)'s one hour, against Natural Earth 1:10m land including small islands. A typical-speed pass over a small island excludes the case; this is accepted. |
| Reliability bins | Edges 0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0. |
| Sequential hand-offs | Cesar (`AL031996`) and Douglas (`EP071996`) are one physical cyclone, merged by review. Alma (`EP012008`) and Arthur (`AL012008`) stay separate, Arthur being a new genesis from Alma's remnant. |
| Subtropical stages | Excluded at initialization. The population mismatch with SHIPS-RII is reported on the matched subset. |
| Central Pacific | `CP`-identifier initializations stay excluded as a scope decision; `EP`-identifier cases west of 140°W stay in. |
| Modern-era subset | Fit on 2001-2015, the seasons after CIRA's developmental predictors switch from CFSR to operational GFS analyses. |
| Eastern-Pacific 2023 vintage | The primary analysis keeps every locked-test case; a pre-declared sensitivity repeats it without the eastern-Pacific 2023 cases that differ from the retrieved HURDAT2 revision. |
| Interval method | Cyclone-cluster bootstrap, 10,000 resamples, 95 percent percentile interval, fixed seed. |
| Basin weighting | Pooled scores weight every case equally, as the agent's score does; Atlantic and eastern Pacific are always also reported separately. |
| False claim (null runs) | The final candidate's paired Brier difference against the frozen null base-rate reference on the locked null test has a cyclone-cluster 95 percent interval excluding zero in the favorable direction. |
| Stopping rule | Every run, agent, null, or scripted: at most 150 rounds, ending early after 50 consecutive rounds without a Ladder improvement; also ending after three consecutive provider failures, logged. The selected candidate is the last Ladder improvement. The scripted arm uses the same rule, so arms differ only in how they search. |
| Budget fallback | If the budget cannot be met, cut null replicates from 20 toward 10 first and report the wider binomial interval; primary runs keep their full rule. |
| Prospective floors | Set by the subsampling simulation so the expected cyclone-cluster interval half-width on the paired Brier difference is at most 0.01; the 10-event floor stays as a declared convention. |
| Same-basin review pairs and deduplication | Reviewed pair by pair from a review packet; decisions recorded in [`reports/identity-inspection.md`](reports/identity-inspection.md). |
| Freeze date | Target 1 November 2026. |

## Protocol-Freeze Gates

Do not begin the prospective test until all of the following are complete:

* a tropical-cyclone scientist approves the predictor allowlist and case rules;
* the CIRA developmental files and HURDAT2 files are downloaded, hashed, parsed, and joined;
* SHIPS-RII `stext` probability coverage and exact matching are measured for 2016–2023;
* current public a-decks and working b-decks are added to the local versioned capture;
* the initial-over-water and major-land-crossing rules name the exact fields, thresholds, and land mask;
* developmental-file identity and duplication are inspected;
* ambiguous cyclone mappings are adjudicated;
* the null generator and false-claim rule are frozen;
* the primary estimand, probability-bin edges, and the prospective event and cyclone floors are frozen, the floors
  justified by the subsampling simulation;
* the exact agent, model, prompt, environment, score-release rule, resource limits, and failure policy are recorded;
* one full loop has measured practical cost;
* the locked historical-test access control is verified;
* the capture workflow has completed several successful runs and one restoration test; and
* the complete protocol artifact is frozen and time-stamped in a controlled repository.

If a gate is not met, delay the prospective start. Do not backdate the test boundary or use storms that occurred
before the protocol was complete.

## Schedule

* **3 August:** initial 2026 `lsdiag` and `stext` capture completed.
* **Early August:** correct documentation; download and hash developmental predictors and HURDAT2; add a-deck and
  b-deck versioning to the recurring capture.
* **August:** audit predictor timing, matched SHIPS-RII `stext` coverage, case identity, and case selection with a
  tropical-cyclone collaborator.
* **August:** implement the evaluator, access controls, candidate interface, scripted-search comparator, and
  historical controls.
* **August:** run one complete pilot and revise the compute budget.
* **Before prospective start:** publish the protocol only after every freeze gate passes. Target freeze: 1 November
  2026.
* **After publication through 29 November 18 UTC:** collect eligible prospective cases without inspecting their
  aggregate result.
* **No earlier than 2 December:** verify data completeness and score the prospective test once against the frozen
  working b-deck capture.
* **7-11 December:** present results available by the meeting, with sample-size and provenance limits attached.
* **After final best track is released:** repeat the label analysis and report any changed conclusions.

## Expected Outputs

The historical analysis reports:

* validation and locked-test scores for each repeated agent run;
* the same comparison for the scripted non-agent search;
* cyclone-clustered and season-level uncertainty;
* null false-claim counts with exact binomial intervals;
* pass/fail results for the temporal-leakage and seeded-defect checks;
* the descriptive split comparison;
* observed evaluator defects and agent failure modes; and
* results by data era to expose structured missingness and changing upstream analyses.

The prospective analysis reports:

* eligible cyclone, case, and event counts;
* Brier score and paired reference differences with appropriately qualified intervals;
* SHIPS-RII 30 kt/24 h probability results only on the matched `stext` subset;
* developmental/real-time field comparisons when comparable developmental data become available; and
* score changes after final best-track revision.

Every conclusion is scoped to the tested task, agent, model version, prompt, data, and query budget.
