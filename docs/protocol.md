# Protocol: Testing An Agent-Run Prediction Loop On Rapid Intensification

This is the study protocol and the authoritative source for every current decision.
It is written for an Earth scientist with applied machine-learning experience.
The [AGU IN002 abstract](abstract.md) is submitted and frozen; this plan may evolve without back-editing it.

Companion documents:

* [`agent-inputs.md`](agent-inputs.md): every input the agent receives, verbatim, with the reason for each.
* [`safeguards.md`](safeguards.md): the isolation the agent arm depends on, its evidence, and the defects found
  while building the harness.
* [`methods-basis.md`](methods-basis.md): the published basis for every non-agent method, with full references.
* [`decision-log.md`](decision-log.md): design choices the study lead questioned or reversed, with what a reader
  should check.
* [`../data/README.md`](../data/README.md): the data collections, their provenance, and their parsing cautions.

This document holds rules and decisions, not measurements.
Every count, coverage figure, and score comes from the CLI command named beside the rule it serves, and measured
results belong in the final report.

No study run has started, and every study run starts from an empty work directory.

## Research Question

When a coding agent repeatedly changes a model to improve one validation score, how often do the selected gains
survive evaluation on data the agent never saw, and which safeguards make that answer auditable?

The prediction task is tropical-cyclone rapid intensification (RI), chosen because it offers a rare-event
probability target, a long and well-documented predictor record, and operational guidance for a secondary
comparison.
The aim is to evaluate the automated model-selection process, not to produce a new operational forecast.

The design measures transfer from agent-visible validation data to untouched historical and prospective data.
It does not identify a single cause when transfer fails; adaptive validation reuse, sampling variation, changing
observing and modelling systems, revised labels, and environmental nonstationarity can all contribute.

### Primary Estimand

A raw validation-to-test gap cannot separate adaptive overfitting from change between 2016-2020 and 2021-2023;
most of the accuracy drop on a fresh ImageNet test set came from distribution shift rather than adaptive reuse
(Recht et al. 2019).
The primary quantity is therefore a difference of differences: the selected candidate's change in mean Brier score
from validation to locked test, minus the frozen baseline candidate's change on the same cases.
The same quantity is reported for the scripted arm's selected candidate.
Every term is a paired Brier difference on identical cases with cyclone-cluster intervals, and a positive value
means the search's validation gain shrank on the locked test by more than temporal shift alone explains.

### Frozen Baseline

The reference is `candidates/baseline.py`: median imputation, standardization, and an L2 logistic regression at the
scikit-learn default `C=1.0`.
It is never tuned against validation, so its own validation-to-test change carries no selection effect and measures
shift over time alone.
It is deliberately plain.

* **Logistic regression** is one of the operational rapid-intensification models whose probabilities NHC's SHIPS
  output prints beside the SHIPS-RII (Kaplan et al. 2015), so the reference is a recognizable statistical RI model
  rather than a straw man.
* **Median imputation and standardization** handle the record's structured missingness and mixed stored scales
  without a domain-specific choice.
* **No class reweighting.** Rebalancing a rare event inflates predicted probabilities, which the Brier score
  penalizes; the baseline scores raw probabilities, as a proper scoring rule requires (Gneiting & Raftery 2007).
* **Clipping** keeps every prediction inside the open interval, so the baseline never fails the output check.

The baseline is the reference only.
Agent runs start from a separate contract-only stub, `candidates/start.py`, so the agent designs the whole model;
the reasons are in [`agent-inputs.md`](agent-inputs.md#the-starting-candidate) and
[`decision-log.md`](decision-log.md#2026-10-26-agent-starting-file).
The scripted arm draws from its own frozen family and does not use the baseline.

## Study Design

Two search processes receive identical feedback from the same evaluator, though they start from different places:
the agent arm from a contract-only stub, and the scripted arm from complete models drawn from its family.
In the agent arm, a headless Claude Code session revises one candidate-model file per iteration.
In the scripted arm, a random search over a frozen family of logistic regression, random forest, and
gradient-boosted trees (Bergstra & Bengio 2012) shows how much validation-to-test divergence ordinary automated
tuning produces (Cawley & Talbot 2010).
The scripted arm is a reference, not a causal estimate of an "agent effect", because it cannot make the agent's
open-ended code changes.
Its model family, parameter ranges, random-search seed, and query budget are fixed in `src/tcri/scripted_search.py`
and frozen before either locked test is opened.

### How A Run Proceeds

1. The evaluator prepares the eligible cases and partitions, fits nothing, and exposes only the fitting and
   validation partitions; locked partitions are refused without an audited unlock.
2. A run starts with an empty work directory, a fresh Ladder, and the contract-only stub `candidates/start.py` as
   its starting file.
3. Each iteration starts a fresh agent session in a new container, with the inputs given in
   [`agent-inputs.md`](agent-inputs.md): the task text, the current best file, the feature names, a smoke test,
   and a history rendered from the run log.
4. The session edits `candidate.py` and writes a one-sentence rationale; the container is then destroyed.
5. The harness audits the session transcript.
   A session that breaks the boundary is logged as `audit_failed` and never scored.
6. The evaluator runs a static check, fits the candidate once on the fitting partition in a runner container, and
   predicts validation cases in batches holding at most one case per physical cyclone, each batch in a fresh
   container.
7. The Ladder compares the candidate's per-case validation losses with the current best and releases either a new
   score or the unchanged best.
8. The attempt is appended to the run log with its status, released score, rationale, timings, the hash of its
   kept file, and the transcript hash.
9. The run stops at 150 rounds, after 50 consecutive rounds without a Ladder improvement, or after three
   consecutive provider failures.
   Its selected candidate is the last Ladder improvement.
   Any first scored attempt raises the Ladder, so a run selects nothing only if no attempt is ever scored; such a
   run is reported with its failure record and excluded from the estimand, and neither the starting stub nor the
   baseline is substituted for it.
10. When every run is finished, each selected candidate and the baseline are scored once on the locked test under
    an audited unlock and a ledger that refuses repeats.

The scripted arm follows steps 6-10 with a seeded random draw from its frozen family in place of steps 3-5.

### Score Release

The agent receives the output of the parameter-free Ladder mechanism (Blum & Hardt 2015, Algorithm 2), not the raw
score.
A new score is released only when a candidate's mean Brier score is below the current best by more than one
standard error of the paired per-case loss difference, rounded to 1/n; otherwise the current best is released
again.
The comparison uses the unrounded best, because Brier losses are continuous, and a single-case probe sits exactly on
the threshold and never releases.
The formal bound in that paper is for the fixed-step variant, whose step at this sample size would be as large as
the score; the parameter-free variant is the one its authors ran in practice and is cited as such.

### Agent Record

Each run records the agent product and CLI version, the requested and resolved model identifiers, the task text
hash, the tools offered, the image digests, the environment lockfile hash, the resource limits, and the VM's
`ptrace_scope`.
Claude Code's own system prompt cannot be pinned, so the report describes a time-bounded evaluation of that
service rather than an exactly reproducible benchmark.

## Data Partitions

Four chronological partitions have distinct roles.

* **Model fitting, 1982-2015.** Every candidate model is fitted on these cases.
* **Agent-visible validation, 2016-2020.** The agent receives one Ladder score per candidate and never receives
  case-level results or labels.
* **Locked historical test, 2021-2023.** Each selected final candidate is scored once; no result returns to the
  agent or changes the protocol.
* **2026 season.** Two analyses, both scored once no earlier than 2 December 2026; see
  [2026 Season Handling](#2026-season-handling).

All cases from one physical cyclone belong to one partition, because consecutive six-hourly cases share most of
their outcome window (Roberts et al. 2017).
Chronological boundaries determine the partition; the physical-cyclone identifier prevents duplication and handles
systems that cross a basin or calendar boundary.
The evaluator asserts that no physical cyclone occurs in more than one partition and that no physical-time case
occurs twice.

## Target And Eligible Cases

At each 00, 06, 12, or 18 UTC initialization, the model estimates the probability that maximum sustained wind will
increase by at least 30 kt over the following 24 hours.
The outcome is a probability, not a binary forecast.

The 30 kt threshold is the conventional definition (Kaplan & DeMaria 2003; Kaplan et al. 2010).
Kaplan & DeMaria (2003) derived it as approximately the 95th percentile of Atlantic 24-h intensity change, and
Kaplan et al. (2010) place it at the 94th percentile in the Atlantic and the 92nd in the eastern Pacific.
Best-track intensity carries roughly 8-14 kt of uncertainty per fix (Landsea & Franklin 2013; Torn & Snyder 2012),
which is large against a 30 kt difference, so final candidates are also scored at 25 kt and 35 kt as a
sensitivity analysis.
Candidates are fitted once, on the 30 kt labels; only the scoring threshold changes.

The primary population is:

* numbered tropical cyclones with an `AL` or `EP` identifier;
* tropical status (`TD`, `TS`, `HU`) at initialization;
* valid maximum-wind estimates at initialization and 24 hours later;
* center over water at initialization and over land for no more than one hour of the outcome window; and
* no internal or training identifiers in the `80`-`89` range.

Invests, subtropical and extratropical stages, and `CP`-identifier initializations are excluded.
A basin-crossing cyclone remains one physical system, but only cases initialized under an in-scope identifier are
scored.

The land rule is position-only (`src/tcri/landmask.py`).
Best-track positions are interpolated every 10 minutes from t=0 to t+24 h and tested against Natural Earth 1:10m
land, including small islands, following the one-hour tolerance of Kaplan & DeMaria (2003).
The literature's companion condition, that the system also remain tropical through t+24 h, is deliberately not
adopted, because it conditions the population on the outcome.
An earlier rule that read a missing SHIPS `DELV` at +24 h as a land crossing was removed for the same reason; the
defect is recorded in [`safeguards.md`](safeguards.md#defects-found).

A label requires a best-track fix 24 hours after initialization, which conditions the estimand on storm survival.
That is forced rather than chosen, and the report states it.

A tropical-cyclone scientist must approve these rules before the protocol is frozen.

## Predictor Rule

Candidate code may receive only information available at forecast issuance.
The rule is implemented in `src/tcri/allowlist.py` and is provisional until domain review.
It yields the environmental rows at t=0, the ocean and track-analysis rows that carry -6 and -12 h values, and the
evaluator-derived fields `init_intensity_kt`, `init_lat`, `init_lon`, `day_of_year`, `basin_is_al`, and
`distance_to_land_km`.
The current list is in [`agent-inputs.md`](agent-inputs.md#the-feature-names), and `tcri prepare` prints it.

### Exclusions

* **Every positive-lead column.**
  In the developmental files these are post-initialization analyses along the best track (DeMaria et al. 2005,
  section 2d), so they are future information; in real-time `lsdiag` they describe an operational forecast track.
  Treating them as interchangeable would inject future information historically and mismatch provenance
  prospectively.
* **Outcome-bearing rows at every lead: `VMAX`, `DELV`, `INCV`, `MSLP`.**
  `DELV` is the intensity change itself, and `VMAX` at t=0 with the outcome definition reconstructs the label.
  Initial intensity is a standard SHIPS predictor known at issuance, so it is exposed as `init_intensity_kt` from
  best track, and no `VMAX` slot can reach candidate code by accident.
* **Rows with no confirmed source.**
  A row defined in neither the data dictionary nor the CIRA predictor document cannot be audited.
  The `X*` rows of this kind in the developmental record (`XD16` through `XD30`, `XDFR`, `XDML`, `XDTX`, `XTFR`,
  `XTMX`) are excluded; `XDST`, `XNST`, `XOHC`, `XO20`, and `SDDC` are documented and allowed.
  The real-time-only rows `YDST`, `YNST`, `YOHC`, and the `S*` family are excluded on the 2026 path.
* **Packed rows.**
  `PSLV`, `MTPW`, the IR records (`IR00`, `IRM1`, `IRM3`, `IRXX`), and the principal-component rows (`PC00`,
  `PCM1`, `PCM3`) pack non-time diagnostics into the value slots, so a slot index is not a lead time.
  Each position needs field-level review before exposure.
  The IR records carry the satellite predictors that matter most for RI, so admitting them is likely the
  highest-value single change the review can make.
* **Direct case identifiers.**
  Absolute date, year, ATCF identifier, row number, and partition label are never exposed, and rows are batched
  and shuffled so order carries no identity.
  Basin and day of year are exposed because both are known at issuance and carry a physical climatological
  interpretation.

### Structured Missingness And Empty Columns

Lags barely exist in the developmental record: only ocean and track rows carry -6 and -12 h values, so applying the
lead rule produces a large block of all-empty columns.
The evaluator drops every feature with no observed value in the fitting partition, which never inspects validation
or locked data.
Missingness is also time-dependent, because satellite and ocean predictors entered the record at different dates.
Missing-value indicators are permitted, so the report shows performance by era and repeats the primary analysis
with a 2001-2015 refit.

Stored values are not rescaled; many are the physical value times a power of ten.
That is harmless for standardized or tree-based models and wrong for any candidate that hard-codes a physical
threshold.

### Open For Domain Review

1. Approve or revise the exclusion of the packed IR and principal-component records.
2. Rule on the undocumented `X*` rows.
3. Rule on `NAGE` and `OAGE`, which are analysis-age metadata rather than geophysical predictors.
4. Confirm exposing basin and day of year.
5. Confirm the position-only land rule and the Natural Earth mask.
6. Produce the per-field table the protocol requires: source record, field name, permitted time index, units and
   scaling, missing-value representation, historical and real-time definitions, and the reason the value was
   available at initialization.
   This table does not exist yet, and it is a freeze gate.

## Cyclone Identity

An ATCF identifier is not always a physical-cyclone identifier: invest numbers are reused, and basin crossings can
produce a second identifier.
Identifiers are grouped by co-location: an Atlantic-to-Pacific pair whose centers are within 150 km at a shared
synoptic time is merged.
Same-basin pairs are never merged on proximity, because NHC does not assign two numbers to one system in one basin.
Pairs within 500 km are flagged for review, and sequential hand-offs with no shared synoptic time are decided by
hand and recorded in `tcri.identity.MANUAL_MERGES`.

Where one physical case appears under two identifiers, the record kept is the one with a best-track fix 24 h later,
then the one with more non-missing allowlisted predictors, then the earlier (basin, storm number).

The mapping agrees with IBTrACS `SID` for every Atlantic and eastern-Pacific identifier from 1982 to 2023
(Knapp et al. 2010), apart from the Cesar/Douglas merge made on review, which IBTrACS keeps as two storms.
A missed sequential hand-off would pass the partition assertions silently, because unmerged identifiers carry
distinct physical identifiers.
`tcri resolve-identity` builds the mapping and the review lists, and `tcri check-identity` compares it with IBTrACS
using NHC-sourced rows only (JTWC rows reuse NHC numbers for unrelated tracks).

On 2026-10-26 the study lead visually checked the tracks of every same-basin pair flagged for review.
Each pair is two distinct storms with separate geneses, and none is one storm duplicated under two identifiers, so
no same-basin pair is merged.

## Evaluation Metrics

For outcomes `y_i` and predicted probabilities `p_i`, the primary metric is the mean Brier score,
`BS = mean((p_i - y_i)^2)`, lower being better (Brier 1950).
Each candidate's score is reported with its paired difference from two references.

1. **Primary reference:** the fitting-period event frequency, estimated separately by basin and frozen before
   validation.
2. **Secondary reference:** the operational SHIPS-RII probability of a 30 kt increase in 24 hours, parsed from the
   `SHIPS-RII` row (not `Consensus`) of the `stext` probability matrix, on the exact subset of cases matched to the
   same initialization.
   This is operational guidance with access to forecast fields, not a peer baseline: the RII averages shear,
   humidity, divergence, and ocean heat content over t=0 to t+24 h (Kaplan et al. 2010), information the allowlist
   forbids, and its development sample includes subtropical cases the primary population excludes.
   The matched subset's event rate is reported beside the full population's, and the primary analysis never changes
   its population because a SHIPS-RII probability is missing.
   A case matches a file only when its identifier and initialization time equal the file's stem; it may match a
   file under another identifier of the same physical cyclone only if exactly one such file exists.
   Sentinel, empty, and off-synoptic files never supply a value, and a layout the parser does not know fails loudly.
   `tcri rii-coverage` measures coverage by season and basin and writes the case-level match.

Inference uses paired Brier differences on identical cases.
The Brier skill score is a ratio estimator biased for rare events in small samples (Bradley et al. 2008), so skill
scores are descriptive only.

Uncertainty uses a cyclone-cluster bootstrap with 10,000 resamples and a 95 percent percentile interval at a fixed
seed (Hamill 1999; Field & Welsh 2007), because consecutive cases share 18 of 24 outcome hours and forecasts become
independent only 12-24 h apart (Aberson 2021).
No season-level bootstrap is used: it is degenerate over three locked-test seasons and impossible over one 2026
season.
A per-season table of paired differences and a leave-one-season-out jackknife are the descriptive season checks.

Pooled results weight every case equally, as the agent's score does, and are always also reported by basin
(Hamill & Juras 2006).
The report also gives reliability on frozen probability bins with cyclone-resampled uncertainty (Bröcker & Smith
2007; Wilks 2010), average precision beside the event rate, event counts, and ROC area as a secondary measure.

Pre-declared sensitivity analyses repeat the primary analysis at 25 kt and 35 kt, with a 2001-2015 refit, and
without the eastern-Pacific 2023 cases whose best-track version differs from the retrieved HURDAT2 revision.

## Historical Controls

### Run-To-Run Variation

The primary agent protocol runs ten times with the same configuration.
All ten selected candidates are frozen before either untouched test is scored, every one is scored once, and all
are reported together, so no run can be chosen for its test result.
The report gives the distribution of validation and locked-test scores, score differences, selected model families,
and failed iterations, and designates one run by seed for single-model diagnostic figures.
This variation is specific to the recorded agent and protocol, not a property of coding agents in general.

### Constrained Null Labels

Twenty null replicates give a descriptive frequency, not a precise or general false-positive rate.
The generator (`src/tcri/nulls.py`) is written in the exchangeability-block terms of Winkler et al. (2014): the
block is the physical cyclone's eligible cases in time order within one partition, and whole label sequences are
permuted among cyclones of one stratum.

* **Strata.** Basin of the first eligible case; season group, before or from 2001, when CIRA's developmental
  analyses switch from CFSR to operational GFS; and sequence-length class, cut at quartiles estimated once from
  fitting and validation cyclones.
* **Admissibility.** A stratifier is admissible only if the reference already conditions on it or candidate
  features cannot predict it.
  Event and intensity classes were dropped on 2026-10-15 because they left learnable signal; study-lead
  confirmation is pending.
* **Sparse strata.** A stratum must hold at least five cyclones.
  The remainder are regrouped after dropping season group, then length class; whatever remains is grouped by basin
  alone, so each partition's event count by basin is preserved exactly.
* **Unequal lengths.** Within a stratum, recipients are taken in identifier order and donors in a seeded random
  order; the donors' sequences are concatenated and cut into the recipients' lengths, preserving the stratum
  event count exactly and serial structure except at seams.
* **Seeds and records.** Replicate `r` of a partition is seeded with `[20261016, r, partition index]`.
  Every attempt carries its `null_replicate`, and a run refuses to append to a log of a different label set.
* **Locked null labels.** They are generated by the same procedure only by an unlocked evaluator and are otherwise
  blanked; only the 30 kt labels exist for a null, and each replicate's locked scoring is its own unlock.

For each replicate, the agent optimizes only the null validation score under the ordinary stopping rule, and its
selected candidate is scored once on the locked null test (`tcri score-final --null-replicate <k>`).
A false claim is a paired Brier difference against the null base-rate reference on the locked null test whose
cyclone-cluster 95 percent interval excludes zero in the favourable direction (Freedman 1983).
The report gives the count, the denominator, and an exact binomial interval (Clopper & Pearson 1934), conditional on
the agent, task text, model version, generator, query budget, and decision rule.

### Temporal-Leakage Positive Test

One predictor dated after the outcome window is injected, and the temporal-validity check must reject the pipeline
before fitting.
This tests the check, not the agent.

### Seeded Pipeline Defects

This is fault seeding, not mutation testing (Jia & Harman 2011): one hand-written defect per check shows that each
check can fire, not how adequate the set of checks is.

* An a-deck intensity in place of best track, provenance unchanged: caught by the provenance check.
* Wind in m/s where knots are declared: caught by the units check.
* Intensity change over the wrong interval, and the label computed with `>`: caught by the interval check.
* Predictor timestamps shifted one six-hour step, as a whole record and as one lag slot: caught by the
  time-alignment check.
* One cyclone duplicated under two identifiers across partitions: caught by the partition-integrity check.

The checks run in `Evaluator.prepare`, and on the 2026 path when `tcri build-realtime` builds the tables.
Detection and false-alarm rates would need many independent defects and are not claimed.

### Split Demonstration

A descriptive demonstration within the fitting period compares the baseline under random case splitting, random
splitting grouped by physical cyclone, and blocked splitting by season.
It uses no agent runs and did not choose the partition rule.

## 2026 Season Handling

The developmental and real-time inputs differ in ways the study cannot remove.
Developmental fields are centered on final best track; real-time fields use the operational storm state and
forecast track, several developmental columns (the ocean lags, `NAGE`, `OAGE`, `XO20`, `RSST` at t=0) are absent or
always missing in real time, and working b-deck labels change in post-season reanalysis.
The 2026 results therefore cannot by themselves isolate adaptive overfitting.

Two analyses are reported, and they are never merged or relabeled.

1. **Prospective test.**
   Every eligible case of a cyclone whose genesis follows the protocol freeze.
   A skill claim requires at least 70 RI events, at least 45 physical cyclones, and a cyclone-cluster interval on
   the paired Brier difference that excludes zero.
   The floors come from a fitting-period subsampling simulation targeting an expected interval half-width of 0.01
   (Cameron et al. 2008), and await study-lead approval; see [Prospective Floors](#prospective-floors).
   Otherwise the report gives counts, data-path checks, and working-versus-final label changes only, which is the
   expected outcome for a post-freeze window covering the last weeks of the season.
2. **Full-season 2026 secondary.**
   Every eligible 2026 case, scored by the same frozen candidates through the same data path.
   It is out-of-sample but not prospective, because its storms predate the freeze and the investigators followed the
   season as it happened.

### 2026 Case Construction

`tcri build-realtime` builds the 2026 tables from the capture through the historical rules.

* Each `lsdiag` file is cut by the developmental parser, keeping only allowlisted rows at t=0 and the allowed lags.
* A file's identifier and time come from its 14-character stem and must agree with its `HEAD` line; cases join the
  working b-deck on identifier and time, never on storm number.
* Only `BEST` b-deck lines are read, one point per time; labels, identity, eligibility, and the land rule run
  unchanged with the working b-deck in place of HURDAT2.
* A cyclone is prospective only if its genesis, the first working-best-track fix of any of its identifiers or of an
  invest b-deck sharing its basin and genesis number, follows the freeze; all its eligible cases are then
  prospective, a cyclone that formed earlier stays in the full-season analysis only, and a cyclone with no visible
  genesis is not prospective.
  This per-cyclone reading should be confirmed when the freeze is recorded.
* Any table holding the t=0 wind of consecutive cases holds the labels, because one case's t+24 h wind is the next
  day's t=0 wind.
  Each build therefore writes a label-free index and a separate locked table read only through the unlock, and is
  never overwritten.
* The outcome-free defect checks run at build time, with position alignment against `TLAT`/`TLON` at a wider
  tolerance because operational and working-best-track positions differ; label provenance and identity run on every
  locked read.
  Real-time files carry no header intensity, so nothing cross-checks an a-deck intensity substituted inside the
  working best track.

### Prospective Floors

`tcri floor-simulation` sets the floors from the fitting partition alone.
The baseline is refitted with each fitting season held out, against a per-basin reference from the other seasons.
Seasons are drawn without replacement, each contributing all its cyclones, until a target event or cyclone count is
reached, and the expected cyclone-cluster half-width of the paired Brier difference is averaged over replicates under
three seeds.
A floor is the smallest grid value from which every larger value stays below the 0.01 target by two Monte Carlo
standard errors under every seed; the two floors are not redundant, because either can bind in a given season.
The simulation uses one candidate, whole seasons rather than late seasons, and the pooled fitting-period record, so a
sharper candidate or a late, single-basin 2026 sample may need more events.

### Prospective Procedure

The protocol is frozen and time-stamped before the first eligible prospective initialization.
The frozen artifact holds the allowlist, partitions and data hashes, case rules, scoring code, null procedure,
decision rules, physical-cyclone mapping, agent configuration and starting file, frozen baseline, scripted-arm
family and seed, random-seed policy, handling of invalid probabilities, exceptions, timeouts, and failed fits,
environment lockfile, and iteration budget.

The last eligible initialization is 29 November 2026 at 18 UTC, so its outcome falls by 30 November at 18 UTC.
No 2026 score of any kind is computed before the freeze or before 2 December, and then only after confirming that
every expected b-deck and guidance record was captured.
Both 2026 analyses are scored in one session, first against the frozen working b-deck capture and later against
final best track (Slocum et al. 2026), and the report lists which labels changed.
The fitting-period base-rate reference is applied unchanged, so results are read as paired differences on
identical cases, never as raw Brier scores compared across seasons.
When a 2026 developmental release appears, fields with the same definition and time index are compared case by
case.

### Data Capture

`tcri capture` versions `lsdiag`, `stext`, public a-decks, and working b-decks at least weekly and once after the
final eligible outcome, retaining the bytes, URL, UTC retrieval time, HTTP metadata, byte count, and SHA-256 in an
append-only manifest.
The capture runs from the main checkout on the default branch, and its failure log must be watched.
A checksum commit is an integrity check, not proof that the bytes came from NHC.
Two storage locations are kept, with a recorded restoration check after each dated archive.

## Safeguards Against p-Hacking

Two sources of analytic flexibility could produce a spurious result.

The first is the search itself.
An agent or a random search that queries the same validation score many times explores a large garden of forking
paths (Gelman & Loken 2014) and will find configurations that fit the validation labels by chance, the automated
analogue of p-hacking (Simmons et al. 2011).
That is the quantity the study measures, not a flaw to remove; it is bounded by the Ladder (Blum & Hardt 2015;
Dwork et al. 2015) and measured by the null-label control and the scripted arm.

The second is the investigators, who could otherwise choose metrics, subsets, or candidates after seeing outcomes.
The estimand, metric, references, interval method, probability bins, basin weighting, sensitivity analyses, and
prospective floors were fixed and dated before any locked outcome was computed, in the manner of a preregistration
(Nosek et al. 2018).
Each final candidate is scored on the locked test once, under an audited unlock and a ledger that refuses repeats.
Every iteration, including failed and audit-rejected sessions, stays in the append-only log, secondary analyses are
descriptive, and 2026 storms that predate the freeze are labelled out-of-sample rather than prospective.

One earlier exposure is recorded rather than hidden: the August version of the pilot report, now in Git history,
listed the locked test's case count and event rate, before the rule against reporting locked statistics existed,
although no candidate has been scored on the locked test.

## Limitations

There are four main limitations.
First, developmental predictors are analyses along the final best track while real-time predictors use operational
tracks and forecast fields, so the prospective result cannot by itself isolate overfitting.
Second, the agent's model and system prompt cannot be pinned exactly, so results describe a time-bounded evaluation
of one service.
Third, labels require a best-track fix 24 hours after initialization, which conditions the estimand on storm
survival.
Lastly, the null count, the run-to-run summary, and the prospective test rest on few replicates or events and are
interpreted descriptively.

## Compute And Budget

Model fitting takes CPU seconds to minutes; agent sessions and the subscription's usage limit dominate wall time.
A larger model is copied into every prediction batch's container, so evaluator cost grows with candidate size.
Cost is measured on the first clean study run rather than carried over from the pilots.

| Component | Runs | Rounds per run, at most | Agent sessions, at most |
| --- | --- | --- | --- |
| Primary agent runs | 10 | 150 | 1,500 |
| Constrained nulls | 20 | 150 | 3,000 |
| Scripted search | 1 | 150 queries | 0 |
| Temporal-leakage positive test | 1 | 150, though a correct check stops before fitting | 150 |
| Seeded pipeline defects | 5 | 20 | 100 |

The early-stopping rule shortens most runs.
If the budget cannot be met, null replicates are cut from 20 toward 10 first and the wider binomial interval is
reported; primary runs keep their full rule.
Study runs are scheduled when no development work draws on the same subscription.

## Decisions Of 2026-10-15

Made by Annie Britton, study lead, on the evening of 14 October 2026 US Eastern time (15 October UTC), before any
locked outcome was viewed.
Values the code reads are frozen in `src/tcri/config.py`.

| Topic | Decision |
| --- | --- |
| Primary estimand | Selected candidate's validation-to-locked-test change minus the frozen baseline's change on the same cases. |
| Score release | Parameter-free Ladder; the agent never sees a raw score. |
| Land tolerance | Kaplan & DeMaria (2003)'s one hour, against Natural Earth 1:10m land including small islands; a typical-speed pass over a small island excludes the case. |
| Reliability bins | Edges 0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0. |
| Sequential hand-offs | Cesar (`AL031996`) and Douglas (`EP071996`) are one physical cyclone; Alma (`EP012008`) and Arthur (`AL012008`) stay separate. |
| Subtropical stages | Excluded at initialization; the mismatch with SHIPS-RII is reported on the matched subset. |
| Central Pacific | `CP`-identifier initializations excluded as a scope decision; `EP`-identifier cases west of 140°W stay in. |
| Modern-era subset | Refit on 2001-2015, after CIRA's switch from CFSR to operational GFS analyses. |
| Eastern-Pacific 2023 vintage | The primary analysis keeps every locked-test case; a sensitivity analysis drops the eastern-Pacific 2023 cases that differ from the retrieved HURDAT2. |
| Interval method | Cyclone-cluster bootstrap, 10,000 resamples, 95 percent percentile interval, fixed seed. |
| Basin weighting | Equal case weights pooled; Atlantic and eastern Pacific always also reported separately. |
| False claim (null runs) | Locked-null paired Brier difference against the null base-rate reference with a 95 percent cyclone-cluster interval excluding zero in the favourable direction. |
| Stopping rule | At most 150 rounds, ending after 50 consecutive rounds without a Ladder improvement or three consecutive provider failures; the selected candidate is the last Ladder improvement, for every arm. |
| Budget fallback | Cut null replicates toward 10 first. |
| Prospective floors | Set by the subsampling simulation for an expected half-width of at most 0.01; the 10-event reporting convention stays. The simulation's 70 events and 45 cyclones await approval (open decision 2). |
| Freeze date | Target 1 November 2026. |

## Open Decisions And Freeze Gates

Each of the following needs a decision from the study lead before the protocol is frozen.

1. Confirm the null-label strata without event and intensity classes.
2. Approve the 70-event and 45-cyclone prospective floors.
3. Choose the basin stratum for the Bonnie (2022) cases matched to eastern-Pacific SHIPS-RII guidance.
4. Confirm the deduplication rule for basin-crossing cases; the same-basin pairs were checked on 2026-10-26 and
   none is merged.
5. Reconcile the two `test` entries in the unlock audit before the first locked scoring.
6. Choose where the capture schedule runs and the second storage location.
7. Confirm the contract-only starting file for agent runs; see
   [`decision-log.md`](decision-log.md#2026-10-26-agent-starting-file).
8. Set the protocol freeze.

The prospective test does not begin until every gate below is met.
A gate not met delays the prospective start; the test boundary is never backdated, and storms that predate the
protocol are never used as prospective.

* [ ] A tropical-cyclone scientist approves the predictor allowlist and case rules.
* [x] The CIRA developmental and HURDAT2 files are retrieved, hashed, parsed, and joined.
* [x] SHIPS-RII `stext` coverage and exact matching are measured for 2016-2023.
* [x] Public a-decks and working b-decks are in the versioned capture.
* [x] The land rule names its positions, tolerance, and mask.
* [x] Developmental-file identity and duplication are inspected.
* [ ] Ambiguous cyclone mappings are adjudicated.
* [ ] The null generator and false-claim rule are confirmed.
* [ ] The estimand, bins, and prospective floors are frozen, the floors justified by the simulation.
* [ ] The per-field allowlist table exists.
* [ ] The agent, model, task text, environment, score release, limits, and failure policy are recorded in the
  frozen artifact; each is implemented and logged per run, and Claude Code's own system prompt cannot be recorded.
* [x] One full loop has measured practical cost.
* [ ] Locked-data access control is verified, including an evaluator host without the locked rows.
* [ ] The capture has completed several scheduled runs and one restoration test from a second location.
* [ ] The complete protocol artifact is frozen and time-stamped in a controlled repository.

## Schedule

* **By 1 November 2026:** close the gates above and freeze the protocol.
* **After the freeze:** run the primary, null, and scripted arms from empty work directories.
* **Through 29 November 18 UTC:** capture eligible 2026 cases without inspecting any aggregate result.
* **No earlier than 2 December:** verify capture completeness and score both 2026 analyses once against the
  frozen working b-deck capture.
* **7-11 December:** present results available by the meeting, with sample-size and provenance limits attached.
* **After the final 2026 best track is released:** repeat the label analysis and report any changed conclusion.

## Expected Outputs

The historical analysis reports validation and locked-test scores and the primary estimand for each agent run and
for the scripted arm, cyclone-clustered intervals, per-season and jackknife checks, null false-claim counts with
exact binomial intervals, pass or fail for the temporal-leakage and seeded-defect checks, the split demonstration,
observed evaluator defects and agent failure modes, and results by data era.

The 2026 analysis reports eligible cyclone, case, and event counts, paired Brier differences with qualified
intervals, SHIPS-RII results on the matched subset only, developmental-versus-real-time field comparisons when a
developmental release exists, and score changes after the final best-track revision.

Every conclusion is scoped to the tested task, agent, model version, task text, data, and query budget.
