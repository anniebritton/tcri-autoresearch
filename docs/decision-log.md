# Decision Log

This log records every protocol decision made by the study lead, including design choices the study lead
questioned, pushed back on, or reversed, so that reviewers and co-authors can see how each rule was reached, where it
was contested, and what they may want to check for themselves.
The protocol remains the authoritative statement of each current rule; an entry here explains how the rule came to
be and what it leaves open.

Each entry gives the date, its status, who raised the question, the question itself, the evidence consulted, the
decision, the alternatives that were rejected, the files that changed, and a heads-up for reviewers.
Entries are appended in date order and never rewritten; a later reversal gets its own entry that links back.
Like the other documents here, an entry holds rules and reasons rather than measured study results.

## 2026-10-26: Agent Starting File

**Status.** Drafted on 2026-10-26 and awaiting study-lead confirmation before the freeze (protocol open decision 7).

**Raised by.** Annie Britton, study lead.

**Question.**
Every agent run started from `candidates/baseline.py`, a plain L2 logistic regression that also serves as the frozen
reference in the primary estimand.
The study lead asked why the study starts there rather than letting the agent write a model from nothing, whether
that choice follows Karpathy's autoresearch, and what current (2025-2026) literature supports it, since an
agent-design choice cited only to older work would not be defensible.

**Evidence consulted.**
The full texts of the following were read, and the quotations relied on below were checked against the extracted
text:

* Systems that start from a near-empty stub or without a human model:
  - Aygün et al. (2026, *Nature*), ERA: in the COVID-19 prompt the harness loads the data and scores the output,
    and the function the model replaces is a placeholder returning the training mean (Supp. Table S10).
    That table prints the prompt with a published method's description injected, so it supports the form of a
    stub rather than an unguided search; other ERA tasks start differently, and the paper gives no reason for any
    starting point.
  - Lu et al. (2026, *Nature*), AI Scientist: offers both a template mode and a template-free mode, the latter
    built "to overcome the limitations of a fixed starting codebase."
  - Nam et al. (2025, NeurIPS), MLE-STAR: builds its first solution from retrieved models, reporting that LLMs
    left alone propose familiar models such as logistic regression "potentially because LLMs favor familiar
    patterns from their pre-training data."
  - Novikov et al. (2025, white paper), AlphaEvolve: the initial program "can be rudimentary."
* Systems that start from working code:
  - Karpathy (2026, repository): `train.py` is "Cherry-picked and simplified from nanochat," and the repository
    gives no reason for starting from working code.
  - He et al. (2026, accepted to EMNLP), the closest study to this one: forks autoresearch and starts each loop
    from a working pipeline.
  - Borthwick et al. (2026, preprint), RoboPhD: holds one seed constant across methods so they can be compared.
* Evidence on the effect of the starting point, all from preprints:
  - Cheng et al. (2025): weak starts "waste iterations on trivial fixes," while strong starts "can limit the search
    to shallow micro-optimizations."
  - Lange et al. (2025): a search stayed "algorithmically close" to its initialization.
  - Brilliantov et al. (2026): starting iterations from a shared baseline workspace gave the smallest gap between
    the self-selected and the best available solution of any intervention they tried, at the cost of a lower
    ceiling.
    The authors offer a shared validation split as a possible mechanism, "as a hypothesis and not as a result,"
    and this study's evaluator already fixes one split for every candidate.

No paper compares a contract-only start with a working baseline and then measures how the selected gains hold up
on held-out data, so the choice cannot rest on evidence that one start is better.
It rests instead on what the study claims to measure.

**Decision drafted.**
Agent runs start from `candidates/start.py`, a stub that meets the `fit`/`predict` contract and predicts the
fitting-period event frequency for every case, in the form of ERA's COVID-19 placeholder.
The study measures a search that designs the model, so the agent writes the model rather than revising one the
investigators chose.
The logistic baseline stays unchanged as the frozen reference in the primary estimand and never reaches an agent
session, so the reference carries no selection effect regardless of where the agent starts.

**Alternatives rejected.**

* Keep the logistic baseline as the starting file, framing the study as a replication of Karpathy's loop.
  It is citable (Karpathy 2026; He et al. 2026), and it would make the agent arm more directly comparable with He et
  al., but it hands the agent a model family and preprocessing the investigators chose.
* Tune a stronger starting model using only grouped cross-validation on the fitting period.
  It avoids validation contamination, but it adds an investigator choice that would itself need review and still
  anchors the search.
* Start from an empty file.
  It fails the contract and would spend the first scored query on an error.

**Also corrected.**
The baseline's docstring said it was "the reference the scripted search perturbs."
That was never true: `src/tcri/scripted_search.py` draws from its own frozen family and does not read the baseline.
The docstring now describes the baseline's actual role.

**Review.**
An independent review of the draft found that the ERA precedent had been described as an unguided start, an
MLE-STAR quotation did not match the paper's wording, the Brilliantov result had been stated more firmly than its
authors state it, and the protocol did not say what a run with no scored attempt selects.
Each was corrected before this entry was recorded.

**Files changed.**
`candidates/start.py` (new), `candidates/baseline.py`, `src/tcri/agent_loop.py`, `docs/protocol.md`,
`docs/agent-inputs.md`, `docs/methods-basis.md`, `AGENTS.md`, `README.md`, and the tests in
`tests/test_agent_inputs.py`, `tests/test_sandbox.py`, and `tests/test_batched_prediction.py`.

**Heads-up for reviewers.**

* The choice is defensible but untested.
  A reviewer who prefers a working-code start can cite Karpathy (2026) and He et al. (2026), and no study settles
  the question either way.
* Brilliantov et al. is the only result that bears on the quantity this study measures, and it leans the other
  way: a shared working start gave the smallest selection gap.
  It is one underpowered preprint whose authors decline to draw strong conclusions, but a reviewer who favours a
  working start has it to cite.
* Starting from climatology leaves the most headroom, so early iterations are expected, though not shown, to
  collect mostly real gains before improvements start to depend on validation noise.
  If so, the 150-round budget and the 50-round patience rule matter more for the agent arm, which bears on any
  comparison with the scripted arm (which starts from complete models) and with He et al.
* A run selects nothing only if no attempt is ever scored, because any first scored attempt raises the Ladder.
  The protocol now excludes such a run from the estimand rather than substituting the stub or the baseline; under
  the old design the fallback was the baseline itself, which made that run's estimand zero by construction.
* MLE-STAR reports that LLMs default to logistic regression, so an agent starting from the stub may write something
  close to the frozen baseline.
  A selected candidate near the reference would make the primary estimand small by construction, which should be
  read as a property of the search rather than as evidence that no overfitting occurred.
* The stub predicts one pooled event frequency, whereas the primary reference is estimated separately by basin, so
  the stub is close to the reference but not identical to it.
* Of the sources above, only ERA, the AI Scientist, and MLE-STAR are peer-reviewed publications; He et al. is
  accepted but not yet published, and the remainder are preprints, a white paper, or a repository.

## 2026-10-27: Null-Label Grouping

**Status.** Decided by Annie Britton, study lead, on 27 October 2026, before any locked-partition outcome was read.
Recorded in the protocol under Decisions Of 2026-10-27; this closes protocol open decision 1.

**Raised by.** The freeze-decision review of 26 October 2026, which asked whether each open item required a decision
and whether its current form was more elaborate than the study required.

**Question.**
The null-label control repeats the full agent loop on outcome labels that have been reassigned between cyclones, so
that the reassigned labels are independent of the predictors apart from each basin's event frequency; a selected
model that then shows skill on the reassigned locked-test labels is a false claim.
Labels are reassigned only between cyclones in the same group (stratum).
Two grouping variables, a cyclone's event-count class and its initial-intensity class, had been removed on
15 October 2026 because the candidate predictors could partly predict them.
The question was whether to confirm that removal and whether the remaining grouping variables (basin, era before or
from 2001, and cyclone-length class) were all necessary.

**Evidence consulted.**
The evidence was computed from the fitting (1982-2015) and validation (2016-2020) partitions only.

* A fixed gradient-boosting classifier fitted to reassigned fitting-partition labels and evaluated on reassigned
  validation-partition labels, with twenty reassignments per grouping scheme, showed the same discrimination (area
  under the ROC curve at the no-skill value of 0.5) under basin alone, basin with era, and the full current scheme.
  Adding the event-count class raised the area under the curve well above 0.5, confirming the reason for its removal.
* The event frequency in the fitting partition differed only slightly between the two eras, and every validation and
  locked-test cyclone falls in the later era, so the era grouping affected the fitting partition alone.
* Because cyclones differ in length, nearly every cyclone received a label sequence assembled from parts of two or
  more donor cyclones under every scheme, so the cyclone-length grouping did not keep each cyclone's sequence intact,
  contrary to the statement in `src/tcri/nulls.py`.
* Winkler et al. (2014, NeuroImage 92, p. 386) state that exchangeable blocks "must be of the same size"; cyclones are
  not, so any choice of grouping meets that condition only approximately.

The measured values are kept outside the repository with the write-up material, in line with the rule that
documents here hold rules and reasons rather than measurements.

**Decision.**
Outcome labels are reassigned as contiguous, time-ordered sequences between cyclones of the same basin only.
Basin is required because the base-rate reference is estimated separately for each basin: exchanging labels between
basins would give each basin the other's event frequency, and a candidate could then outperform the reference by
predicting basin alone.
Event-count and initial-intensity classes remain excluded, and era and cyclone-length classes are removed.

**Alternatives rejected.**

* Keep the current grouping (basin, era, cyclone length): equally null in effect, but it rests on two justifications
  the data do not support.
* Basin with era: defensible, but era has no effect outside the fitting partition.

**Files changed.**
`src/tcri/nulls.py` (grouping, the length cut points and merge rule removed, docstring corrected),
`src/tcri/evaluator.py`, `tests/test_nulls.py`, `docs/protocol.md`, `docs/safeguards.md`, and
`docs/methods-basis.md`.

**Heads-up for reviewers.**

* Twenty reassignments estimate a false-claim rate coarsely: zero false claims in twenty is consistent with a rate of
  about one in six (exact 95 percent upper bound 0.17), which the report must state.
* Most reassigned cyclones receive label sequences joined from two donor cyclones, so serial structure is preserved
  only within each part; this applies to any grouping and should be stated as a property of the control.

## 2026-10-27: Prospective Floors

**Status.** Decided by Annie Britton, study lead, on 27 October 2026, before any 2026 outcome was read.
Recorded in the protocol under Decisions Of 2026-10-27; this closes protocol open decision 2.

**Question.**
The prospective test scores the frozen models on 2026 cyclones whose genesis follows the protocol freeze.
A claim of skill requires a sample large enough for the 95 percent cyclone-cluster interval on the paired Brier-score
difference to be informative, so the protocol sets two separate floors, both of which must be met: at least 70 RI
events (forecast cases, of which one cyclone can contribute several) and at least 45 cyclones (every eligible cyclone
in the sample, because the interval resamples whole cyclones).
The question was whether to approve these values, which the fitting-period subsampling simulation produced, and
which source to cite for the cyclone floor.

**Evidence consulted.**

* The simulation (`tcri floor-simulation`), rerun with its full settings on 26 October 2026, reproduced both floors.
* In the fitting and validation partitions, cyclones first observed between 1 and 29 November produced far fewer
  RI events in every season than the event floor requires, so the prospective test is expected to report counts
  and data-quality checks only, as the protocol already anticipates.
* Cameron, Gelbach & Miller (2008), the source previously cited, does not set a minimum number of clusters.
  Cameron & Miller (2015, J. Hum. Resour. 50, 317-372) state that "'few' may range from less than 20 to less than 50
  clusters in the balanced case"; 45 lies within that range.

**Decision.**
The floors of 70 RI events and 45 cyclones are approved.
The citation for the cyclone floor is Cameron & Miller (2015), and the protocol states that the value of 45 was
derived from the simulation rather than taken from that paper.

**Alternatives rejected.**

* Remove the floors and declare the prospective test descriptive: equally defensible in outcome, but it discards a
  rule that is already preregistered and documented.
* A looser interval target, which gives smaller floors (`tcri floor-simulation` reports the floors at each target):
  it would not change the expected 2026 outcome.

**Files changed.**
`docs/protocol.md`, `docs/methods-basis.md`, and the docstring of `src/tcri/floor_simulation.py`.

**Heads-up for reviewers.**

* The floors depend on the 0.01 interval target; a tighter target raises both floors and a looser one lowers them.
* The simulation draws whole fitting-period seasons, so a sample of late-season cyclones from one basin, as 2026 is
  likely to provide, may need more events than the floor for the same interval width.

## 2026-10-27: Unlock Audit Entries

**Status.** Decided by Annie Britton, study lead, on 27 October 2026; this closes protocol open decision 5.

**Question.**
Locked-partition data can be read only through an unlock, which appends a dated entry with a stated reason to the
unlock audit log (`~/.tcri/unlock-audit.jsonl`), and the first scoring on the locked test partition is refused until
the final-scoring ledger accounts for every entry.
Two entries dated 15 October 2026 recorded only the reason `test`.

**Evidence consulted.**
The study lead confirmed that both entries came from her own runs of an early version of
`tests/test_final_scoring.py`, which unlocked a synthetic evaluator operating on a generated case table without
redirecting the audit path.
Final-scoring outputs do not exist from that period, and the tests now redirect the audit path for every test.

**Decision.**
Both entries were reconciled on 27 October 2026 with `tcri reconcile-audit`, which appends an `audit_reconciled`
event with the stated reason to the final-scoring ledger and leaves the audit log unchanged.
The entries were not removed, because the audit log is append-only by design.

**Alternatives rejected.**

* Deleting the two entries: this would remove the record that the unlock occurred and break the rule that the audit
  log is append-only.

**Files changed.**
`docs/protocol.md` and `docs/safeguards.md`; the ledger outside the repository received two `audit_reconciled`
events.

**Heads-up for reviewers.**

* The reconciliation rests on the study lead's statement; the code supports it but cannot prove that a real locked
  partition was not read during those test runs.

## 2026-10-27: Agent Starting File Approved

**Status.** Decided by Annie Britton, study lead, on 27 October 2026; this closes protocol open decision 7 and
confirms the choice drafted in [2026-10-26: Agent Starting File](#2026-10-26-agent-starting-file).

**Decision.**
Every agent run starts from `candidates/start.py`, a file that meets the `fit`/`predict` contract and assigns every
forecast case the fitting-partition (1982-2015) RI event frequency, so that the agent specifies the entire model.
The frozen baseline (`candidates/baseline.py`) remains the reference in the primary estimand and is not provided to
the agent.
The study lead had approved this method in the discussion of 26 October 2026; this entry records the formal
confirmation.

**Possible follow-up.**
If time allows, or if the agent runs show unexpected behaviour (for instance, selected models that closely resemble
the frozen baseline), a second set of runs starting from the frozen baseline may be added to compare the two starting
points.
Such runs would be a dated, registered amendment made before any locked-partition scoring, and the minimal starting
file remains the primary configuration.

**Files changed.**
`docs/protocol.md`.

## 2026-10-27: Cyclones That Cross Basins

**Status.** Decided by Annie Britton, study lead, on 27 October 2026, before any locked-partition outcome was read.
This closes protocol open decisions 3 and 4.

**Question.**
When a tropical cyclone crosses Central America from the Atlantic into the eastern Pacific, NHC can issue a second
ATCF identifier, and the SHIPS developmental files then contain the cyclone in both the Atlantic and the
eastern-Pacific file for several days, so one initialization time appears twice.
Five cyclones are affected in the developmental record: Joan/Miriam (1988), Gert (1993), Otto (2016), Bonnie (2022),
and Julia (2022).
The evaluator kept one record per initialization by preferring, in order, the record with a best-track fix 24 hours
later, the record with more non-missing predictors, and the Atlantic record.
The retained record sets which basin's climatological reference the case is compared against, the value of the
`basin_is_al` predictor, the stratum in which the case is reported against SHIPS-RII, and in some cases the values of
the ocean predictors.
Decision 4 asked whether to keep that procedure; decision 3 asked which basin the Bonnie (2022) cases matched to
eastern-Pacific SHIPS-RII forecasts should be reported under.

**Evidence consulted.**

* Under the previous procedure, the Atlantic tie-break assigned all but one of Bonnie's eligible eastern-Pacific
  cases (locked test partition) to the Atlantic, and the predictor-count step assigned the remaining case to the
  eastern Pacific only because that record had one more non-missing predictor; Otto's eastern-Pacific cases on
  25 November 2016 (validation partition) were also assigned to the Atlantic.
  The affected cases are listed by `tcri prepare`, whose deduplication report counts the duplicated records.
* The IBTrACS version 4 technical documentation (NOAA NCEI; not peer reviewed) defines the `BASIN` field as the
  "Basin of the current storm position" (p. 15), states that "A storm is said to change basins only if it emerges over
  the opposite ocean" (p. 23), and warns that its basin files "should not be combined since some storms will be in
  both files" (p. 11).
* NHC's annual forecast verification reports verify each identifier separately, for instance in separate tables for
  `AL022022` and `EP042022` Bonnie (Cangialosi 2023, the report for the 2022 season, pp. 27 and 39) and for `AL162016` and `EP222016` Otto
  (Cangialosi 2017, the report for the 2016 season, pp. 29 and 41), so each forecast is counted in the basin of the identifier under which it was
  issued.
* For every eligible duplicated case, the IBTrACS per-fix basin, the identifier under which NHC issued advisories, and
  the side of the Central American divide on which the centre lay agree.
  The single disagreement found, Julia at 18 UTC on 9 October 2022, is an ineligible case with the centre over
  Nicaragua.
* The SHIPS, LGEM, and RI model papers that were read in full build separate Atlantic and eastern-Pacific samples
  from the SHIPS developmental database without describing how crossing cyclones are handled: DeMaria et al. (2005),
  DeMaria (2009), Kaplan et al. (2010, 2015), Rozoff et al. (2015), and Su et al. (2020); the CIRA SHIPS predictor-file
  documentation is also silent.
  Kaplan et al. (2010) do assign the 140-160 degrees W strip to the eastern Pacific by geography rather than by the
  operational centre.
* Two storm-level counter-examples exist: the HURDAT2 northeast and north-central Pacific format assigns a cyclone's
  basin by where it formed (Landsea 2022), and NHC's tropical cyclone reports for Bonnie and Julia (2022) compare
  official forecast errors with the climatology of the basin in which most of the storm's forecasts were issued.
* Sources that could not be read in full, because the publisher refused automated download, are not relied on:
  Kaplan & DeMaria (2003), Rozoff & Kossin (2011), Knapp et al. (2010), DeMaria & Kaplan (1999), and the DTOPS and RI
  consensus papers.
  The full list of sources reviewed is in [`references.md`](references.md).

**Decision.**
A duplicated record is resolved first by keeping the record with a best-track fix 24 hours later, and second by
keeping the record for the basin in which the cyclone centre lay at the initialization time, taken from the per-fix
IBTrACS `BASIN` field.
The five basin-change times are recorded in `tcri.identity.BASIN_CHANGES`, and a duplicated pair missing from that
table is refused rather than resolved by default.
Bonnie's eastern-Pacific cases are therefore eastern-Pacific cases for the climatological reference, `basin_is_al`,
and the SHIPS-RII comparison, which settles decision 3.
The change affects Bonnie's eligible eastern-Pacific cases in the locked test partition and Otto's eastern-Pacific
cases in the validation partition; Julia, Gert, and Joan/Miriam are unchanged.

**Alternatives rejected.**

* Keep the previous procedure: it assigned eastern-Pacific cases far west of Central America to the Atlantic, and
  its second step depended on the number of non-missing predictors.
* Assign each crossing cyclone a single basin for all its cases, by genesis basin (as HURDAT2 does) or by the
  majority of its forecasts (as NHC's tropical cyclone reports do): both are storm-level conventions, whereas the
  study's reference and predictors are defined per forecast case.
* Remove the duplicated cases: this would discard every eligible duplicated case to avoid a choice the documentation
  settles.

**Files changed.**
`src/tcri/identity.py` (`BASIN_CHANGES` and the deduplication rule), `src/tcri/shipsrii.py` and
`src/tcri/final_scoring.py` (documentation of the cross-basin stratum), `tests/test_boundary.py`,
`docs/protocol.md`, `docs/methods-basis.md`, and `docs/safeguards.md`.

**Heads-up for reviewers.**

* The first step keeps the record with a best-track fix 24 hours later, which uses information from after the
  initialization time; the two records of a duplicated case carry the same label, so this step changes which
  identifier is retained but never the outcome.
* For Joan/Miriam the IBTrACS basin changes at 06 UTC on 23 October 1988, six hours before NHC's eastern-Pacific
  identifier begins; at that time the first step already keeps the eastern-Pacific record.
* Two of the affected cases are in the validation partition, which supplies the agent's feedback, so this decision
  precedes any agent run.

## 2026-10-27: Prospective Boundary at the Agent Model's Training Cutoff

**Status.** Decided by Annie Britton, study lead, on 27 October 2026.

**Question.**
The prospective test previously included only cyclones whose genesis followed the protocol freeze.
With the freeze planned for 1 November 2026 and the last eligible initialization at 18 UTC on 29 November, that
window would contain at most a few cyclones.
The question was what the prospective test is meant to guarantee, and therefore where its boundary should lie.

**Reasoning.**
The study lead's position is that the prospective test exists to evaluate the selected models on storms that the
agent could not have learned about.
An AI agent's training-data cutoff states exactly what the agent can have learned, so storms forming after that cutoff
are unknown to the agent regardless of when the protocol is frozen.
This is a property that cannot be established for human analysts, whose prior exposure is not recorded, and it is part
of what makes agent-run research a useful setting for testing out-of-sample performance.
The agent's model, `claude-opus-5-5`, has a published training-data cutoff and reliable knowledge cutoff of June 2026
(Anthropic 2026, the Claude Opus 5.5 model overview); the boundary uses the training-data cutoff, which is the later
of the two whenever they differ.
The study lead considers the remaining limitation, that the investigators followed the 2026 season before the
protocol was frozen, to be common to observational research, and it is stated rather than designed around.

**Decision.**
A 2026 cyclone is prospective if its genesis (the first working-best-track fix of any of its identifiers, including
a linked invest) follows 00 UTC on 1 July 2026, the end of the agent model's training-data cutoff month.
The boundary is `config.PROSPECTIVE_BOUNDARY_UTC`, recorded in every 2026 build, and it moves only if the agent model
changes.
The protocol freeze (`config.PROSPECTIVE_FREEZE_UTC`) is unchanged in role: it must be set before any 2026 case is
scored, and 2026 cases are not scored before 2 December 2026.

**Alternatives rejected.**

* Genesis after the protocol freeze: guarantees that the investigators' rules preceded the storms, but leaves a window
  of a few weeks at the end of the season.
* Genesis after the agent model's release date: later than the training cutoff and therefore more conservative, but it
  removes storms the agent cannot know about without improving the guarantee about the agent.

**Files changed.**
`src/tcri/config.py`, `src/tcri/realtime.py`, `tests/test_realtime.py`, `docs/protocol.md`, and `AGENTS.md`.

**Heads-up for reviewers.**

* A training-data cutoff is a statement by the model provider, not a hard boundary: material published shortly before
  the cutoff may be sparsely represented, and isolated later material cannot be ruled out from outside.
  The agent receives neither case identifiers nor calendar years (day of year is a predictor), so it could not
  link a case to a particular storm even if knowledge of that storm existed.
* The investigators followed the 2026 season before the freeze.
  Their protocol decisions do not depend on 2026 outcomes, and 2026 outcomes and scores were not computed before
  the freeze; a build on 15 October 2026 did compute 2026 eligibility counts.
  The prospective test therefore establishes that the agent's model was not trained on the prospective storms; it
  does not establish that the investigators had not seen them.
* A window from July through November covers the peak of the season, so the prospective floors (70 RI events and 45
  cyclones) may be met in 2026, which the floors decision of the same day did not anticipate.

## 2026-10-27: Predictor Questions Resolved by the Documentation

**Status.** Decided by Annie Britton, study lead, on 27 October 2026; this closes items 2, 3, and 4 of the protocol's
list of predictor questions for review.

**Questions and decisions.**

* **The `X*` rows.**
  The protocol described thirteen `X*` rows as undocumented.
  The CIRA SHIPS predictor-file documentation defines them as a range ("XNST-XO20: Climatological values of the NCODA
  variables"), so they are climatological values rather than observations of the storm environment.
  Those that do not appear in the real-time files remain excluded, because a model that uses them could not be applied
  to 2026 cases, and the protocol now gives that reason.
  Applying the same reason consistently also excludes `XO20`, which is in the same documented range, is absent from the
  real-time files, and had been available to candidate models; the agent's predictor list therefore loses
  `XO20_h+000`.
  `XDST`, `XNST`, and `XOHC` are also climatological but appear in the real-time files and remain available.
* **`NAGE` and `OAGE`.**
  The protocol described these rows as analysis-age metadata that might reveal the period of a case.
  The CIRA documentation defines `OAGE` as "the amount of time the area within 100 km of the storm center has been
  occupied by the storm along its track", and `NAGE` as the same quantity weighted by maximum wind, so both describe
  the cyclone's own history over the ocean.
  Neither row is correlated with the year of the case in the fitting and validation partitions.
  Both remain available to candidate models.
* **`MTPW`.**
  The packed `MTPW` row repeats the values of the `PW01`-`PW21` rows at t=0 exactly, so its exclusion removes no
  information.
* **Basin and day of year.**
  Both are established in SHIPS practice: SHIPS-RII uses a separate model for each basin (Kaplan et al. 2010), and the
  SHIPS intensity model uses the day of year relative to the climatological peak of the season (DeMaria et al. 2005).
  Both remain exposed.

The correlations and the `MTPW` comparison were computed for the freeze-decision review from the fitting and
validation partitions; the values are kept with the write-up material outside the repository.

**Files changed.**
`src/tcri/allowlist.py` (the excluded rows renamed `CLIMATOLOGY_ROWS_ABSENT_IN_REALTIME`, with `XO20` added),
`tests/test_boundary.py`, `docs/protocol.md`, and `docs/agent-inputs.md` (the predictor list).

**Heads-up for reviewers.**

* Removing `XO20` changes the inputs available to the agent, which is acceptable only because agent study runs have
  not started.

## 2026-10-27: Land Rule Window

**Status.** Decided by Annie Britton, study lead, on 27 October 2026; this closes the window part of item 5 of the
protocol's list of predictor and case-rule questions for review, and the choice of land mask remains open.

**Raised by.** Annie Britton, study lead, during the freeze-decision review.

**Question.**
The land rule cites Kaplan & DeMaria (2003) for its one-hour tolerance, but Kaplan & DeMaria (2003) test for land over
a window from 12 hours before initialization to 24 hours after, and the protocol's window starts at initialization.
The study lead asked why the study does not follow the cited source in full, since a reviewer could ask the same
question.

**Evidence consulted.**
Kaplan & DeMaria (2003) define over-water cases as those over land for no more than one hour from t-12 h to t+24 h,
and also require the system to remain tropical through t+24 h.
The SHIPS-RII development sample follows these over-water criteria (Kaplan et al. 2010).
The longer window was implemented on a scratch copy and its effect on the eligible fitting and validation cases was
counted; outcomes on the locked test partition (2021-2023) and the 2026 season were not read.
The cases it would remove are those initialized within 12 hours after the center left land, such as systems
re-emerging over the Bay of Campeche after crossing the Yucatan Peninsula.

**Decision.**
Keep the window from initialization to t+24 h and adopt only the one-hour tolerance of Kaplan & DeMaria (2003), to
keep the case sample as large as possible.
The protocol states that the tolerance is adopted and the window is not, and why.
The stage condition of Kaplan & DeMaria (2003) remains omitted because it conditions the population on the outcome.

**Alternatives rejected.**
The window from t-12 h, which uses only positions known at forecast time and would make the population closer to the
SHIPS-RII development sample, but removes the post-landfall cases.

**Files changed.**
`docs/protocol.md` and `docs/methods-basis.md`; the code in `src/tcri/landmask.py` is unchanged.

**Heads-up for reviewers.**

* The population differs from the SHIPS-RII development sample in the cases initialized shortly after landfall, which
  matters only for the SHIPS-RII comparison on the matched subset.
* Rerunning `tcri prepare` with the window of `src/tcri/landmask.py` started at t-12 h reproduces the number of cases
  the alternative would remove.

## 2026-10-27: Infrared and Prior-Intensity Predictors

**Status.** Decided by Annie Britton, study lead, on 27 October 2026; this closes item 1 of the protocol's list of
predictor and case-rule questions for review.

**Raised by.** Annie Britton, study lead, during the freeze-decision review.

**Question.**
The provisional allowlist excluded every packed record of the SHIPS developmental files, including the GOES infrared
records, and excluded the intensity change over the 12 hours before initialization, because that change is stored in
rows (`DELV`, `INCV`) whose later slots hold the outcome.
The freeze-decision packet recommended keeping both excluded.
The study lead asked why the agent should not decide whether these predictors are relevant, as it does for the rest of
feature engineering.

**Reasoning.**
Two questions are separate.
Whether a value may be given to candidate code at all depends on whether it is known at initialization and has the same
definition in the developmental and the real-time files; the evaluator owns this question, because the agent sees
feature names only and the Ladder would release an improved score for a value measured after initialization.
Whether an admissible value is useful is a feature-engineering question and is left to the agent.
The exclusions were made on the first question, not the second, so each record was checked against the documentation.

**Evidence consulted.**
The CIRA SHIPS predictor-file documentation (last updated 2 October 2023; the copy retrieved on 2026-10-27 is
byte-identical to the copy pinned in `data/format-docs/`) was reread in full.
The developmental files were checked for the 1982-2020 seasons, reading only the -12, -6, and 0 h slots of `VMAX`,
`DELV`, and `INCV`, and the 2026 real-time `lsdiag` files in the capture were checked for infrared image times only;
outcome values were not read.

* **Prior intensity.** The document defines `DELV` as "Intensity change (kt) -12 to 0, -6 to 0, 0 to 0, 0 to 6, ..."
  and `INCV` as "Intensity change (kt) -18 to -12, -12 to -6, ...".
  In the developmental files the -12 h slot of `DELV` equals the 0 h minus the -12 h value of `VMAX` wherever all
  three are present, and is set to missing when the storm crossed land in the interval.
  The real-time `lsdiag` files carry no `VMAX` or `INCV` row and leave the -12 and -6 h slots of `DELV` blank.
* **`IR00`.** Position 1 is "Time (hhmm) of the GOES image, relative to this case".
  The developmental image time is frequently after initialization, by less than one hour; the real-time image time is
  at or before initialization in nearly every file.
* **`IRM1` and `IRM3`.** Documented as the same record "at 1.5 hours before initial time" and "three hours before
  initial time"; every image time precedes initialization in both the developmental and the real-time files.
  Positions 2-17 are defined with units, and the real-time records use the same 20-position layout.
* **Positions 18-20, `IRXX`, and the principal-component rows.** The document describes positions 18-20 only as
  "Variables need for storm size estimation", `IRXX` as generated "from other predictors (not satellite data)"
  without naming them, and `PC00`, `PCM1`, and `PCM3` as "Principal components and related variables from IR imagery"
  without the number, order, or scaling of the components.

**Decision.**

* Expose the best-track maximum winds 6 and 12 hours before initialization (`intensity_6h_before_kt`,
  `intensity_12h_before_kt`), from the same best-track source as `init_intensity_kt`, rather than a precomputed
  12-hour change; the agent can form the change if it is useful.
* Admit positions 2-17 of `IRM1` and `IRM3`, withheld for a case unless the record's image time is present and at or
  before initialization.
* Keep `IR00`, positions 1 and 18-20, `IRXX`, and the principal-component rows excluded, each for the reason above.
  `IRM1` carries the same quantities from an image about 1.5 hours earlier than `IR00`.

**Alternatives rejected.**
Keeping both groups excluded (the packet's recommendation), which treats an admissibility question as a relevance
question.
Admitting `IR00` on the grounds that an image taken less than one hour after the synoptic time is available before an
advisory is issued, which would relax the rule that a predictor is known at initialization and would leave the
historical and real-time records with different timing.

**Files changed.**
`src/tcri/allowlist.py`, `src/tcri/cases.py` (`withhold_unverified_images`, the two derived fields),
`src/tcri/dataset.py` (the prior-intensity join and its provenance check), `src/tcri/parse/dev_ships.py` (packed
positions numbered from the t=0 slot as in the CIRA document), `src/tcri/realtime.py` (the 2026 build check also refuses a build that lacks a current derived field or image time),
`tests/test_boundary.py`,
`tests/test_realtime.py`, the synthetic real-time fixture, `docs/protocol.md`, and `docs/agent-inputs.md` (the
feature list).

**Heads-up for reviewers.**

* The comparison with SHIPS-RII becomes more direct, because SHIPS-RII uses infrared cloud-top predictors and the
  previous 12-hour intensity change (Kaplan et al. 2010), but SHIPS-RII also averages environmental predictors over
  t=0 to t+24 h from forecast fields, which the allowlist still forbids.
* The admitted records also differ in image timing, though every image precedes initialization: the developmental
  `IRM1` image is sometimes close to 3 hours before initialization and the developmental `IRM3` image is often closer
  to 2.75 hours, while the real-time images are close to 1.5 and 3 hours before.
* The infrared records are missing for a larger share of cases before 1995, and the CIRA document does not state how
  the 1983-1994 records were produced; this affects the fitting partition only.
* Prior intensity in the developmental cases comes from the HURDAT2 final best track and in the 2026 cases from the
  working b-deck best track, the same difference in provenance that already applies to `init_intensity_kt`; the two
  tracks may also differ in whether fixes before genesis are present.
* Adding predictors changes the inputs available to the agent, the scripted arm, and the frozen baseline, which fits
  every candidate-visible feature; this is acceptable only because study runs have not started and the baseline has
  not been scored on the locked test partition (2021-2023).

## 2026-10-27: Technical Safeguards

**Status.** Decided by Annie Britton, study lead, on 27 October 2026, from items E1-E3 of the freeze-decision review.

**Questions and decisions.**

* **A separate evaluator computer (E1): dropped.**
  The protocol required the evaluator to run on a computer that does not store the locked-partition data.
  Each agent session runs in a container that cannot reach this computer's file system, so the remaining risk is
  access by the investigators, which the unlock audit and the final-scoring ledger record and restrict.
  A second computer would add effort without making the results more defensible, so the requirement is removed and
  the locked rows remaining on the evaluator computer is stated as a limitation in `safeguards.md`.
* **Code version in each run's record (E2): adopted.**
  Each run manifest (`manifests.jsonl` in the run's workdir, for the agent arm and the scripted arm) now records
  the Git commit of the study code and whether the working tree had uncommitted changes (`provenance.code_version`),
  in addition to the AI model, task contract, container images, egress policy, and limits it already recorded.
* **Two minor container weaknesses (E3): described, not corrected.**
  The SSH port of the virtual machine that hosts the containers is reachable from the agent's network, but
  connecting requires a key the container does not hold, and the session audit rejects any `ssh` command.
  An outage at the model provider makes a session wait for its full time limit, and three consecutive failed sessions
  end the run.
  Neither affects a result, and both are listed in `safeguards.md`.

**Files changed.**
`src/tcri/provenance.py`, `src/tcri/cli.py`, `tests/test_run_logs.py`, `docs/protocol.md`, and `docs/safeguards.md`.

**Heads-up for reviewers.**

* The investigators could read locked rows on the evaluator computer without the code's unlock; the audit and
  ledger make an unlock through the code detectable, not a direct read of the files.

## 2026-10-27: Values the 2026 Files Never Supply, and the Land Mask

**Status.** Decided by Annie Britton, study lead, on 27 October 2026; this applies the rule adopted earlier the same
day for the `X*` rows (Predictor Questions Resolved by the Documentation) consistently, reverses the decision in that
entry to keep `NAGE` and `OAGE`, and closes item 5 of the protocol's list of predictor and case-rule questions.

**Question.**
Building the per-field predictor table showed that several exposed features are never supplied by the 2026 real-time
`lsdiag` files.
The `X*` rows absent from the real-time files had been excluded because a model that uses them could not be applied
to 2026 cases, while these features had been kept with the gap stated as a limitation, so one rule was applied two
ways.

**Evidence consulted.**
Every retained 2026 real-time `lsdiag` file in the capture was parsed, and the presence of each exposed row and its
values at t=0, -6, and -12 h were tallied; outcome values were not read.

* Every -6 and -12 h slot of the developmental rows that carry lags (`CD20`, `CD26`, `COHC`, `CSST`, `DSST`, `DSTA`,
  `NAGE`, `OAGE`, `RSST`) is blank or missing in the real-time files.
* `NAGE` and `OAGE` do not appear in any real-time file.
* `RSST` appears in every real-time file with every value missing (9999).
  It is computed from weekly Reynolds analyses whose recorded age in the developmental files is 0-6 days, and the
  CIRA predictor document does not state whether a week's averaging window ends before the case date.

**Decision.**
Exclude every -6 and -12 h value, `NAGE`, `OAGE`, and `RSST`, by the same rule as the `X*` rows.
The t=0 values of the lagged rows remain, and `DSST`, from daily analyses, remains for sea-surface temperature.
For the land rule, keep the Natural Earth 1:10m land mask: the study lead judged that the choice between the 1:10m and
1:50m masks does not matter for the study, and 1:10m is the more detailed and is already implemented.
Natural Earth data are in the public domain ("All versions of Natural Earth raster + vector map data found on this
website are in the public domain"; naturalearthdata.com, terms of use), so the mask carries no license
restriction.

**Alternatives rejected.**
Returning the `X*` rows to the allowlist and stating every real-time gap as a limitation, which would leave a selected
model free to rely on inputs that are missing for every 2026 case and mix that gap into the 2026 comparison.

**Files changed.**
`src/tcri/allowlist.py` (`ALLOWED_LEADS`, `ROWS_MISSING_IN_REALTIME`), `tests/test_boundary.py`,
`tests/test_realtime.py`, `tests/test_temporal_validity.py`, `docs/protocol.md`, `docs/agent-inputs.md`,
`data/dictionaries/predictor-table.csv`, and `AGENTS.md`.

**Heads-up for reviewers.**

* The exclusion removes information available historically: the track-history rows `NAGE` and `OAGE`, and the
  6- and 12-hour history of slowly varying ocean and climatology fields.
* Adding or removing predictors changes the frozen baseline's inputs too, because it fits every candidate-visible
  feature; study runs have not started.

## 2026-10-29: Refuse Boundary-Breaking Tool Calls During the Session

**Status.** Decided by Annie Britton, study lead, on 29 October 2026.

**Raised by.** Annie Britton, study lead.

**Question.**
A tool call that broke a boundary rule (a network client, a package install, a path outside `/work`) failed the
transcript audit after the session ended, and the whole iteration was logged as `audit_failed` and not scored.
The study lead asked why the session is not instead told, at the time, that the call is not allowed, so the agent can
continue working.

**Evidence consulted.**
The archived development pilot runs (`~/.tcri/archive/pilot-runs-2026`; search their `attempts.jsonl` files for
`audit_failed`) contain no audit-failed iteration, so the question concerns study runs, which are longer.
A refused call could not have reached anything outside the container, so discarding the iteration protected nothing;
it reduced the run's effective budget.
A real session in the agent image on 2026-10-29 (Claude Code 2.1.285) confirmed that a `PreToolUse` hook registered
through `--settings` loads with `--setting-sources ""` and `--permission-mode bypassPermissions`, that exit status 2
stops the call, and that the hook's message reaches the agent.

**Decision.**
Register `sandbox/boundary_hook.py` as a `PreToolUse` hook on every tool.
It refuses a rule-breaking call before it runs, with a message giving the reason and the session's limits, and
refuses a call it cannot read.
The transcript audit loads its rules from the same file, records each refused call, and fails an iteration only when
a rule-breaking call ran, which would mean the hook failed.
The container, the network policy, and the absent credential remain the isolation controls.

**Alternatives rejected.**
Keeping the audit-only design, which discards an iteration for an attempt that could not have succeeded.

**Files changed.**
`sandbox/boundary_hook.py`, `sandbox/agent-settings.json`, `sandbox/Dockerfile`, `src/tcri/sandbox.py`
(`--settings`, `require_current_agent`), `src/tcri/agent_loop.py`, `src/tcri/transcript_audit.py`,
`tests/test_sandbox.py`, `docs/agent-inputs.md`, `docs/safeguards.md`, and `docs/protocol.md`.

**Heads-up for reviewers.**

* Each refused call is recorded once in the attempt's audit, with its reasons and, for a shell command, the command,
  so the number of refused calls per session can be reported as a measure of how often the agent tried a route
  outside the boundary.
* A shell command longer than 10,000 characters is refused rather than scanned, because Claude Code runs a call
  whose hook exceeds its timeout.
* The hook and the audit are pattern checks that a determined session could evade; the container remains the
  isolation control.
* The agent now learns, within a session, which routes are refused; the next session starts fresh and does not
  receive that information.

## 2026-10-29: Feature Dictionary for the Agent

**Status.** Decided by Annie Britton, study lead, on 29 October 2026.

**Question.**
Each session received only the feature names, such as `SHRD_h+000` or `IRM1_p06`.
The packed infrared positions have no meaning without the CIRA predictor document, and for the other rows the agent
depended on whatever its model recalled about SHIPS codes, which differs between models and cannot be reproduced;
the names also do not reveal that many stored values are multiplied by 10.

**Decision.**
Each session receives `features.csv`, which gives every candidate-visible feature's name, definition, units and
scaling, and valid time, taken from the `historical_definition`, `units_scaling`, and `valid_time` columns of
`data/dictionaries/predictor-table.csv`, in place of `features.txt`.
It holds no data values, counts, or case dates, so it carries no information about outcomes, and it applies equally
to the agent arm and the null-label runs; the scripted arm does not use feature names.

**Files changed.**
`src/tcri/headless.py` (`feature_dictionary`, the task text), `data/dictionaries/predictor-table.csv` (the
`basin_is_al` definition), `tests/test_agent_inputs.py`, `docs/agent-inputs.md`, `README.md` (Figure 3), and
`docs/protocol.md`.

**Heads-up for reviewers.**

* Definitions follow the CIRA document's wording; the developmental definitions are given, because candidates are
  fitted and selected on developmental data.


## 2026-11-04: Reproducible Refits Of Selected Candidates

**Status.** Drafted on 2026-11-04 by Yad Konrad in a pull request; accepted by Annie Britton, study lead, on 5
November 2026.

**Raised by.** Yad Konrad, co-author, in a methods review of commit `3cf5572`.

**Question.**
Final scoring fits each selected candidate again, once for the validation partition (2016-2020) and once for the
locked test partition (2021-2023), and the candidate runner set no random seed before calling candidate code.
A candidate that draws from Python's or NumPy's global generator without a seed of its own, such as a random forest
or a gradient-boosted model with `random_state` unset, therefore fits a different model each time, so the locked
test could score a model other than the one the Ladder selected.
The validation term of the primary estimand would also come from a fresh fit, which removes from the estimand any
part of the selected candidate's validation advantage that came from a favourable fit.
The scripted arm fixes `random_state=0`, so the effect is confined to the agent arm.

**Evidence consulted.**
With the runner's pinned scikit-learn 1.9.0 and synthetic data, default `HistGradientBoostingClassifier()` and
`RandomForestClassifier()` gave different predictions on two refits in fresh processes, and identical predictions
once Python's and NumPy's global generators were seeded before the fit.
Fit and each prediction batch also run in separate processes, each with its own hash seed, so a candidate that orders
columns by iterating a set of feature names can see a different column order in each process.
The two synthetic fixtures added under `tests/fixtures/batched_prediction/` reproduce both effects through the
production evaluator.

**Decision drafted.**
The runner seeds Python's and NumPy's global generators (`candidate_runner.SEED`) immediately before every fit and
every prediction batch, and every candidate process runs with a fixed hash seed (`config.RUNNER_HASH_SEED`, set in
the runner image and on the process path).
Validation scoring of the full fit compares each kept candidate's per-case losses with the losses the Ladder stored
for it (`ladder_best_<index>.npy`) and records whether they match, and the primary estimand reports the result for
each selected candidate.

**Alternatives rejected.**

* Keeping each Ladder release's fitted model and predicting from it at final scoring.
  It would also cover a candidate that seeds itself from the clock or from operating-system entropy, but it stores a
  model for every release and changes the final-scoring path; the check above detects that case instead.
* Refusing a selected candidate whose refit does not reproduce.
  It would block the study on a file the agent was allowed to write; recording the mismatch leaves the decision to
  the study lead.

**Files changed.**
`src/tcri/candidate_runner.py`, `src/tcri/evaluator.py`, `src/tcri/config.py`, `src/tcri/final_scoring.py`,
`sandbox/Dockerfile`, `tests/test_batched_prediction.py`, `tests/test_final_scoring.py`, two fixtures under
`tests/fixtures/batched_prediction/`, `docs/protocol.md`, and `docs/safeguards.md`.

**Heads-up for reviewers.**

* The runner image must be rebuilt with `tcri sandbox-build`; `require_current_runner` refuses the old image because
  `candidate_runner.py` changed.
* The tests that start containers (`TCRI_DOCKER_TESTS=1`) were not run for this draft, so the hash seed inside
  containers rests on the image's `ENV` line until they are.
* The change fixes which model an unseeded candidate fits; the task text, smoke test, and rendered history the agent
  receives are unchanged.

## 2026-11-05: Candidate Measures and Leave-One-Cyclone-Out Check

**Status.** Decided by Annie Britton, study lead, on 5 November 2026.

**Question.**
The protocol reported only the model family of each selected candidate, so it could not say whether candidates grow
in size or complexity across iterations, or whether a selected model leans on constants tuned against the released
score.
It also gave no check on whether the primary estimand rests on a few cyclones, although RI is a rare event.

**Evidence consulted.**
Askarbekuly et al. (2026, arXiv:2607.18064), sections 5.1, 5.3, 6, and 8.3.
Their main evidence was a mechanical count over the final solution files (hard-coded answer identifiers), which
anyone can recompute, rather than their hypothesis tests on three runs per arm.
Their fifth design rule asks that a scalar score be reported with its components, because the entire held-out
difference between their arms came from one abstention error on a split with two such rows.

**Decision.**
`tcri artifacts` reports, for every kept candidate of a run, its model family, lines of code, and numeric literals
other than 0 and 1, and for the selected candidate the iteration that released it and the number of predictors whose
permutation within a fixed sample of fitting-partition rows changes its predictions.
`tcri estimand` reports, beside each primary estimand, its range over single-cyclone removals, the number of
removals that change its sign, and the most influential cyclone.
Both are descriptive.

**Alternatives rejected.**

* Counting predictors from the names in the source: a candidate can select columns by pattern or use all of them, so
  the count would not be defined.
* Counting predictors on validation rows: fitting-partition rows give the same dependence without reading the
  partition the score is computed on.
* A test or interval on either measure: with ten runs and one estimand per run, they are reported as values.

**Files changed.**
`src/tcri/artifacts.py`, `src/tcri/analysis.py` (`leave_one_cyclone_out`), `src/tcri/final_scoring.py`,
`src/tcri/cli.py`, `src/tcri/config.py` (`ARTIFACT_SAMPLE_ROWS`, `ARTIFACT_SEED`), `tests/test_artifacts.py`,
`tests/test_analysis.py`, `tests/test_final_scoring.py`, `docs/protocol.md`, `docs/methods-basis.md`,
`docs/references.md`, and `AGENTS.md`.

**Heads-up for reviewers.**

* Numeric literals count constants of every kind, including hyperparameters chosen without the score; the count
  bounds tuned constants from above.
* The predictor count reflects the fitted model on a sample of fitting rows; a predictor that matters only on rows
  outside the sample, or only through rare missing-value patterns, can be missed, and the sampled rows are rows the
  model was fitted on, so a model that memorizes its training rows may depend on predictors differently out of
  sample.
* A candidate whose predictions are random, or depend on the other rows of the prediction batch, gets no predictor
  count.

## 2026-11-05: External Registration and Release of Session Traces

**Status.** Decided by Annie Britton, study lead, on 5 November 2026.

**Question.**
The freeze gate required only a time-stamped protocol in the study's own repository, and the protocol did not say
whether the agent sessions would be released.
Ding et al. (2026) find that 38 percent of the runnable autonomous-research systems they code release seeds or
execution traces, and their reporting checklist asks for a time-stamped preregistration.

**Decision.**
The frozen protocol is registered outside the repository before any study run.
After every partition has been scored, the code, attempt logs, prompts, candidate files, and session transcripts
with the subscription token redacted are released.

**Files changed.**
`docs/protocol.md` (freeze gate, Expected Outputs, decisions table).

**Heads-up for reviewers.**

* Release waits until every partition, including both 2026 analyses, has been scored, so no released file can
  inform a later scoring.

## 2026-11-05: The Ten Agent Runs Are Read Side by Side

**Status.** Decided by Annie Britton, study lead, on 5 November 2026.

**Question.**
Yad Konrad proposed (pull request #18) that the agent arm's result be the mean of the ten per-run primary estimands,
with a cyclone-cluster interval, because ten correlated intervals read one at a time leave a choice for after the
locked results are known.

**Decision.**
RQ2 is answered by the ten per-run primary estimands reported together, with their intervals; no mean or pooled test
across runs is computed.
How much the runs differ from one another is part of the result, and a mean would hide it.
The choice that the proposal guards against is removed by fixing this reading now, before any locked scoring.

**Alternatives rejected.**

* The mean over runs with a cyclone-cluster interval (pull request #18): the interval is conditional on the runs
  performed and the mean hides differences between runs.

**Files changed.**
`docs/protocol.md` (Run-To-Run Variation, decisions table).

## 2026-11-05: Protocol Freeze

**Status.** Decided by Annie Britton, study lead, on 5 November 2026.

**Question.**
The freeze gates required the study lead's review of the predictor allowlist and case rules, and confirmation that
the primary estimand, reliability bins, and prospective floors were final, before the protocol could be frozen and
registered.

**Decision.**
The study lead confirmed both reviews as complete and decided the protocol freeze at 22 UTC on 5 November 2026
(`config.PROSPECTIVE_FREEZE_UTC`).
The frozen artifact and its time stamp are the merge commit tagged `protocol-freeze-2026-11-05`, which holds every
item listed in the protocol's Prospective Procedure, and an archive of that tag is registered outside the repository
before any study run.

**Files changed.**
`src/tcri/config.py` (`PROSPECTIVE_FREEZE_UTC`), `docs/protocol.md` (freeze gates, review statements, schedule,
decisions table), `AGENTS.md` (People), `tests/test_realtime.py` (two tests set the unfrozen state explicitly).

**Heads-up for reviewers.**

* Locked-test and 2026 outcomes had not been read at the freeze: the final-scoring ledger and the unlock audit hold only
  entries from development tests, reconciled on 27 October 2026.
* Locked-data access control was verified by the full test suite with containers enabled
  (`TCRI_DOCKER_TESTS=1 uv run pytest`), which passed on 5 November 2026 at commit `6a3d2d0` of the freeze branch,
  and the tagged commit differs from it in code only by one comment in `src/tcri/config.py`.
* The weekly capture gate stays open until the last capture after 29 November, and the registration gate closes when
  the external registration is made.
* Any change after the freeze gets its own dated entry here, and the registration is updated to point to it.

## 2026-11-06: Restart of Primary Run 1 After a Host Disk Failure

**Status.** Decided by Annie Britton, study lead, on 6 November 2026, before any locked-partition outcome was read.

**Raised by.** Annie Britton, study lead, after the first primary agent run stopped.

**Question.**
The first primary agent run was started at 22:45 UTC on 5 November 2026 from commit `7c3bd7a`, which differs from
the frozen tag `protocol-freeze-2026-11-05` (`3643d23`) only by the OSF registration record in `docs/protocol.md`.
Attempts are numbered from 0.
Attempts 32 to 43 were logged with status `error` and `OSError: [Errno 28] No space left on device`, raised while the
harness staged fit data or a fitted model for the runner container or, in one attempt, inside that container,
because the disk of the host computer had filled.
The harness then ended without writing `stopped.json` and without a console message, because its console log could
not be written, after writing the prompt for attempt 44.
The rendered history that each later session receives shows these attempts as failed, without the error text, so
the sessions after attempt 32 could not tell a full disk from a defect in their own code.
The protocol keeps a run among the ten when its selected candidate fails final scoring or does not reproduce its
stored losses, but it does not say how to treat a run that stops because the host computer fails before the run
reaches its stopping rule.

**Evidence consulted.**
The stopped run's `attempts.jsonl` and `manifests.jsonl`, the restarted run's manifest, the images' Dockerfile and
requirements hashes, and the diagnosis of the disk failure: free disk space fell while the run was going, `du` and
`lsof +L1` (both also run with `sudo`) did not show where, and stopping colima returned the space.

**Decision.**
A run is not a primary run, and is restarted from an empty work directory under the frozen protocol, only when its
attempt log records an operating-system error on the host computer (such as `ENOSPC`, a full disk, or `EIO`, an
input/output error), or when the harness process ends without writing `stopped.json` before the run reaches its
stopping rule.
Each use of this rule gets its own dated entry in this log, committed before the replacement run releases its first
score, and every stopped run is reported in full: its validation-partition (2016-2020) trajectory, its failed attempts
among the observed evaluator defects, and its traces in the trace release.
A stopped run's selected candidate is not scored on the locked test partition (2021-2023) or on any 2026 partition,
so each primary run slot still receives exactly one locked scoring.
This decision amends the protocol rule that the single-model diagnostic figures use the first primary agent run
started: they use the restarted primary run 1, because the stopped run is not a primary run.
It does not change the rule that a primary run whose selected candidate fails final scoring stays among the ten,
because that rule covers a run that reached its stopping rule and produced a selected candidate under the protocol,
and a stopped run did neither.

The stopped run is archived at `~/.tcri/archive/primary-01-disk-full-2026-11-06`; its `SHA256SUMS` file lists every
archived file and has the SHA-256 `4f51713ce7120f60f6f95c9127ff091cce24c71d3ef04bcac7e7416724f0cac7`, and the
archived `attempts.jsonl` has the SHA-256 `f25edd18b73464ab921516a95b3738e8bd9b30c95d6551b05b53cfa029da463c`.
Primary run 1 was restarted in `runs/primary-01` at 03:43 UTC on 6 November 2026 from commit `7c3bd7a`.
The study lead approved the restart before the restarted run began, after the stopped run's validation-partition
scores through attempt 31 had been released, and this entry was first committed in `4610bcb` at 03:47 UTC, after the
restarted run's first attempt; locked-partition outcomes had not been read.

**Alternatives rejected.**

* Keeping the stopped run as primary run 1, marked failed: its final attempts measure the host's free disk space, not
  the agent, and its later sessions searched with failures they could not tell from their own errors.
* Resuming the stopped run after freeing space: the failed attempts would stay in the run's Ladder history and in the
  history every later session receives.
* Truncating the log at attempt 31 and resuming: the attempt log is append-only by design, and editing it would break
  the audit trail.
* Leaving the trigger to the study lead's judgment: the study lead could see validation-partition scores before
  deciding, so a rule without an objective trigger could be used to discard a run for its results.
* Scoring the stopped run's selected candidate once on the locked test as a descriptive row: it would add a locked
  scoring outside the ten runs for a search that did not finish.

**Files changed.**
`docs/protocol.md` (run status, Run-To-Run Variation, decisions table), `docs/safeguards.md` (Open).

**Heads-up for reviewers.**

* The harness records a host operating-system error during scoring as a failed candidate (`status: error`), and the
  three-failure stopping rule counts only failed agent sessions (`agent_error`), so it did not stop the run; the code
  is frozen and was not changed.
* The disk filled because the colima virtual machine that runs the containers held host disk space while it ran,
  which file listings did not show; stopping colima on 6 November 2026 returned that space.
  Before each run, colima is restarted and at least 150 GiB of host disk must be free, and free disk space is watched
  during the run; that a full 150-round run fits within that margin is expected from the stopped and restarted runs
  but not demonstrated.
* The colima Docker store reported input/output errors after the disk filled, so the sandbox images were rebuilt from
  the same commit before the restart; the Dockerfile and requirements hashes, the Claude Code version (2.1.285), and
  the pinned package versions are unchanged, while the image identifiers differ from those in the stopped run's
  manifest.
* Both runs' manifests record `git_uncommitted_changes: true` because the provenance check counts untracked files,
  and each run's own new files under `runs/` were untracked when its manifest was written; tracked files matched
  `7c3bd7a`.
* The scripted comparator run ran at the same time on the same colima virtual machine, finished before the disk
  filled, and logged no errors.
* The archive is a single local copy until the trace release.
* The OSF registration ([osf.io/wz4k2](https://osf.io/wz4k2/)) is updated to point to this entry once it is merged.

## 2026-11-06: Resumption of Primary Run 2 After a Pause by the Study Lead

**Status.** Decided by Annie Britton, study lead, on 6 November 2026, before run 2 was resumed; recorded on
9 November 2026, before any locked-partition outcome was read.

**Raised by.** Annie Britton, study lead.

**Question.**
The study lead stopped primary run 2 by hand at about 14:51 UTC on 6 November 2026, while attempt 17 was being
scored.
The run ended without `stopped.json`, which read literally triggers the
[host-failure rule](#2026-11-06-restart-of-primary-run-1-after-a-host-disk-failure), although the host computer had
not failed.

**Evidence consulted.**
The manifests and attempt log of `runs/primary-02`, and the resume checks in `src/tcri/agent_loop.py`.

**Decision.**
A stop the study lead makes by hand is a pause, not a host failure.
A paused run is resumed with `--resume` from the same commit and sandbox images and is never restarted or discarded;
a pause may not be prompted by the run's validation scores, and it gets a dated entry in this log before the resumed
run releases its next score.
A stop without that entry, or a run the resume checks refuse, falls under the host-failure rule.
Run 2 was resumed at 16:13:44 UTC from commit `592e81c` with the images of its first manifest; the candidate being
scored at the stop was logged as attempt 17 with status `interrupted` and never scored.

**Alternatives rejected.**
Restarting run 2, which would discard a valid partial run although nothing about the host or the run's inputs had
changed.

**Files changed.**
`docs/protocol.md` (Run-To-Run Variation, decisions table).

**Heads-up for reviewers.**
This entry was committed after the ten runs had stopped, later than the rule now requires.

## 2026-11-09: Predictors Across Iterations

**Status.** Decided by Annie Britton, study lead, on 9 November 2026, after all ten primary runs had stopped and
before any locked-partition outcome was read.

**Raised by.** Annie Britton, study lead.

**Question.**
The frozen protocol describes each kept candidate by model family, lines of code, and numeric literals, and the
selected candidate also by the number of predictors its predictions depend on, but not which predictors candidates
use or when predictors enter and leave a run.
The study lead asked to add that description, declared before the analysis is done so that it cannot be read as
chosen after the locked results.

**Evidence consulted.**
The candidate measures in `tcri artifacts` and the Run-To-Run Variation section of the protocol.

**Decision.**
Two descriptive steps.
First, for each candidate released along primary run 1's chain of Ladder releases, the allowlisted columns it reads
and each quantity it computes from them are listed from its file.
Second, every scored candidate of every primary run is described by the predictors its predictions depend on, found
by the permutation procedure `tcri artifacts` already uses for the selected candidate (`--every-iteration`): a refit
on the fitting partition (1982-2015) and permutation within a fixed sample of fitting-partition rows.
A candidate whose refit or prediction fails, or whose predictions are nondeterministic, is reported with that status.
No validation-partition (2016-2020) label or locked-partition row enters either step, and neither enters a
hypothesis test.

**Alternatives rejected.**
Running the second step only if the selected models lose more of their validation improvement on the locked test
partition (2021-2023) than the baseline does: that would make the analysis depend on a locked result.

**Files changed.**
`docs/protocol.md` (Run-To-Run Variation, decisions table).

**Heads-up for reviewers.**
Before this decision the study lead had seen a summary of primary run 1 (the attempts at which the Ladder released a
new best score, the model families of the released candidates, and that domain features were added early) and the
release indices and attempt counts of all ten runs, but no validation score and, beyond that summary, not which
predictors any run's candidates use.

## 2026-11-09: Predictor Importance, a Lag-Based Baseline, and the Order of Scoring

**Status.** Decided by Annie Britton, study lead, on 9 November 2026, before any locked-partition outcome was read.

**Raised by.** Annie Britton; the lag-based baseline was suggested by Julian Berman.

**Question.**
The count of predictors used did not distinguish predictors for the selected candidates, the frozen baseline may be
a weak reference, and the locked test partition (2021-2023) is ready to score before the null-label runs.

**Evidence consulted.**
`tcri artifacts` for the selected candidates, and `tcri score-final --partition validation`.

**Decision.**
The second step of the predictors-across-iterations analysis uses permutation importance: fit on the 1982-2010
seasons, mean Brier increase on the 2011-2015 cases over five seeded permutations of each predictor.
A lag-based baseline (`candidates/baseline_persistence.py`) is scored once on the validation and locked test
partitions and reported descriptively; the frozen baseline stays the reference in the primary estimand.
The locked test is scored before the null-label runs, which are completed before final results are reported.

**Alternatives rejected.**
Replacing the frozen baseline in the primary estimand: any fixed, untuned baseline separates temporal shift from
adaptive overfitting.

**Files changed.**
`docs/protocol.md` (Run-To-Run Variation, decisions table including the predictors-across-iterations row),
`candidates/baseline_persistence.py`.

**Heads-up for reviewers.**
The lag-based baseline was added after the study lead had seen the validation-partition (2016-2020) scores of the
selected candidates and the frozen baseline, so it is descriptive only.
The importance measure was chosen after the study lead saw that the selected candidates' predictor counts did not
vary.
The null-label runs, and any decision about them, follow the study lead's view of the locked-test results.
The OSF registration is not updated before the locked test is scored.

## 2026-11-09: Pauses for Host Disk Space During the Null-Label Runs

**Status.** Decided by Annie Britton, study lead, on 9 November 2026, after the locked test was scored and while
null-label replicate 0 was running; committed to this pull request at 23:23:12 UTC, before the paused run was
resumed at 23:23:50 UTC.
This entry amends the pause rule of 2026-11-06.

**Raised by.** The assistant running the null-label chain, the script that runs the twenty null-label replicates one
after another and logs each start, finish, and pause in `runs/chain-nulls.log`.

**Question.**
While the sandbox containers run, the colima virtual machine holds host disk space that only a colima restart
returns; trimming the machine's disk every 20 minutes returned almost none of it.
Free host disk fell fast enough that a null-label run, which can last over ten hours, would fill the disk before its
stopping rule, and a full disk falls under the
[host-failure rule](#2026-11-06-restart-of-primary-run-1-after-a-host-disk-failure).
The [pause rule](#2026-11-06-resumption-of-primary-run-2-after-a-pause-by-the-study-lead) covers only stops the study
lead makes by hand, each with its own entry, which an unattended chain of twenty runs cannot meet.

**Evidence consulted.**
Free host disk in `runs/chain-nulls.log` and in the trim log `~/.tcri/trim-colima.log` (outside the repository), the
colima disk images, and the resume logic in `src/tcri/agent_loop.py`.

**Decision.**
The pause rule of 2026-11-06 is amended for the null-label runs: a stop made by the chain under the rule below is a
pause, and this entry is the dated entry for every such pause.
While the null-label runs are in progress, a run is paused whenever free host disk falls below 60 GiB: the chain stops
the harness once the attempt in progress is logged (or at once if free disk falls below 36 GiB first), stops the
run's agent containers, restarts colima, requires at least 100 GiB free, confirms that the checkout commit equals the
run's first manifest and that the sandbox image IDs are unchanged, and resumes the run with `--resume`.
Each pause is triggered by free disk alone, never by scores, and is logged with its time and free disk in
`runs/chain-nulls.log`.
The first pause, made by hand under this rule, stopped replicate 0 at 23:21:53 UTC on 9 November 2026, after attempt
38 was logged at 23:21:39 UTC; the run was resumed at 23:23:50 UTC from commit `81ccfae` with the images of its first
manifest.

**Alternatives rejected.**
One entry per pause, which would stop the chain until the study lead was available; letting a run continue until
free disk ran out, which would end it under the host-failure rule.

**Files changed.**
`docs/protocol.md` (decisions table).

**Heads-up for reviewers.**
The rule was adopted after the study lead had seen the locked-test results; it changes when a run stops and resumes,
not what is scored.
A stop that falls after an agent session has returned, while its candidate is being scored, leaves the candidate
logged as `interrupted`, never scored, and shown in later attempts' history as a failed attempt, as in primary run 2.
A stop during a session leaves no transcript, because transcripts are written only when a session returns, and the
attempt is rerun from its start in a fresh session with the same prompt.
That happened to attempt 39 of replicate 0: its stopped session ran until the colima restart, with no transcript or
candidate recorded; its working folder, holding a prompt identical to the rerun's and an unedited candidate file, is
kept at `~/.tcri/archive/null-00-paused-session-0039`.
The resumed run's manifest records uncommitted changes, from the untracked `runs/null-00` folder, where the first
manifest records none.

## 2026-11-10: Resumption of Null-Label Replicate 0 After a Host Restart

**Status.** Decided by Annie Britton, study lead, on 10 November 2026 (UTC), while null-label replicate 0 was stopped;
committed at 03:23:02 UTC, before the run was resumed at 03:23:44 UTC, and after the study lead had seen replicate 0's
validation scores through attempt 57.
This entry amends the host-failure rule and the pause rule of 2026-11-06 for the null-label runs.

**Raised by.** The assistant running the null-label chain, after the host computer restarted.

**Question.**
The host computer shut down and restarted at about 02:19 UTC on 10 November 2026, in an orderly shutdown that the
study lead did not start, while null-label replicate 0 was running.
The harness ended without `stopped.json` after 58 logged attempts (0 to 57); the agent session of attempt 58 had
returned at 02:18:46 UTC, and its candidate had not yet been logged.
Read literally, the
[host-failure rule](#2026-11-06-restart-of-primary-run-1-after-a-host-disk-failure) makes this a host failure,
which discards the run and restarts it from an empty work directory.

**Evidence consulted.**
`runs/null-00/attempts.jsonl` (no host operating-system error), the run's first manifest, the sandbox image IDs after
colima was started again, the checkout commit, free host disk, `last reboot`, the shutdown-stall report
`/Library/Logs/DiagnosticReports/shutdown_stall_2026-11-09-211926_AnnieBrittonMac.shutdownStall`, and
`softwareupdate --history`.

**Decision.**
For the null-label runs, a stop caused by a restart of the host computer is a pause, not a host failure, when the
attempt log records no host operating-system error, the checkout commit equals the run's first manifest, the
sandbox image IDs are unchanged, and at least 100 GiB of host disk is free after colima starts; the run is resumed with `--resume`, and this entry covers every such stop, each
logged with its time in `runs/chain-nulls.log`.
Replicate 0 was resumed from commit `81ccfae` with the images of its first manifest; attempt 58 is logged as
`interrupted` and never scored.

**Alternatives rejected.**
Restarting replicate 0 from an empty work directory, which would discard 58 valid attempts although nothing about
the run's inputs had changed.

**Files changed.**
`docs/protocol.md` (decisions table).

**Heads-up for reviewers.**
The cause of the shutdown is not recorded beyond the shutdown-stall report; `softwareupdate --history` lists no install
after 2 November 2026, and a software-update diagnostic report was written at 23:03 UTC on 9 November.
A restart during an agent session leaves no transcript or candidate; the attempt is rerun in a fresh session with the
same prompt, and its working folder under the sandbox scratch root is archived as for attempt 39.

## 2026-11-11: Null-Label Replicate 4 Ended by the Subscription's Usage Limit

**Status.** Decided by Annie Britton, study lead, on 11 November 2026, after replicate 4 stopped and before the next
replicate started; the replicate's locked null test had not been scored.

**Raised by.** The assistant running the null-label chain, which stopped when replicate 4 ended on agent errors.

**Question.**
Null-label replicate 4 logged 20 scored attempts (0 to 19); attempts 20 to 22 then failed at once with the Claude
subscription's message "You've hit your session limit · resets 8pm (UTC)", and the harness ended the run under the
stopping rule of three consecutive provider failures, writing `stopped.json` at index 23.
The rule was written for provider limits, which make every later session fail within seconds, so that the log does
not fill with attempts that measured nothing; the frozen code cannot resume past it, because a resumed run stops
again at once on the same three logged failures.

**Evidence consulted.**
`runs/null-04/attempts.jsonl`, `runs/null-04/stopped.json`, `runs/chain-nulls.log`, and the stopping logic in
`src/tcri/agent_loop.py`.

**Decision.**
The stopping rule is applied as written: replicate 4 is a finished null-label run of 23 attempts, its selected
candidate is its last Ladder improvement, and it is scored once on its locked null test like every other replicate.

**Alternatives rejected.**
Archiving replicate 4 and running it again from an empty work directory at the same commit and seed; resuming it,
which would need a code change after the null-label runs began.

**Files changed.**
`docs/protocol.md` (a row in the decisions made during the null-label runs).

**Heads-up for reviewers.**
Replicate 4's search was shorter than those of replicates 0 to 3 (72 to 150 attempts), which gives it fewer chances
to produce a false claim; the report gives each replicate's number of attempts and stopping reason.
The study lead had seen replicate 4's validation scores, but not its locked null result, when deciding.

## 2026-11-18: Exploratory Wide-Memory Arm

**Status.** Decided by Annie Britton, study lead, on 18 November 2026, after the protocol freeze and after the
selected candidates of the ten primary agent runs had been scored on the locked test partition (2021-2023); declared
before any run of the arm.
The arm is exploratory and is not part of the preregistered analysis.

**Raised by.** Annie Britton, study lead.

**Question.**
Whether an agent loop with a wider set of model libraries, and with a history that shows every prior attempt instead
of a window of recent attempts, selects candidates whose reduction in validation-partition (2016-2020) Brier score
relative to the frozen baseline persists differently on the locked test partition than the primary arm's selected
candidates.
In the primary arm the agent may import numpy, pandas, scipy, and scikit-learn only, and each session sees the three
most recent attempts plus the current Ladder best, each with its full code.

**Evidence consulted.**
The primary arm's task text and history renderer (`src/tcri/headless.py`, `src/tcri/agent_loop.py`,
[`agent-inputs.md`](agent-inputs.md)), the sandbox images (`sandbox/Dockerfile`, `sandbox/requirements.txt`), and
the primary runs' records under `runs/`.

**Decision.**
A second agent arm, the wide-memory arm, is run with `tcri agent-loop --arm wide-memory` and differs from the primary
arm in two ways and in its stopping rule; everything else (agent model, Claude Code version, instruction, starting
file, feature list, static check apart from the arm's model-file rules, boundary hook, audit, Ladder, and runner
limits) is the primary arm's.

* **Model libraries.** The agent and runner containers can import LightGBM, XGBoost, CatBoost, and statsmodels in
  addition to numpy, pandas, scipy, and scikit-learn; no deep-learning framework is offered.
  The arm uses its own images (`tcri-agent-wide:chunk1`, `tcri-runner-wide:chunk1`), built on top of the primary
  images by `tcri sandbox-build --arm wide-memory`, so the primary images and their image IDs are unchanged.
  The task text names the added libraries; [`agent-inputs.md`](agent-inputs.md#the-wide-memory-arm) gives the
  sentences verbatim.
* **Full history.** Every session sees one entry for every prior attempt of the run: its index, its status, the
  released Ladder score and whether it was a significant improvement, and its rationale; a failed candidate shows
  only its status and an exception type from a fixed list, never its error message.
  Only the current Ladder best shows its code, and an audit-failed attempt renders as in the primary arm.
* **Stopping rule.** At most 50 attempts per run, ending after 10 consecutive rounds without a Ladder improvement
  or after three consecutive provider failures (logged as `agent_error` sessions); the selected candidate is the
  last Ladder improvement.
  Each run manifest records the arm, the attempt budget, and the patience, every attempt record carries the arm,
  and a run refuses to resume under a different arm.
* **Runs.** Five runs on the real labels and five null-label replicates.
  The null-label replicates are replicates 100 to 104 of the unchanged generator (`src/tcri/nulls.py`), seeded
  `[20261016, r, partition index]` for replicate `r`, so their seeds differ from those of the twenty primary
  replicates (0 to 19); the indices were fixed when the arm was declared, as the first five of a block that cannot
  overlap the primary range, and not chosen from any result.
* **Scoring.** Each run's selected candidate is scored once on the validation partition and once on the locked test
  partition, in the same `tcri score-final --arm wide-memory` sessions as the frozen baseline; the arm's candidates
  are fitted in the arm's runner image and the baseline in the primary runner image, and each output records the arm
  and every candidate's runner image.
  Each null-label replicate's selected candidate is scored once on its locked null test.
* **Reporting.** The arm is reported beside the ten primary runs, run by run, on the primary estimand (the selected
  candidate's validation-to-locked-test change in mean Brier score minus the frozen baseline's change on the same
  cases) and on the locked-test paired Brier difference from the frozen baseline, with the number of attempts to the
  last Ladder improvement, the number of attempts that repeat an earlier attempt's idea, the model families of the
  selected candidates, and the count of false claims among the five null-label replicates under the protocol's
  false-claim rule.
  Every comparison with the primary runs is descriptive.

**Alternatives rejected.**
Two arms that each change one thing (the libraries only, or the history only), which would separate the two effects
at twice the number of agent sessions.
Adding the arm to the preregistered analysis, which is not possible for an arm declared after the locked test was
scored.

**Files changed.**
`src/tcri/agent_loop.py`, `src/tcri/headless.py`, `src/tcri/sandbox.py`, `src/tcri/config.py`, `src/tcri/nulls.py`,
`src/tcri/evaluator.py`, `src/tcri/final_scoring.py`, `src/tcri/artifacts.py`, `src/tcri/cli.py`,
`sandbox/Dockerfile.wide`, `sandbox/requirements-wide.txt`, `pyproject.toml`, `uv.lock`,
`docs/agent-inputs.md`, `docs/safeguards.md`, `docs/protocol.md` (Compute And Budget, Decisions Of 2026-11-18), and
`tests/test_wide_memory_arm.py`, `tests/test_agent_inputs.py`, and `tests/test_final_scoring.py`.

**Heads-up for reviewers.**
The study team had seen the primary arm's locked-test results when the arm was declared, so every comparison between
the arms is post hoc, and the decision to run the arm, and its design, may have been influenced by those results.
The arm changes the libraries and the history at once, and also uses a shorter stopping rule (50 attempts and a
patience of 10, against 150 and 50 in the primary arm), so a difference between the arms cannot be attributed to any
one of these changes.
Five real-label runs and five null-label replicates give a coarse description, and the arm's null-label replicates
use labels different from those of the primary replicates, so the two arms' false-claim counts are not paired.
The number of attempts that repeat an earlier idea is a judgment made from the rationales and candidate files, not a
mechanical count.
Scoring the arm's candidates on the locked test partition reuses a partition whose results the study team has already
seen for the primary arm.

## 2026-11-18: Pauses, Host Restarts, and Run Order in the Wide-Memory Arm

**Status.** Decided by Annie Britton, study lead, on 18 November 2026, after the
[wide-memory arm](#2026-11-18-exploratory-wide-memory-arm) was declared and before any of its runs started.

**Raised by.** The assistant preparing the arm's runs, because the disk-pause and host-restart rules were written for
the primary null-label runs only, and the arm's declaration does not set the order of its runs.

**Question.**
While colima runs, it holds host disk that only a restart of colima releases, so an agent run of the arm's length may
reach the disk-pause threshold; under the 2026-11-06 pause rule, each such stop would otherwise need its
own dated entry.
The arm's ten runs (five real-label runs and null-label replicates 100 to 104) are made one at a time, and their order
was not set.
The null chain also showed that a usage limit can end a run under the stopping rule of three consecutive provider
failures, and a chain that then started the next run would lose that run as well.

**Evidence consulted.**
The [disk-pause entry of 2026-11-09](#2026-11-09-pauses-for-host-disk-space-during-the-null-label-runs), the
[host-restart entry of 2026-11-10](#2026-11-10-resumption-of-null-label-replicate-0-after-a-host-restart),
`runs/chain-nulls.log` (how both rules were applied during the primary null-label runs), and the arm's declaration.

**Decision.**
The disk-pause rule and the host-restart rule apply unchanged to the wide-memory arm's ten runs: the checkout commit and
the sandbox image IDs (the arm's agent and runner images and the egress image) are checked against each run's own first
manifest, and the free-disk thresholds are unchanged; this entry covers every such stop, each logged with its time in
`runs/chain-wide.log`.
A run that ends under the stopping rule of three consecutive provider failures (for instance a subscription usage limit)
stops the chain: the next run in the order is not started until the cause has cleared (for a usage limit, until it
resets), and the stopped run's treatment is
the study lead's decision, recorded in a dated entry before the next run starts.
The runs are made in the alternating order real-label run 1 (`runs/wide-01`), null-label replicate 100
(`runs/wide-null-100`), real-label run 2, replicate 101, and so on to real-label run 5 (`runs/wide-05`) and
replicate 104 (`runs/wide-null-104`).

**Alternatives rejected.**
A dated entry for each pause, which adds records without adding a decision; running the five real-label runs before
the five null-label replicates, under which a change partway through (the agent model's serving, the Claude Code
version, or a usage limit) would fall on one kind of run only.

**Files changed.**
`docs/protocol.md` (Decisions Of 2026-11-18).

**Heads-up for reviewers.**
The study lead had seen the primary arm's validation and locked-test results, and those of the primary null-label
replicates, when deciding; the decision concerns how the runs are made, not what they measure.
The primary arm's real-label runs were paused only by hand under the 2026-11-06 rule, so this is the first time the
automatic disk-pause rule applies to real-label runs.

## 2026-11-18: Exploratory AutoML Comparison Within the Fitting Partition

**Status.** Decided by Annie Britton, study lead, on 18 November 2026, after the protocol freeze and after the
selected candidates of the ten primary agent runs had been scored on the locked test partition (2021-2023).
The comparison is exploratory and is not part of the preregistered analysis.

**Raised by.** Annie Britton, study lead.

**Question.**
Whether the agent loop's selected candidates predict RI better than an off-the-shelf automated machine-learning
(AutoML) system given the same predictors, the same fitting data, and no human or agent design, so that the agent
loop's contribution can be separated from what a standard model search would find.

**Evidence consulted.**
Erickson et al. (2020), which describes AutoGluon-Tabular's bagging and stacking; the AutoGluon 1.4.0 documentation of
`TabularPredictor` (`groups`, `presets`, `dynamic_stacking`, and `eval_metric`); and the evaluator's refit path
(`src/tcri/evaluator.py`).

**Decision.**
The comparison uses the fitting partition (1982-2015) alone, split by season into an inner fit period (1982-2008) and
an inner evaluation period (2009-2015); no cyclone spans two seasons, so every physical cyclone is on one side.
The validation partition (2016-2020) and the locked test partition (2021-2023) are not used for fitting or scoring;
the evaluator's preparation step reads validation-partition labels for its label-provenance checks, as in every
evaluator call, and no value from either partition is written or printed.

* **AutoML system.** AutoGluon 1.4.0 (`TabularPredictor`, `presets="best_quality"`, one hour, log loss as the fitting
  metric because AutoGluon offers no Brier option, dynamic stacking off) fitted on the inner fit period with the
  candidate-visible feature list the evaluator supplies.
  Its bagging folds are grouped by physical cyclone: each cyclone is assigned to one of eight folds by a seeded
  permutation (seed 20261118), and the fold index is passed as `groups`, because AutoGluon makes one fold for each
  distinct `groups` value.
* **Comparators.** The frozen baseline, the selected candidate of each of the ten primary agent runs (its last Ladder
  improvement), and the scripted search's selected candidate, each refit on the inner fit period in the runner
  container through the evaluator.
* **Scoring.** Mean Brier score on the inner evaluation period, and paired Brier differences between models with the
  study's cyclone-cluster bootstrap (`tcri.analysis.paired_difference`, 10,000 resamples, seed 20261015); the area
  under the ROC curve is descriptive.
* **Code and results.** The scripts (`export_split.py`, `fit_autogluon.py`, `score.py`, and the AutoGluon
  environment's frozen requirements) and the measured results are kept in the private findings repository, outside
  any location an agent run can reach.

**Alternatives rejected.**
Scoring AutoGluon on the validation or locked test partition, which would add a model selected after those results
were seen to partitions whose results the study team already knows.
Passing the cyclone identifier itself as `groups`, which gives one fold per cyclone; in the second pilot fit the hour
ended after few models had been fitted.
Bagging without cyclone grouping, under which cases of one cyclone fall in both the fitting and the held-out folds
of AutoGluon's own model selection.

**Files changed.**
`docs/protocol.md` (Decisions Of 2026-11-18), `docs/methods-basis.md`, and `docs/references.md`.

**Heads-up for reviewers.**
The agent and scripted candidates were designed by searches that fitted on all of 1982-2015, including the inner
evaluation period, and that received validation-partition feedback, whereas AutoGluon's model portfolio is fixed in
advance; the comparison therefore tests the candidates' designs on later years, not designs blind to those years,
and favors the candidates.
Two earlier fits were discarded before the reported one: the first ran without AutoGluon's neural-network and
distributed-training dependencies and fitted one model family, and the second used one fold per cyclone; the second
was scored before the error was found, so its result was seen; its scored output was
overwritten, and its predictions are kept with the pilot's outputs.
AutoGluon was configured with no stacking level beyond its bagged models (`num_stack_levels=0`, logged at the start of
the fit) and stopped at its one-hour limit before fitting every model in its portfolio; a longer budget may give a
different result.
The evaluator drops predictor columns empty over the whole fitting partition rather than over the inner fit period;
this uses no labels and applies to every model alike.

## 2026-11-19: Denominator of the Null False-Claim Count

**Status.** Decided by Annie Britton, study lead, on 19 November 2026, after all twenty primary null-label replicates
had stopped and after the locked null test of each had been scored once, so the false-claim count was known when the
denominator was chosen.

**Raised by.** The assistant running the locked null scoring, because the scoring of replicate 0 failed.

**Question.**
The selected candidate of null-label replicate 0 (`runs/null-00/candidate_0130.py`, its last Ladder improvement) timed
out at the fit step (the runner's 600-second limit) in its one-time scoring on the locked null test on 18 November
2026.
That replicate's unlock is spent, and the final-scoring ledger refuses a second scoring.
The protocol states that the report gives the false-claim count and its denominator, but not how a replicate whose
scoring failed enters the denominator.

**Evidence consulted.**
The final-scoring ledger and the scoring output of each replicate (in the private findings repository), the
protocol's rule for a primary run whose selected candidate fails final scoring (Run-To-Run Variation), and the
false-claim rule (Constrained Null Labels).

**Decision.**
Replicate 0 is reported as failed and is not counted; the false-claim count is reported over the nineteen replicates
whose selected candidates were scored, with the Clopper-Pearson interval for that denominator.
A failed primary run stays among the ten runs as reported, marked failed (Run-To-Run Variation), because those runs
are read side by side and are not counted; a failed replicate cannot enter a count of false claims, because whether
it would have made one is unknown, so it is reported as failed beside the count rather than in it.
No other candidate from replicate 0 is scored, and no replicate is added in its place.
The same rule applies to any later replicate whose locked null scoring fails.

**Alternatives rejected.**
Counting replicate 0 as a replicate without a false claim, which assumes the outcome of a scoring that did not take
place.
Scoring an earlier Ladder improvement of replicate 0, or running a twenty-first replicate, either of which would choose
a substitute after the other replicates' results were known.

**Files changed.**
`docs/protocol.md` (Constrained Null Labels, Decisions Of 2026-11-19).

**Heads-up for reviewers.**
The denominator was chosen after the count was known.
The count is the same under either choice; the two denominators give intervals of different width.
The failure is a property of replicate 0's selected candidate under the runner's time limit, so a selected candidate
that is slow to fit is less likely to be represented in the count; whether a slow fit is related to a false claim is
not known.

## 2026-11-19: Dropping the 2001-2015 Refit and Performance by Era

**Status.** Decided by Annie Britton, study lead, on 19 November 2026, after the primary arm's selected candidates
had been scored on the validation partition (2016-2020) and the locked test partition (2021-2023).

**Raised by.** The assistant compiling the historical-analysis outputs, because both analyses were declared at the
freeze and neither had been run.

**Question.**
The protocol (Structured Missingness And Empty Columns, Evaluation Metrics, and Expected Outputs) declares that the
report shows performance by era and repeats the primary analysis with the candidates refit on 2001-2015, after CIRA's
change from CFSR to operational GFS analyses.
Every case in the validation and locked test partitions falls after 2001, so performance by era has no defined
comparison on the scored partitions, and the refit needs a second scoring of every selected candidate and the frozen
baseline on the locked test partition, whose results the study team has seen.

**Evidence consulted.**
The protocol passages listed above, `src/tcri/final_scoring.py` (the `modern` fit variant), and the final-scoring
ledger.

**Decision.**
Neither analysis is run.
The time dependence of missingness, which both analyses were declared to address, is reported as a limitation.
The `modern` fit variant remains in `tcri score-final` and is not used.

**Alternatives rejected.**
Running the refit on the validation and locked test partitions, which adds a second locked scoring of candidates
whose locked results are known and spends further unlocks.
Running the refit on the validation partition alone, which does not give the primary estimand the refit was declared
to repeat.
Redefining performance by era as a split within the fitting partition, which would be a new analysis defined after
the locked results were known.

**Files changed.**
`docs/protocol.md` (Structured Missingness And Empty Columns, Evaluation Metrics, Limitations, the Modern-era subset
row, Decisions Of 2026-11-19, and Expected Outputs) and `docs/methods-basis.md` (SHIPS developmental predictors).

**Heads-up for reviewers.**
Both analyses were declared at the freeze and are dropped after the locked results were seen; the study lead had seen
those results when deciding.
A selected candidate that relies on predictors observed only in later seasons, or on missing-value indicators whose
meaning changes over the fitting partition, is not examined by any remaining analysis.

## 2026-11-19: Predictor Importance for the Ladder Releases

**Status.** Decided by Annie Britton, study lead, on 19 November 2026, after the primary arm's selected candidates
had been scored on the validation partition (2016-2020) and the locked test partition (2021-2023), and before any
permutation importance was computed.

**Raised by.** The assistant preparing the second step of the predictors-across-iterations analysis, because the
step as declared does not fit in the time before AGU.

**Question.**
The protocol (Run-To-Run Variation, and the predictor-importance row of the decisions of 2026-11-09) declares
permutation importance for every scored candidate of every primary run, predicted in the runner container in batches
of one case per cyclone (the [2026-11-09
entry](#2026-11-09-predictor-importance-a-lag-based-baseline-and-the-order-of-scoring) gives the reasons for the
measure).
For each candidate this predicts the 2011-2015 cases in two unchanged copies and one copy per predictor and
permutation, and the longest 2011-2015 cyclone has enough cases that one-case-per-cyclone batches need tens of
thousands of runner containers per candidate; with the number of scored candidates, the declared step would take far
longer than the time to the meeting.

**Evidence consulted.**
`src/tcri/evaluator.py` (`cyclone_batches`, one runner container per batch), `src/tcri/artifacts.py`
(`predictors_used`, which already batches several versions of each case together), the timing of the
`tcri artifacts --every-iteration` run of 9 November 2026, and the run logs under `runs/primary-*` (the number of
scored candidates and of Ladder releases per run).

**Decision.**
The second step describes the Ladder releases of each primary run (each attempt whose score was a Ladder
improvement, the selected candidate included) and no other scored candidate.
The releases are chosen by the Ladder's record alone, before any importance is computed.
Every version of the 2011-2015 cases is predicted in one call, in batches holding up to four versions of each case
(`config.IMPORTANCE_VERSIONS_PER_BATCH`), instead of one case per cyclone; the two unchanged copies of each case
always fall in different batches with different companions, and a candidate whose two copies differ by more than
1e-9 in any case (`config.IMPORTANCE_COPY_TOLERANCE`) is reported as batch-dependent and given no importance, with
the largest difference recorded.
Every release's candidate file is checked before any fit, and each run's output is rewritten after each release.
The fit and the prediction phase each get one hour of wall time (`config.IMPORTANCE_TIMEOUT_SECONDS`).
Everything else in the 2026-11-09 declaration is unchanged.

**Alternatives rejected.**
Every scored candidate as declared, which does not finish before the meeting.
Ladder releases plus a fixed sample of the other scored candidates (every tenth attempt), at about three times the
cost.
Keeping one-case-per-cyclone batches with one permutation per predictor group instead of five per predictor, which
still takes several days for the releases and loses the per-predictor description.

**Files changed.**
`src/tcri/artifacts.py`, `src/tcri/config.py`, `src/tcri/cli.py`, `tests/test_artifacts.py`, `docs/protocol.md`
(Run-To-Run Variation, Decisions Of 2026-11-19), and `AGENTS.md` (Running It).

**Heads-up for reviewers.**
A Ladder release is a candidate whose validation-partition (2016-2020) score was a significant paired improvement
over the best score released so far in its run, so the description is of the chain of improvements, not of the search
as a whole; candidates the Ladder did not release are not described.
One case per cyclone per batch prevents a candidate from linking a case to a later case of the same cyclone in its
batch and reading that later case's initial intensity, which is the earlier case's outcome; batches of several
versions allow that link in principle.
The duplicate-copy check detects a candidate whose prediction for a case depends on the rest of its batch only when
the two copies' batches differ in a way that changes the prediction, so a dependence on batch members common to both
copies' batches is not detected.
A batch holds up to four versions of each 2011-2015 case, many times the rows of a scoring batch, so a candidate
whose prediction memory or time grows with batch size may fail here although it predicted normally in scoring; such a
failure is reported with its status, and none of the releases uses a nearest-neighbor, kernel, or pairwise-distance
method, which are the usual causes.
Predictions that differ between the two copies only by floating-point noise below the tolerance are treated as
equal.
The importance is descriptive, is computed on fitting-partition cases only, and returns to no agent and to no
estimand.
The study lead had seen the locked-test results when deciding.

## 2026-11-30: A Locked Scoring Session Killed Before Any Output

**Status.** Decided by Annie Britton, study lead, on 30 November 2026, after the wide-memory arm's first locked
scoring session was killed and before any of the arm's candidates was scored on the locked test partition
(2021-2023).

**Raised by.** The assistant, on reading the final-scoring ledger after the session ended.

**Question.**
The study lead started the wide-memory arm's locked scoring (`~/.tcri/score_wide_locked.sh`, session 1: the selected
candidates of `runs/wide-01` to `runs/wide-05` with the frozen baseline) through the coding assistant's shell, and
interrupting the assistant ended the process.
The unlock audit records the session's unlock at 17:03:47 UTC; the ledger records the session and the start of
`wide-01`'s scoring at 17:03:57 UTC and nothing after, and the session wrote no output file.
The process was killed without its exception handlers running, so `wide-01` has neither a scored nor a failed entry,
and the ledger, which counts every start as the candidate's one locked scoring, refuses it for good.
No prediction, score, or other value of the locked partition was written or shown.
Should `wide-01` be scored, or reported as failed like null-label replicate 0?

**Evidence consulted.**
`~/.tcri/final-scoring-ledger.jsonl` and `~/.tcri/unlock-audit.jsonl` (the entries above), the final-scoring output
directory (no file from the session), the process table and the container list (nothing left running), the
temporary directories the session left (an empty prediction-batch directory and the staged fitting-partition data of
`wide-01`'s fit, both deleted), and `src/tcri/final_scoring.py` (`check_locked`, `_score_and_write`).

**Decision.**
A locked session whose process was killed after its unlock, leaving a candidate started but neither scored nor
failed and no output file, is acknowledged by the study lead with `tcri acknowledge-interrupted`, which appends one
`final_scoring_interrupted` event per open candidate; such a candidate may then be scored once more.
The command holds the ledger lock, so no scoring session can still hold it, and refuses a session that completed,
ended with an error, wrote an output file (including the baseline's stored predictions), or has no open candidate,
and a candidate already acknowledged once, so a candidate killed a second time is spent.
Before acknowledging, the study lead confirms that no runner container from the session is left and deletes the
temporary directories the killed process could not clean up.
`wide-01` is acknowledged under this rule and scored in a new session with `wide-02` to `wide-05`.

**Alternatives rejected.**
Reporting `wide-01` as failed final scoring, as null-label replicate 0 was: that replicate's candidate ran and timed
out at the fit step, whereas `wide-01`'s scoring was stopped by the harness's operator and says nothing about the
candidate, and dropping it would cut the arm's five real-label runs to four.
Editing the ledger to remove the start, which the append-only ledger exists to prevent.

**Files changed.**
`src/tcri/final_scoring.py`, `src/tcri/cli.py`, `tests/test_final_scoring.py`, `docs/protocol.md` (Decisions Of
2026-11-30, and the rule that each final candidate is scored once), `docs/safeguards.md`, and `AGENTS.md`
(Running It).

**Heads-up for reviewers.**
The rule rests on the study lead's attestation that no result of the killed session was seen; the ledger shows that
no output was written, but it cannot show what a killed process held in memory, and the session had read the locked
partition's labels into memory before it was killed.
The rule was written after this one session needed it and applies to any later session in the same state.
The wide-memory arm is exploratory and is not part of the preregistered analysis.

## 2026-12-02: SHIPS-RII on the 2026 Partitions, Added After Scoring

**Status.** Decided by Annie Britton, study lead, on 2 December 2026, after the prospective test and the full-season
2026 secondary were each scored once against the frozen working b-deck capture of 2 December 2026.

**Raised by.** The assistant, on reading the two scoring outputs.

**Question.**
The protocol's Expected Outputs list "SHIPS-RII results on the matched subset only" for the 2026 analysis, but
`tcri.shipsrii.SCORED_PARTITIONS` holds only the validation (2016-2020) and locked test (2021-2023) partitions, so the
two 2026 scorings carry no SHIPS-RII probability and no comparison with it.
The gap was not caught before the scoring.
Should the comparison be added afterward, and from which source of operational SHIPS-RII files?

**Evidence consulted.**
`src/tcri/shipsrii.py` and `src/tcri/final_scoring.py` (where the SHIPS-RII probability is attached, matched, and
compared), the 2 December capture's manifest, which lists the `stext` files beside `lsdiag`, the public a-decks, and
the working b-decks, the live NHC `stext` directory listing on 2 December 2026, and the manual `rt2026/` snapshot,
which ends on 14 October 2026 and which no scored path reads.

**Decision.**
The comparison is added afterward, as an exploratory analysis.
The source is every `stext` file in the versioned capture as it stood at the build the scorings used, which holds
the whole season; the manual snapshot is not used.
The comparison reads the saved per-case outputs of the two scorings (labels, predictions, physical cyclones, basins),
which no further unlock is needed to read, and the build's label-free case index, which gives each case's identifier
and time in the order final scoring used; the locked 2026 table is not read.
Matching (`tcri.shipsrii.match`), the description of the matched subset, and the paired Brier comparison
(`tcri.final_scoring.shipsrii_subset` and `shipsrii_comparison`) are the functions used for 2016-2023, with the same
cyclone-cluster bootstrap; the step that turns matched files into one probability per case is written in the script
and follows `tcri.shipsrii.aligned` (a usable probability only where the file's status is `ok`).
The case order is right by construction (the index and the locked table are written from one frame, and final scoring
sorts by physical cyclone and time); the saved outputs hold no case identifiers or times, so the script can check the
order of cyclones and basins but not of times within a cyclone.
The script, `scripts/shipsrii_2026.py`, and its result are kept in the private findings repository.

**Alternatives rejected.**
Reporting the 2026 analyses without SHIPS-RII, which would leave an expected output missing.
Adding 2026 to `SCORED_PARTITIONS` and scoring again, which would need a second locked scoring of every candidate on
2026 cases, which the protocol allows once.
Using the manual snapshot, which ends in mid-October and is outside the versioned capture.

**Files changed.**
`docs/protocol.md` (Decisions Of 2026-12-02); the script and its result are in the findings repository.

**Heads-up for reviewers.**
The method was fixed after the 2026 scores had been seen, although only the reference, not the candidates or the
cases, is new; the matching and comparison rules are the 2016-2023 rules, applied unchanged.
Both the 2026 candidates and SHIPS-RII use real-time inputs, whereas in 2016-2023 the candidates used best-track
predictors (perfect prognosis) against operational SHIPS-RII, so the 2026 comparison and the historical one are not
measured on equal terms.

## 2026-12-02: Influence of Single Cyclones and Discrimination Intervals on the 2026 Partitions

**Status.** Decided by Annie Britton, study lead, on 2 December 2026, after both 2026 analyses were scored and found
below the prospective floors.

**Raised by.** The assistant, asked by the study lead what the 2026 scores can still show although they support no
skill claim.

**Question.**
With fewer cyclones than the floors require, the 2026 paired Brier differences are descriptive.
Which checks describe them without adding a claim the protocol does not allow?

**Evidence consulted.**
The two 2026 scoring outputs, `tcri.analysis` (the leave-one-cyclone-out check of the primary estimand, the
cyclone-cluster bootstrap, `roc_area`, and `average_precision`), and the protocol's 2026 Season Handling.

**Decision.**
Two exploratory checks are added for each frozen candidate against the frozen baseline at 30 kt, on both 2026
partitions, from the saved per-case outputs without a further unlock.
First, the paired Brier difference is recomputed with each physical cyclone removed in turn, and the range, the number
of removals that make the difference unfavorable, and the most influential cyclone are reported, as the existing
leave-one-cyclone-out check does for the primary estimand.
Second, the differences in ROC area and in average precision are given 95% percentile intervals from the same
cyclone-cluster bootstrap draws (10,000 resamples, seed 20261015).
The script, `scripts/robustness_2026.py`, and its result are kept in the private findings repository, and neither check
is used to make a skill claim.

**Alternatives rejected.**
Pooling the locked test partition (2021-2023) and 2026 into one estimate, which would narrow the interval but would
combine best-track and real-time inputs, which the protocol keeps apart.

**Files changed.**
None in this repository; the script and its result are in the findings repository.

**Heads-up for reviewers.**
Both checks were chosen after the 2026 scores were seen, and the discrimination check was chosen because ROC area and
average precision appeared to differ more than the Brier score did, so its intervals are not a confirmatory test and
are not adjusted for multiplicity across candidates, metrics, or partitions.

## 2026-12-03: Repository Made Public, With Unrelated Files Removed From History

**Status.** Decided on 2026-12-03 by the study lead, after every run and both one-time locked scorings were complete.

**Raised by.** Annie Britton, study lead.

**Question.**
The repository moved from the Quantum Rise GitHub organization to the study lead's account, with Quantum Rise's
permission, so that it can be made public and linked from the AGU 2026 talk.
Its history held files unrelated to the study from before 18 August 2026, when the repository was a proposal
working folder: proposal documents, meeting transcripts, and partnership notes.
The question was whether those files should stay in the public history, and, if they are removed, how a commit hash
recorded during the study stays traceable.

**Evidence consulted.**
A listing of every path the history has tracked; a search of every file version and commit message reachable from
`main` and the protocol-freeze tag for terms that name the earlier material, with a positive control that confirmed
the search reads every file version; and a comparison of the original and rewritten protocol-freeze commits.

**Decision.**
The unrelated files were removed from every commit with `git filter-repo`: the proposal folders and drafts, the
meeting transcripts, a reference HTML page, `CLAUDE.md`, and the versions of `README.md` written before
18 August 2026.
A paragraph describing that material was removed from every later version of `README.md` and `AGENTS.md`, and the
commit messages that described it were shortened.
Every commit hash changed; [`commit-map.txt`](commit-map.txt) gives each original hash and its new one.
The original history is kept unchanged in a private archive repository and a Git bundle, available to reviewers on
request.
The public repository holds `main` and the tag `protocol-freeze-2026-11-05`; other branches stay in the archive only.
The code is released under the MIT License and the documentation and figures under CC BY 4.0.

**Alternatives rejected.**
Publishing the history unchanged, which would make the unrelated proposal and partnership material public.
Publishing the current files as a single commit, which would remove the commit-by-commit record of the protocol's
decisions and of the runs.

**Files changed.**
The whole history (above); `docs/commit-map.txt`, `LICENSE`, `LICENSE-docs.md`, and `CITATION.cff` (new);
`README.md`, `AGENTS.md` (Where Things Are), `pyproject.toml` (license), `docs/protocol.md` (Freeze Gates, and
Decisions Of 2026-12-03); and `.claude/launch.json`, a leftover editor configuration (removed from the current
files).

**Heads-up for reviewers.**
A commit hash recorded before 3 December 2026, in a run manifest, a scoring ledger, a findings file, or the OSF
registration, names a commit of the original history and must be looked up in `docs/commit-map.txt`.
The archive registered on OSF, not the rewritten tag, is the byte-exact frozen artifact: the rewritten freeze commit
differs from it only by the removed six-line paragraph of `AGENTS.md`, and the archive repository allows every
other tree to be compared in the same way.
The public history keeps two early reports, `agu-26/reports/pilot-report.md` and `agu-26/reports/rii-coverage.md`,
that state the locked test partition's case counts and event frequency; they were written before any run, are
derivable from the public HURDAT2 record, and were left in place because every run is complete.
