# Methods Basis

Every method this study uses outside the agent itself, the published support for it, whether that support covers our specific use, and what changes before the protocol freezes.

Checked 2026-10-14.

Status labels:

* **Supported**: a peer-reviewed source supports the method as we use it.
* **Partial**: a peer-reviewed source supports the method, but our use differs in a way that must be stated.
* **Convention**: operational practice documented by NHC, CIRA, or NOAA rather than a journal; adequate when labeled as such.
* **Choice**: a local design decision with no direct precedent; it needs a stated reason, not a citation.

## Target And Labels

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Rapid-intensification threshold | Max wind rises at least 30 kt in 24 h, Atlantic and eastern Pacific | Kaplan & DeMaria 2003; Kaplan, DeMaria & Knaff 2010; Alet et al. 2026; Allen et al. 2026 | Partial | Kaplan & DeMaria 2003 derived it from the Atlantic only, 1989-2000, as approximately the 95th percentile; Kaplan et al. 2010 place 30 kt at the 94th percentile in the Atlantic and the 92nd in the eastern Pacific. Write "the conventional 30 kt in 24 h threshold", not "the 95th percentile". Alet et al. 2026 verify the RI forecasts of an operational AI weather model (WeatherNext Cyclones) against the same definition, with precision-recall curves and a reliability diagram, against deterministic numerical models but not SHIPS-RII. Allen et al. 2026 (preprint) use the same definition for AIFS-TC, a correction to ECMWF's AIFS-Single intensity forecasts built by a coding agent under a domain scientist's direction, and report intensity error on RI cases rather than an RI probability. |
| Probabilistic target | Probability of rapid intensification | Kaplan et al. 2010; Kaplan et al. 2015; Rozoff & Kossin 2011 | Supported | Operational RII is probabilistic and verified with the Brier skill score. |
| Labels from final best track | HURDAT2 is the sole label source | Landsea & Franklin 2013 | Supported | Carries 8-14 kt per-fix intensity uncertainty; 25 and 35 kt sensitivity analyses are reported. Most eastern-Pacific intensities are satellite-based (DeMaria & Kaplan 1999). |
| Working versus final labels | Score 2026 on working b-decks, then final best track | Slocum et al. 2026 | Supported | Only 29-38 percent of cases have consistent real-time and postseason intensity during extreme intensity change, so rapid-intensification cases are the least stable labels. |
| Synoptic initializations only | 00, 06, 12, 18 UTC | NHC HURDAT2 format documentation; SHIPS 6-hourly cycle | Convention | Non-synoptic best-track entries are placed at landfalls and intensity maxima, so including them would bias outcomes. |

## Predictors And Provenance

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| SHIPS developmental predictors | CIRA developmental files, 1982-2023 | DeMaria & Kaplan 1994, 1999; DeMaria et al. 2005; CIRA predictor documentation (2 Oct 2023) | Supported | The analysis source changes in 2001, inside the fitting partition; recent years were built with preliminary best tracks. The era analysis declared for both was dropped and neither is analyzed; both are reported as limitations ([`decision-log.md`](decision-log.md#2026-11-19-dropping-the-2001-2015-refit-and-performance-by-era)). |
| Excluding positive-lead columns | t=0 values, the infrared records before t=0, and best-track intensity 6 and 12 h before t=0 | DeMaria et al. 2005, section 2d | Supported | Verbatim: SHIPS "utilizes a 'perfect prog' approach … where the predictors are calculated from analyses along the best-track positions in the dependent sample … but applied using the NCEP global model along a forecast track in real time." Positive leads are therefore future information historically and a different quantity in real time. |
| Real-time versus developmental provenance | Prospective inputs differ from historical | DeMaria et al. 2005, sections 2b and 2d; Kaplan et al. 2015 | Supported | Real-time SHIPS uses the previous NHC track forecast, position-corrected, and GFS forecast fields. |
| t=0-only allowlist | No forecast-period averages | DeMaria et al. 2005 | Choice | Stricter than the operational RII, which averages over t=0 to t+24 h. Justified by the perfect-prog statement; it is why the SHIPS-RII comparison is not like for like. |
| Leakage categories | Positive-lead exclusion, allowlist review, temporal-leakage test, cyclone grouping | Kapoor & Narayanan 2023; Kaufman et al. 2012 | Supported | Kapoor & Narayanan's illegitimate-feature, temporal, and non-independence categories map onto these four controls. Cite Kaufman et al. at the journal DOI. |

## Population

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Numbered cyclones; no invests; no `80`-`89` | Primary population | ATCF and NHC format documentation | Convention | Cite the format documents for the number ranges, not Sampson & Schrader 2000, which does not define them. |
| Tropical status at initialization | `TD`, `TS`, `HU` | Kaplan & DeMaria 2003 | Partial | Matches Kaplan & DeMaria 2003; the operational RII and Kaplan et al. 2015 include subtropical cases, so the SHIPS-RII matched subset differs in population. |
| Initial over water and no land crossing | Position-only: center over land at t=0, or over land more than 1 h of the window, against Natural Earth 1:10m land | Kaplan & DeMaria 2003; DeMaria et al. 2005; Kaplan et al. 2010 | Partial | Follows the one-hour tolerance of Kaplan & DeMaria 2003 but not their window from t-12 h, to keep the case sample as large as possible, and deliberately omits their stage condition, which conditions on the outcome. `tcri prepare` prints the number of cases the rule removes from each partition. |
| Excluding central-Pacific initializations | Scope | None | Choice | Kaplan et al. 2010 fold 140-160°W into their eastern-Pacific sample; state the exclusion as a scope decision. |
| Basin of a duplicated crossing case | Keep the record for the basin the centre is in at initialization, from the per-fix IBTrACS `BASIN` | IBTrACS v04 technical documentation (NOAA NCEI, not peer reviewed); NHC annual forecast verification reports for the 2016 and 2022 seasons (Cangialosi 2017, 2023) | Convention | IBTrACS assigns basin per fix and changes it only when a storm emerges over the opposite ocean; NHC verifies each identifier separately. The SHIPS, LGEM, and RI development papers read in full build per-basin samples without describing crossers. Decided 2026-10-27. |
| Physical-cyclone identity | Merge cross-basin identifiers within 150 km; review to 500 km; never merge within a basin | Knapp et al. 2010; Gahtan et al. 2024 | Supported | The mapping agrees with IBTrACS `SID` for every Atlantic and eastern-Pacific identifier, 1982-2023, apart from the one merge made on domain review (`tcri check-identity`; see [`protocol.md`](protocol.md#cyclone-identity)). |

## Partitions

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Chronological partitions | Fit 1982-2015; validation 2016-2020; locked test 2021-2023; prospective 2026 | Tashman 2000; Cerqueira, Torgo & Mozetič 2020; Alet et al. 2026 | Supported | Cerqueira et al. find out-of-sample holdout best for non-stationary series. Tashman favors multiple origins; a single split is defensible for an adaptive-reuse study but is a stated limit. Alet et al. froze every design choice on a 2022 validation year, then scored 2023-2025 with the model retrained through the end of the preceding year, the same freeze-then-test order applied to a tropical cyclone model. |
| One cyclone, one partition | Grouping by physical cyclone | Roberts et al. 2017 | Supported | Block wherever dependence exists. |
| 2026 handling | Prospective test plus full-season secondary | See [`protocol.md`](protocol.md) | Choice | Floors from the fitting-period subsampling simulation. |

## Metrics And References

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Brier score | Primary metric | Brier 1950 | Supported | |
| Proper scoring; why reweighting hurts | Raw probabilities scored; rebalanced candidates penalized | Gneiting & Raftery 2007 | Partial | Properness is proved there; the reweighting consequence is our derivation and should be presented as one. |
| Fixed climatology reference by basin | Frozen fitting-period base rate | Kaplan et al. 2010; Kaplan et al. 2015; Mason 2004 | Supported | Stricter than Kaplan et al. 2010, who used sample climatology. Mason 2004: an unskilled forecast that departs from climatology has negative expected skill, so read negative skill with care. |
| Brier skill score | Descriptive only | Bradley, Schwartz & Hashino 2008 | Supported | A ratio estimator, biased for rare events in small samples, so inference uses the paired Brier difference. Weigel et al. 2007 concerns ensemble size and is not cited for this. |
| Calibration by bin | Reliability diagram and decomposition | Murphy 1973; Murphy & Winkler 1977, 1987; Bröcker & Smith 2007 | Partial | Consistency bars computed by resampling whole cyclones; bin edges frozen before outcomes are viewed. |
| ROC area secondary | Discrimination only | Mason & Graham 2002 | Supported | ROC area equals the Mann-Whitney statistic and ignores calibration. |
| Precision-recall | Reported with event rate | Saito & Rehmsmeier 2015; Davis & Goadrich 2006 | Supported | The no-skill baseline equals the base rate; never compare PR areas across partitions without it. Use average precision, not linear interpolation. |
| Pooling across varying base rates | Report by basin and season | Hamill & Juras 2006 | Supported | Pooling samples with different event frequencies inflates apparent skill. |
| Matched subset for SHIPS-RII | Homogeneous comparison | NHC verification reports (Franklin 2009 onward) | Convention | NHC defines a homogeneous comparison as one over identical forecast cycles. Report the subset's event rate beside the full population's. Framed as operational guidance, not a peer baseline. |

## Uncertainty

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Paired resampling | Candidate minus reference on the same cases | Hamill 1999; Aberson & DeMaria 1994 | Supported | Hamill aggregates to an independent unit before resampling; the physical cyclone is ours. |
| Resampling by physical cyclone | Primary interval method | Field & Welsh 2007; Wilks 2010; Aberson 2021 | Supported | Wilks 2010: serial dependence widens Brier sampling distributions, more so for accurate rare-event forecasts. Aberson 2021: forecasts become independent only about 12-24 h apart, and consecutive cases here share 18 of 24 outcome hours. |
| Few clusters | Locked test and prospective cyclone counts | Cameron & Miller 2015; Cameron, Gelbach & Miller 2008 | Partial | Cameron & Miller (2015) describe cluster-robust inference as unreliable with few clusters, which "may range from less than 20 to less than 50 clusters in the balanced case"; neither paper sets a minimum, so the floor of 45 cyclones was derived from the fitting-period simulation (approved 2026-10-27). Cameron, Gelbach & Miller (2008) is retained for the bootstrap with few clusters. |
| Season-level resample | Per-season table and leave-one-season-out jackknife, descriptive | None feasible | Choice | A season bootstrap is degenerate over three locked-test seasons and one prospective season. |
| Leave-one-cyclone-out check | Range, sign changes, and most influential cyclone for the primary estimand, descriptive | Askarbekuly et al. 2026 | Choice | Their rule to report a scalar score's components followed from a held-out arm difference produced entirely by one rare-class error (preprint). |
| Exact binomial interval | Null false-claim count out of 20 | Clopper & Pearson 1934; Brown, Cai & DasGupta 2001 | Supported | Conservative, consistent with the descriptive framing. Replicates must be independent; state the seed policy. |

## Comparators And Controls

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Adaptive reuse of a holdout | The study's subject | Dwork et al. 2015; Blum & Hardt 2015; Cawley & Talbot 2010; Varma & Simon 2006; Ding et al. 2026 | Supported | Cite for the problem, not the remedy; we add no noise. Ding et al. (preprint survey) list validating that a closed loop's internal metric tracks scientific validity as an open problem for autonomous research agents, and find no LLM-era system in their corpus with an externally validated in-loop check. |
| Size of adaptive overfitting in practice | Expectation-setting | Recht et al. 2019; Roelofs et al. 2019; Schneider, Bischl & Feurer 2025 | Partial | Recht and Roelofs find little pure adaptive overfitting, which motivates the baseline-differenced estimand. Schneider et al. find tuning selects a configuration worse than default in about a tenth of cases, the closest analog to the scripted arm. |
| AutoML comparator | AutoGluon fitted on 1982-2008 and scored with the candidates on 2009-2015, exploratory | Erickson et al. 2020 | Choice | A reference for what an off-the-shelf model search finds with the same predictors; bagging folds are grouped by physical cyclone, which the default random folds do not do ([`decision-log.md`](decision-log.md#2026-11-18-exploratory-automl-comparison-within-the-fitting-partition)). |
| Random-search comparator | 150 queries over a frozen family | Bergstra & Bengio 2012; Li & Talwalkar 2019 | Supported | We use it as a divergence reference, not an efficiency baseline; state that. |
| Repeated runs | Ten agent runs, all frozen before scoring | Bouthillier et al. 2021; Henderson et al. 2018; Kapoor et al. 2025 | Partial | The first two support this by analogy; Kapoor et al. address agent evaluation directly. |
| Candidate measures | Model family, lines of code, numeric literals, release iteration, and predictors used (`tcri artifacts`), descriptive | Askarbekuly et al. 2026 | Choice | Their main evidence was a recomputable count over final solution files rather than tests on three runs per arm (preprint); their count of hard-coded answer identifiers does not apply here, because candidates never see case identifiers. |
| Null labels | Twenty replicates, agent optimizes null validation | Freedman 1983; Ojala & Garriga 2010; Winkler et al. 2014 | Partial | Freedman is the direct precedent for selection on noise. The generator exchanges whole-cyclone label sequences within basin, following the exchangeability-block idea of Winkler et al.; cyclones differ in length, so blocks are not strictly exchangeable in their sense, and most reassigned sequences join parts of two donor cyclones. Grouping is by basin alone ([`decision-log.md`](decision-log.md#2026-10-27-null-label-grouping)). Published work has not applied this control to an agent loop. |
| Seeded pipeline defects | One hand-written defect per check | Jia & Harman 2011 | Partial | Call it fault seeding, not mutation testing, which measures adequacy over many mutants. |
| Validation-to-held-out shrinkage in agent loops | Expectation-setting for the agent arm | He et al. 2026; Nam et al. 2025a; Toledo et al. 2025; Hambardzumyan et al. 2026; Bertran, Roth & Wu 2026; Askarbekuly et al. 2026 | Partial | He et al. fork autoresearch and report in-loop gains overstating held-out gains by a factor of 2.0 to 2.6 by iteration 300, against a non-adaptive random-search control that holds up far better, the design of our scripted arm. Nam et al. report validation rising while test falls under target leakage. Toledo et al. and Hambardzumyan et al. (preprints) attribute the gap mostly to evaluation noise and close it with splits hidden from the agent and from selection, which our Ladder and locked test match. Bertran, Roth & Wu (preprint) find validation and holdout scores of LLM research agents tracking closely on eight datasets under score-only feedback and under one-bit feedback on whether a model beats the best so far, with gaps of 0.0 to 1.9 percentage points, and induce overfitting only with full sample-level validation access, which suggests an estimand near zero for our design, though their feedback is one bit and their tasks differ. Askarbekuly et al. (preprint) found the gap between agents closed once a held-out split was added and disclosed; our locked test is not disclosed to the agent. |
| Operational-overfitting precedent | Motivation | Kaplan et al. 2015 | Partial | Predictor selection there maximizes cross-validated skill over the entire developmental sample, a published instance of selection outside the validation loop. Not itself an overfitting result. |

## Agent Loop And Isolation

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| One editable file, fixed external evaluator | Candidate contract | Romera-Paredes et al. 2024 (FunSearch); Chan et al. 2025 (MLE-bench); Lu et al. 2026 (AI Scientist); Askarbekuly et al. 2026 | Supported | FunSearch evolves only the critical logic inside a fixed skeleton. Askarbekuly et al. (preprint) use the same contract with Claude Code and Codex and report row-level memorization when the failure report printed expected answers, which disappeared once a held-out split was added. |
| Agent isolated from ground truth; state cleared between runs | Sandbox, egress proxy, fresh container per iteration | Zhu et al. 2025 (Agentic Benchmark Checklist); Chan et al. 2025; Askarbekuly et al. 2026 | Supported | Map the [`safeguards.md`](safeguards.md#isolation) controls to the checklist's task-validity items. Askarbekuly et al. (preprint) report a run reading a sibling run's solution through a shared git worktree and Claude saving memory notes addressed to future runs, and require state isolated by construction and checks of the agent tool's own memory and configuration; here each session's CLI state is on a discarded tmpfs and the workspace holds no history. |
| Goodharting as the threat model | Why the evaluator is isolated and the locked test is scored once | Strathern 1997; Skalse et al. 2022; Manheim & Garrabrant 2018 | Supported | Regressional Goodharting (selection on a noisy validation score) is what the primary estimand measures; adversarial Goodharting (reward hacking) is what the isolation prevents. Manheim & Garrabrant, METR (2025), and Baker et al. (2025) are preprint, blog, and preprint; label them so. |
| Fresh session per iteration, deterministic history renderer | Last three attempts plus best outside the window | Romera-Paredes et al. 2024; Yang et al. 2024 (OPRO) | Choice | Both rebuild each prompt from a scored store; neither runs a multi-turn agent session. Justify as an audit control: every input the agent sees is reproducible from the log. |
| Start each iteration from the best candidate so far | Greedy | Karpathy autoresearch (code repository, 2026) | Choice | Peer-reviewed systems keep populations. Describe it as replicating the practitioner loop under study, not as an optimal search; greedy selection on validation is the setting Cawley & Talbot (2010) and Schneider et al. (2025) analyze. |
| Agent starting file | Contract-only stub predicting the fitting-period event frequency; the logistic baseline is the estimand's reference only, never shown to the agent | Aygün et al. 2026 (ERA); Lu et al. 2026 (AI Scientist); Cheng et al. 2025; Lange et al. 2025 | Partial | ERA's COVID-19 prompt gives harness-owned loading and scoring and a training-mean placeholder `fit_and_predict_fn` to replace (Supp. Table S10, printed with a published method's description injected), but gives no reason for it and no ablation; it supports the stub's form, not an unguided search. The template-free AI Scientist drops the fixed starting codebase for open-ended search. Cheng et al. and Lange et al. (preprints) each report a search staying close to a strong starting solution. No study compares a contract-only start with a working baseline on held-out data; Karpathy (2026) and He et al. (2026) start from working code. Decision recorded in [`decision-log.md`](decision-log.md#2026-10-26-agent-starting-file). |
| Score release | Parameter-free Ladder | Blum & Hardt 2015 | Partial | Their formal bound is for the fixed-step variant; the parameter-free variant is what they ran in practice. Compares against the unrounded best because Brier losses are continuous. |
| Static code check | Rejects filesystem, network, and dynamic-execution routes before execution | None | Choice | A speed bump; the container is the control. Never cite it as isolation. |
| Stop after three consecutive session failures | Run control | None | Choice | Operational: a provider limit fails every later session, and logging them measures nothing. |
| Iteration budget of 150 | Primary runs | None | Choice | Fixed by the pilot's cost measurements and the AGU schedule, not by search saturation. |

## References

Full citations for every source named here are in [`references.md`](references.md).
