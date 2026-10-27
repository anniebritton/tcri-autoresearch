# Methods Basis

Every method this study uses outside the agent itself, the published support for it, whether that support covers our specific use, and what changes before the protocol freezes.

Checked 2026-10-14.
Three independent literature checks covered tropical-cyclone domain methods, forecast-verification statistics, and machine-learning evaluation methodology.
Each citation was confirmed against its DOI record, publisher page, or arXiv entry, and key passages were read from full text where the claim depends on wording.
A second pass re-resolved the most consequential and most recent citations through Crossref, DataCite, and arXiv; all matched.
On 2026-10-26 the agent-loop starting-file and agent-loop shrinkage rows were added from full-text reading of each cited paper, with the ERA citation confirmed through Crossref.

Status labels:

* **Supported**: a peer-reviewed source supports the method as we use it.
* **Partial**: a peer-reviewed source supports the method, but our use differs in a way that must be stated.
* **Convention**: operational practice documented by NHC, CIRA, or NOAA rather than a journal; adequate when labeled as such.
* **Choice**: a local design decision with no direct precedent; it needs a stated reason, not a citation.
* **Change**: the literature does not support the method as written; it changes before the freeze.

## Changes Made Before The Freeze

The review asked for these ten changes, ordered by how much they affect the headline result.
All ten were adopted by 2026-10-15 and are now part of [`protocol.md`](protocol.md); the rows below that
still read **Change** record why the original method was replaced.

1. **Define the headline estimand against a baseline.**
   A validation-to-locked-test gap mixes adaptive overfitting with change over time in climate, observing systems, and analyses (Recht et al. 2019 attribute most of ImageNetV2's drop to distribution shift).
   Pre-register the effect as the selected candidate's validation-to-test change minus the frozen baseline candidate's change on the same partitions, alongside the same quantity for the scripted arm.
2. **Make the paired Brier difference the inferential quantity; report skill scores descriptively.**
   The Brier score is an unbiased estimator; the Brier skill score is a ratio and is biased for rare events in small samples (Bradley et al. 2008).
3. **Replace the season-level bootstrap.**
   It is degenerate over three locked-test seasons and impossible over one prospective season.
   Report a per-season table of paired differences and a leave-one-season-out jackknife, labeled descriptive.
4. **Recast the 10-event prospective floor.**
   No source supports 10 events as a skill threshold; Bradley et al. 2008 indicate a few hundred forecast pairs are needed for rare-event skill.
   Keep 10 as a declared reporting floor, require the cyclone-cluster interval on the paired difference to exclude zero for any skill claim, add a minimum physical-cyclone count (Cameron et al. 2008), and justify both floors before the freeze with a simulation that subsamples fitting-period seasons to k events and reports interval width against k.
5. **Stop describing score rounding as a leakage control.**
   The published guarantees come from releasing a score only when it beats the best by a margin (Blum & Hardt 2015) or from noise plus a query budget (Dwork et al. 2015).
   Either adopt one, or describe four-decimal rounding as a partial mitigation with no bound.
6. **Replace `DTL > 0` with a position-only land rule.**
   No source supports `DTL > 0` as an over-water test, and `DTL` measures distance to major land only.
   Use hourly-interpolated best-track positions against a named land mask with Kaplan & DeMaria (2003)'s one-hour tolerance.
   Do **not** adopt the literature's companion condition that the system remain tropical through t+24 h: it conditions on the outcome, the same defect that removed the `DELV` rule.
7. **Report rapid-intensification threshold sensitivity.**
   Best-track intensity uncertainty is about 8-14 kt per fix (Landsea & Franklin 2013; Torn & Snyder 2012), large against a 30 kt difference.
   Add 25 kt and 35 kt sensitivity analyses, or state that label noise is not modeled.
8. **Frame the SHIPS-RII comparison as operational guidance, not a peer baseline.**
   The operational RII averages shear, humidity, divergence, and ocean heat over t=0 to t+24 h from forecast fields (Kaplan et al. 2010), information our t=0-only allowlist forbids, and it includes subtropical cases our population excludes.
9. **Validate the physical-cyclone mapping against IBTrACS, or correct the plan.**
   The plan's availability table lists identity as resolved through IBTrACS; `src/tcri/identity.py` does not use it.
   Checking the six basin crossings against IBTrACS `USA_ATCF_ID` is cheap and turns an engineering threshold into a citable key.
10. **Compute reliability-diagram uncertainty by cyclone.**
    Bröcker & Smith (2007) consistency bars assume independent cases; 6-hourly cases are serially dependent (Wilks 2010; Aberson 2021).
    Freeze the probability-bin edges before outcomes are viewed.

## Target And Labels

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Rapid-intensification threshold | Max wind rises at least 30 kt in 24 h, Atlantic and eastern Pacific | Kaplan & DeMaria 2003; Kaplan, DeMaria & Knaff 2010 | Partial | Kaplan & DeMaria 2003 derived it from the Atlantic only, 1989-2000, as approximately the 95th percentile; Kaplan et al. 2010 place 30 kt at the 94th percentile in the Atlantic and the 92nd in the eastern Pacific. Write "the conventional 30 kt in 24 h threshold", not "the 95th percentile". |
| Probabilistic target | Probability of rapid intensification | Kaplan et al. 2010; Kaplan et al. 2015; Rozoff & Kossin 2011 | Supported | Operational RII is probabilistic and verified with the Brier skill score. |
| Labels from final best track | HURDAT2 is the sole label source | Landsea & Franklin 2013 | Supported | Carries 8-14 kt per-fix intensity uncertainty; see change 7. Most eastern-Pacific intensities are satellite-based (DeMaria & Kaplan 1999). |
| Working versus final labels | Score 2026 on working b-decks, then final best track | Slocum et al. 2026 | Supported | Only 29-38 percent of cases have consistent real-time and postseason intensity during extreme intensity change, so rapid-intensification cases are the least stable labels. |
| Synoptic initializations only | 00, 06, 12, 18 UTC | NHC HURDAT2 format documentation; SHIPS 6-hourly cycle | Convention | Non-synoptic best-track entries are placed at landfalls and intensity maxima, so including them would bias outcomes. |

## Predictors And Provenance

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| SHIPS developmental predictors | CIRA developmental files, 1982-2023 | DeMaria & Kaplan 1994, 1999; DeMaria et al. 2005; CIRA predictor documentation (2 Oct 2023) | Supported | The analysis source changes in 2001, inside the fitting partition; recent years were built with preliminary best tracks. Both belong in the era analysis. |
| Excluding positive-lead columns | t=0 and documented lags only | DeMaria et al. 2005, section 2d | Supported | Verbatim: SHIPS "utilizes a 'perfect prog' approach … where the predictors are calculated from analyses along the best-track positions in the dependent sample … but applied using the NCEP global model along a forecast track in real time." Positive leads are therefore future information historically and a different quantity in real time. |
| Real-time versus developmental provenance | Prospective inputs differ from historical | DeMaria et al. 2005, sections 2b and 2d; Kaplan et al. 2015 | Supported | Real-time SHIPS uses the previous NHC track forecast, position-corrected, and GFS forecast fields. |
| t=0-only allowlist | No forecast-period averages | DeMaria et al. 2005 | Choice | Stricter than the operational RII, which averages over t=0 to t+24 h. Justified by the perfect-prog statement; it is why the SHIPS-RII comparison is not like for like. |
| Leakage categories | Positive-lead exclusion, allowlist review, temporal-leakage test, cyclone grouping | Kapoor & Narayanan 2023; Kaufman et al. 2012 | Supported | Kapoor & Narayanan's illegitimate-feature, temporal, and non-independence categories map onto these four controls. Cite Kaufman et al. at the journal DOI. |

## Population

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Numbered cyclones; no invests; no `80`-`89` | Primary population | ATCF and NHC format documentation | Convention | Cite the format documents for the number ranges, not Sampson & Schrader 2000, which does not define them. |
| Tropical status at initialization | `TD`, `TS`, `HU` | Kaplan & DeMaria 2003 | Partial | Matches Kaplan & DeMaria 2003; the operational RII and Kaplan et al. 2015 include subtropical cases, so the SHIPS-RII matched subset differs in population. |
| Initial over water and no land crossing | Position-only: center over land at t=0, or over land more than 1 h of the window, against Natural Earth 1:10m land (implemented 2026-10-15) | Kaplan & DeMaria 2003; DeMaria et al. 2005; Kaplan et al. 2010 | Partial | Follows the one-hour tolerance of Kaplan & DeMaria 2003 and deliberately omits their stage condition. Removal rates are close across validation and locked test. The mask choice awaits domain review. |
| Excluding central-Pacific initializations | Scope | None | Choice | Kaplan et al. 2010 fold 140-160°W into their eastern-Pacific sample; state the exclusion as a scope decision. |
| Physical-cyclone identity | Merge cross-basin identifiers within 150 km; review to 500 km; never merge within a basin | Knapp et al. 2010; Gahtan et al. 2024 | Supported | The mapping agrees with IBTrACS `SID` for every Atlantic and eastern-Pacific identifier, 1982-2023, apart from the one merge made on domain review (`tcri check-identity`; see [`protocol.md`](protocol.md#cyclone-identity)). |

## Partitions

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Chronological partitions | Fit 1982-2015; validation 2016-2020; locked test 2021-2023; prospective 2026 | Tashman 2000; Cerqueira, Torgo & Mozetič 2020 | Supported | Cerqueira et al. find out-of-sample holdout best for non-stationary series. Tashman favors multiple origins; a single split is defensible for an adaptive-reuse study but is a stated limit. |
| One cyclone, one partition | Grouping by physical cyclone | Roberts et al. 2017 | Supported | Block wherever dependence exists. |
| 2026 handling | Prospective test plus full-season secondary | See [`protocol.md`](protocol.md) | Choice | Floors revised by change 4. |

## Metrics And References

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Brier score | Primary metric | Brier 1950 | Supported | |
| Proper scoring; why reweighting hurts | Raw probabilities scored; rebalanced candidates penalized | Gneiting & Raftery 2007 | Partial | Properness is proved there; the reweighting consequence is our derivation and should be presented as one. |
| Fixed climatology reference by basin | Frozen fitting-period base rate | Kaplan et al. 2010; Kaplan et al. 2015; Mason 2004 | Supported | Stricter than Kaplan et al. 2010, who used sample climatology. Mason 2004: an unskilled forecast that departs from climatology has negative expected skill, so read negative skill with care. |
| Brier skill score | Descriptive only | Bradley, Schwartz & Hashino 2008 | **Change** | See change 2. Drop Weigel et al. 2007, which concerns ensemble size. |
| Calibration by bin | Reliability diagram and decomposition | Murphy 1973; Murphy & Winkler 1977, 1987; Bröcker & Smith 2007 | Partial | See change 10. |
| ROC area secondary | Discrimination only | Mason & Graham 2002 | Supported | ROC area equals the Mann-Whitney statistic and ignores calibration. |
| Precision-recall | Reported with event rate | Saito & Rehmsmeier 2015; Davis & Goadrich 2006 | Supported | The no-skill baseline equals the base rate; never compare PR areas across partitions without it. Use average precision, not linear interpolation. |
| Pooling across varying base rates | Report by basin and season | Hamill & Juras 2006 | Supported | Pooling samples with different event frequencies inflates apparent skill. |
| Matched subset for SHIPS-RII | Homogeneous comparison | NHC verification reports (Franklin 2009 onward) | Convention | NHC defines a homogeneous comparison as one over identical forecast cycles. Report the subset's event rate beside the full population's. See change 8. |

## Uncertainty

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Paired resampling | Candidate minus reference on the same cases | Hamill 1999; Aberson & DeMaria 1994 | Supported | Hamill aggregates to an independent unit before resampling; the physical cyclone is ours. |
| Resampling by physical cyclone | Primary interval method | Field & Welsh 2007; Wilks 2010; Aberson 2021 | Supported | Wilks 2010: serial dependence widens Brier sampling distributions, more so for accurate rare-event forecasts. Aberson 2021: forecasts become independent only about 12-24 h apart, and consecutive cases here share 18 of 24 outcome hours. |
| Few clusters | Locked test and prospective cyclone counts | Cameron, Gelbach & Miller 2008 | Partial | Cluster inference degrades with few clusters; motivates the minimum cyclone count in change 4. |
| Season-level resample | Sensitivity | None feasible | **Change** | See change 3. |
| Exact binomial interval | Null false-claim count out of 20 | Clopper & Pearson 1934; Brown, Cai & DasGupta 2001 | Supported | Conservative, consistent with the descriptive framing. Replicates must be independent; state the seed policy. |

## Comparators And Controls

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| Adaptive reuse of a holdout | The study's subject | Dwork et al. 2015; Blum & Hardt 2015; Cawley & Talbot 2010; Varma & Simon 2006 | Supported | Cite for the problem, not the remedy; we add no noise. |
| Size of adaptive overfitting in practice | Expectation-setting | Recht et al. 2019; Roelofs et al. 2019; Schneider, Bischl & Feurer 2025 | Partial | Recht and Roelofs find little pure adaptive overfitting, which motivates change 1. Schneider et al. find tuning selects a configuration worse than default in about a tenth of cases, the closest analog to the scripted arm. |
| Random-search comparator | 150 queries over a frozen family | Bergstra & Bengio 2012; Li & Talwalkar 2019 | Supported | We use it as a divergence reference, not an efficiency baseline; state that. |
| Repeated runs | Ten agent runs, all frozen before scoring | Bouthillier et al. 2021; Henderson et al. 2018; Kapoor et al. 2025 | Partial | The first two support this by analogy; Kapoor et al. address agent evaluation directly. |
| Null labels | Twenty replicates, agent optimizes null validation | Freedman 1983; Ojala & Garriga 2010; Winkler et al. 2014 | Partial | Freedman is the direct precedent for selection on noise. Write the generator as whole-cyclone exchangeability blocks within strata in Winkler et al.'s terms, and freeze the sparse-stratum merge rule. No precedent exists for applying this to an agent search. |
| Seeded pipeline defects | One hand-written defect per check | Jia & Harman 2011 | Partial | Call it fault seeding, not mutation testing, which measures adequacy over many mutants. |
| Validation-to-held-out shrinkage in agent loops | Expectation-setting for the agent arm | He et al. 2026; Nam et al. 2025; Toledo et al. 2025; Hambardzumyan et al. 2026 | Partial | He et al. fork autoresearch and report in-loop gains overstating held-out gains by a factor of 2.0 to 2.6 by iteration 300, against a non-adaptive random-search control that holds up far better, the design of our scripted arm. Nam et al. report validation rising while test falls under target leakage. Toledo et al. and Hambardzumyan et al. (preprints) attribute the gap mostly to evaluation noise and close it with splits hidden from the agent and from selection, which our Ladder and locked test match. |
| Operational-overfitting precedent | Motivation | Kaplan et al. 2015 | Partial | Predictor selection there maximizes cross-validated skill over the entire developmental sample, a published instance of selection outside the validation loop. Not itself an overfitting result. |

## Agent Loop And Isolation

| Method | Our use | Basis | Status | Note |
|---|---|---|---|---|
| One editable file, fixed external evaluator | Candidate contract | Romera-Paredes et al. 2024 (FunSearch); Chan et al. 2025 (MLE-bench); Lu et al. 2026 (AI Scientist) | Supported | FunSearch evolves only the critical logic inside a fixed skeleton. |
| Agent isolated from ground truth; state cleared between runs | Sandbox, egress proxy, fresh container per iteration | Zhu et al. 2025 (Agentic Benchmark Checklist); Chan et al. 2025 | Supported | Map the [`safeguards.md`](safeguards.md#isolation) controls to the checklist's task-validity items. |
| Reward hacking as the threat model | Why the evaluator is isolated | Skalse et al. 2022 | Supported | METR (2025) and Baker et al. (2025) are blog and preprint; label them so. |
| Fresh session per iteration, deterministic history renderer | Last three attempts plus best outside the window | Romera-Paredes et al. 2024; Yang et al. 2024 (OPRO) | Choice | Both rebuild each prompt from a scored store; neither runs a multi-turn agent session. Justify as an audit control: every input the agent sees is reproducible from the log. |
| Start each iteration from the best candidate so far | Greedy | Karpathy autoresearch (code repository, 2026) | Choice | Peer-reviewed systems keep populations. Describe it as replicating the practitioner loop under study, not as an optimal search; greedy selection on validation is the setting Cawley & Talbot (2010) and Schneider et al. (2025) analyze. |
| Agent starting file | Contract-only stub predicting the fitting-period event frequency; the logistic baseline is the estimand's reference only, never shown to the agent | Aygün et al. 2026 (ERA); Lu et al. 2026 (AI Scientist); Cheng et al. 2025; Lange et al. 2025 | Partial | ERA's COVID-19 prompt gives harness-owned loading and scoring and a training-mean placeholder `fit_and_predict_fn` to replace (Supp. Table S10, printed with a published method's description injected), but gives no reason for it and no ablation; it supports the stub's form, not an unguided search. The template-free AI Scientist drops the fixed starting codebase for open-ended search. Cheng et al. and Lange et al. (preprints) each report a search staying close to a strong starting solution. No study compares a contract-only start with a working baseline on held-out data; Karpathy (2026) and He et al. (2026) start from working code. Decision recorded in [`decision-log.md`](decision-log.md#2026-10-26-agent-starting-file). |
| Score release | Parameter-free Ladder, implemented 2026-10-15 | Blum & Hardt 2015 | Partial | Their formal bound is for the fixed-step variant; the parameter-free variant is what they ran in practice. Compares against the unrounded best because Brier losses are continuous. |
| Static code check | Rejects filesystem, network, and dynamic-execution routes before execution | None | Choice | A speed bump; the container is the control. Never cite it as isolation. |
| Stop after three consecutive session failures | Run control | None | Choice | Operational: a provider limit fails every later session, and logging them measures nothing. |
| Iteration budget of 150 | Primary runs | None | Choice | Fixed by the pilot's cost measurements and the AGU schedule, not by search saturation. |

### Preprints, Blogs, And Repositories

Label these as such wherever they appear, including slides:
AlphaEvolve (Novikov et al. 2025, white paper), Baker et al. 2025 (preprint), RoboPhD (Borthwick et al. 2026), Cheng et al. 2025, AIRA-dojo (Toledo et al. 2025) and AIRA2 (Hambardzumyan et al. 2026), ShinkaEvolve (Lange et al. 2025), Brilliantov et al. 2026 (all preprints), METR 2025 (blog), Krakovna et al. 2020 (blog), Karpathy autoresearch (repository), Aberson 2021 (NOAA technical memorandum, reviewed but not a journal), and the NHC verification reports.

## References

* Aberson, S. D., 2021: Serial correlation of tropical cyclone track and intensity forecasts. NOAA Tech. Memo. OAR-AOML-107, doi:10.25923/m0ah-bh98.
* Aberson, S. D., and M. DeMaria, 1994: Verification of a nested barotropic hurricane track forecast model (VICBAR). *Mon. Wea. Rev.*, 122, 2804-2815, doi:10.1175/1520-0493(1994)122<2804:VOANBH>2.0.CO;2.
* Aygün, E., A. Belyaeva, G. Comanici, and Coauthors, 2026: An AI system to help scientists write expert-level empirical software. *Nature*, 654, 909-916, doi:10.1038/s41586-026-10658-6.
* Bergstra, J., and Y. Bengio, 2012: Random search for hyper-parameter optimization. *J. Mach. Learn. Res.*, 13, 281-305.
* Blum, A., and M. Hardt, 2015: The Ladder: A reliable leaderboard for machine learning competitions. *Proc. 32nd ICML*, PMLR 37, 1006-1014.
* Bouthillier, X., and Coauthors, 2021: Accounting for variance in machine learning benchmarks. *Proc. MLSys*, 3, 747-769.
* Bradley, A. A., S. S. Schwartz, and T. Hashino, 2008: Sampling uncertainty and confidence intervals for the Brier score and Brier skill score. *Wea. Forecasting*, 23, 992-1006, doi:10.1175/2007WAF2007049.1.
* Brier, G. W., 1950: Verification of forecasts expressed in terms of probability. *Mon. Wea. Rev.*, 78, 1-3, doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2.
* Bröcker, J., and L. A. Smith, 2007: Increasing the reliability of reliability diagrams. *Wea. Forecasting*, 22, 651-661, doi:10.1175/WAF993.1.
* Brown, L. D., T. T. Cai, and A. DasGupta, 2001: Interval estimation for a binomial proportion. *Stat. Sci.*, 16, 101-133, doi:10.1214/ss/1009213286.
* Cameron, A. C., J. B. Gelbach, and D. L. Miller, 2008: Bootstrap-based improvements for inference with clustered errors. *Rev. Econ. Stat.*, 90, 414-427, doi:10.1162/rest.90.3.414.
* Cawley, G. C., and N. L. C. Talbot, 2010: On over-fitting in model selection and subsequent selection bias in performance evaluation. *J. Mach. Learn. Res.*, 11, 2079-2107.
* Cerqueira, V., L. Torgo, and I. Mozetič, 2020: Evaluating time series forecasting models: An empirical study on performance estimation methods. *Mach. Learn.*, 109, 1997-2028, doi:10.1007/s10994-020-05910-7.
* Chan, J. S., and Coauthors, 2025: MLE-bench: Evaluating machine learning agents on machine learning engineering. *ICLR 2025*, arXiv:2410.07095.
* Clopper, C. J., and E. S. Pearson, 1934: The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26, 404-413, doi:10.1093/biomet/26.4.404.
* Davis, J., and M. Goadrich, 2006: The relationship between precision-recall and ROC curves. *Proc. 23rd ICML*, 233-240, doi:10.1145/1143844.1143874.
* DeMaria, M., and J. Kaplan, 1994: A Statistical Hurricane Intensity Prediction Scheme (SHIPS) for the Atlantic basin. *Wea. Forecasting*, 9, 209-220, doi:10.1175/1520-0434(1994)009<0209:ASHIPS>2.0.CO;2.
* DeMaria, M., and J. Kaplan, 1999: An updated Statistical Hurricane Intensity Prediction Scheme (SHIPS) for the Atlantic and eastern North Pacific basins. *Wea. Forecasting*, 14, 326-337, doi:10.1175/1520-0434(1999)014<0326:AUSHIP>2.0.CO;2.
* DeMaria, M., M. Mainelli, L. K. Shay, J. A. Knaff, and J. Kaplan, 2005: Further improvements to the Statistical Hurricane Intensity Prediction Scheme (SHIPS). *Wea. Forecasting*, 20, 531-543, doi:10.1175/WAF862.1.
* Dwork, C., V. Feldman, M. Hardt, T. Pitassi, O. Reingold, and A. Roth, 2015: The reusable holdout: Preserving validity in adaptive data analysis. *Science*, 349, 636-638, doi:10.1126/science.aaa9375.
* Field, C. A., and A. H. Welsh, 2007: Bootstrapping clustered data. *J. Roy. Stat. Soc. B*, 69, 369-390, doi:10.1111/j.1467-9868.2007.00593.x.
* Franklin, J. L., 2009: 2008 National Hurricane Center forecast verification report. NOAA/NHC.
* Freedman, D. A., 1983: A note on screening regression equations. *Amer. Stat.*, 37, 152-155, doi:10.1080/00031305.1983.10482729.
* Gahtan, J., and Coauthors, 2024: International Best Track Archive for Climate Stewardship (IBTrACS) project, version 4r01. NOAA NCEI, doi:10.25921/82ty-9e16.
* Gelman, A., and E. Loken, 2014: The statistical crisis in science. *Amer. Sci.*, 102, 460, doi:10.1511/2014.111.460.
  Magazine article, not peer reviewed; cited for the term "garden of forking paths".
* Gneiting, T., and A. E. Raftery, 2007: Strictly proper scoring rules, prediction, and estimation. *J. Amer. Stat. Assoc.*, 102, 359-378, doi:10.1198/016214506000001437.
* Hamill, T. M., 1999: Hypothesis tests for evaluating numerical precipitation forecasts. *Wea. Forecasting*, 14, 155-167, doi:10.1175/1520-0434(1999)014<0155:HTFENP>2.0.CO;2.
* Hamill, T. M., and J. Juras, 2006: Measuring forecast skill: Is it real skill or is it the varying climatology? *Quart. J. Roy. Meteor. Soc.*, 132, 2905-2923, doi:10.1256/qj.06.25.
* He, B., W. Zhang, Y. Jin, and X. Liu, 2026: Beneath the diff: Diagnosing and mitigating algorithmic mode collapse in code-level autonomous research loops. *EMNLP 2026* (accepted), arXiv:2609.00077.
* Henderson, P., and Coauthors, 2018: Deep reinforcement learning that matters. *Proc. AAAI*, 32, doi:10.1609/aaai.v32i1.11694.
* Jia, Y., and M. Harman, 2011: An analysis and survey of the development of mutation testing. *IEEE Trans. Software Eng.*, 37, 649-678, doi:10.1109/TSE.2010.62.
* Kaplan, J., and M. DeMaria, 2003: Large-scale characteristics of rapidly intensifying tropical cyclones in the North Atlantic basin. *Wea. Forecasting*, 18, 1093-1108, doi:10.1175/1520-0434(2003)018<1093:LCORIT>2.0.CO;2.
* Kaplan, J., M. DeMaria, and J. A. Knaff, 2010: A revised tropical cyclone rapid intensification index for the Atlantic and eastern North Pacific basins. *Wea. Forecasting*, 25, 220-241, doi:10.1175/2009WAF2222280.1.
* Kaplan, J., and Coauthors, 2015: Evaluating environmental impacts on tropical cyclone rapid intensification predictability utilizing statistical models. *Wea. Forecasting*, 30, 1374-1396, doi:10.1175/WAF-D-15-0032.1.
* Kapoor, S., and A. Narayanan, 2023: Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4, 100804, doi:10.1016/j.patter.2023.100804.
* Kapoor, S., B. Stroebl, Z. S. Siegel, N. Nadgir, and A. Narayanan, 2025: AI agents that matter. *Trans. Mach. Learn. Res.*
* Kaufman, S., S. Rosset, C. Perlich, and O. Stitelman, 2012: Leakage in data mining: Formulation, detection, and avoidance. *ACM Trans. Knowl. Discov. Data*, 6, 15, doi:10.1145/2382577.2382579.
* Knapp, K. R., M. C. Kruk, D. H. Levinson, H. J. Diamond, and C. J. Neumann, 2010: The International Best Track Archive for Climate Stewardship (IBTrACS). *Bull. Amer. Meteor. Soc.*, 91, 363-376, doi:10.1175/2009BAMS2755.1.
* Landsea, C. W., and J. L. Franklin, 2013: Atlantic hurricane database uncertainty and presentation of a new database format. *Mon. Wea. Rev.*, 141, 3576-3592, doi:10.1175/MWR-D-12-00254.1.
* Li, L., and A. Talwalkar, 2019: Random search and reproducibility for neural architecture search. *Proc. UAI*, PMLR 115, 367-377.
* Lu, C., and Coauthors, 2026: Towards end-to-end automation of AI research. *Nature*, 651, 914-919, doi:10.1038/s41586-026-10265-5.
* Mason, S. J., 2004: On using "climatology" as a reference strategy in the Brier and ranked probability skill scores. *Mon. Wea. Rev.*, 132, 1891-1895, doi:10.1175/1520-0493(2004)132<1891:OUCAAR>2.0.CO;2.
* Mason, S. J., and N. E. Graham, 2002: Areas beneath the relative operating characteristics (ROC) and relative operating levels (ROL) curves. *Quart. J. Roy. Meteor. Soc.*, 128, 2145-2166, doi:10.1256/003590002320603584.
* Murphy, A. H., 1973: A new vector partition of the probability score. *J. Appl. Meteor.*, 12, 595-600, doi:10.1175/1520-0450(1973)012<0595:ANVPOT>2.0.CO;2.
* Murphy, A. H., and R. L. Winkler, 1977: Reliability of subjective probability forecasts of precipitation and temperature. *Appl. Stat.*, 26, 41-47, doi:10.2307/2346866.
* Murphy, A. H., and R. L. Winkler, 1987: A general framework for forecast verification. *Mon. Wea. Rev.*, 115, 1330-1338, doi:10.1175/1520-0493(1987)115<1330:AGFFFV>2.0.CO;2.
* Nam, J., J. Yoon, J. Chen, J. Shin, S. Ö. Arık, and T. Pfister, 2025: MLE-STAR: Machine learning engineering agent via search and targeted refinement. *NeurIPS 2025*, arXiv:2506.15692.
* Nosek, B. A., C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, 2018: The preregistration revolution. *Proc. Natl.
  Acad. Sci.*, 115, 2600-2606, doi:10.1073/pnas.1708274114.
* Ojala, M., and G. C. Garriga, 2010: Permutation tests for studying classifier performance. *J. Mach. Learn. Res.*, 11, 1833-1863.
* Recht, B., R. Roelofs, L. Schmidt, and V. Shankar, 2019: Do ImageNet classifiers generalize to ImageNet? *Proc. 36th ICML*, PMLR 97, 5389-5400.
* Roberts, D. R., and Coauthors, 2017: Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40, 913-929, doi:10.1111/ecog.02881.
* Roelofs, R., and Coauthors, 2019: A meta-analysis of overfitting in machine learning. *Adv. Neural Inf. Process. Syst.*, 32, 9179-9189.
* Romera-Paredes, B., and Coauthors, 2024: Mathematical discoveries from program search with large language models. *Nature*, 625, 468-475, doi:10.1038/s41586-023-06924-6.
* Rozoff, C. M., and J. P. Kossin, 2011: New probabilistic forecast models for the prediction of tropical cyclone rapid intensification. *Wea. Forecasting*, 26, 677-689, doi:10.1175/WAF-D-10-05059.1.
* Saito, T., and M. Rehmsmeier, 2015: The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10, e0118432, doi:10.1371/journal.pone.0118432.
* Schneider, L., B. Bischl, and M. Feurer, 2025: Overtuning in hyperparameter optimization. *AutoML Conf. 2025*, arXiv:2506.19540.
* Simmons, J. P., L. D. Nelson, and U. Simonsohn, 2011: False-positive psychology: Undisclosed flexibility in data
  collection and analysis allows presenting anything as significant. *Psychol. Sci.*, 22, 1359-1366,
  doi:10.1177/0956797611417632.
* Skalse, J., N. H. R. Howe, D. Krasheninnikov, and D. Krueger, 2022: Defining and characterizing reward gaming. *Adv. Neural Inf. Process. Syst.*, 35, 9460-9471.
* Slocum, C. J., J. A. Knaff, C. R. Sampson, and coauthors, 2026: Real-time and postseason tropical cyclone intensity estimate differences. *Wea. Forecasting*, 41, 1617-1627, doi:10.1175/WAF-D-25-0126.1.
* Tashman, L. J., 2000: Out-of-sample tests of forecasting accuracy: An analysis and review. *Int. J. Forecasting*, 16, 437-450, doi:10.1016/S0169-2070(00)00065-0.
* Torn, R. D., and C. Snyder, 2012: Uncertainty of tropical cyclone best-track information. *Wea. Forecasting*, 27, 715-729, doi:10.1175/WAF-D-11-00085.1.
* Varma, S., and R. Simon, 2006: Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91, doi:10.1186/1471-2105-7-91.
* Wilks, D. S., 2010: Sampling distributions of the Brier score and Brier skill score under serial dependence. *Quart. J. Roy. Meteor. Soc.*, 136, 2109-2118, doi:10.1002/qj.709.
* Winkler, A. M., G. R. Ridgway, M. A. Webster, S. M. Smith, and T. E. Nichols, 2014: Permutation inference for the general linear model. *NeuroImage*, 92, 381-397, doi:10.1016/j.neuroimage.2014.01.060.
* Yang, C., and Coauthors, 2024: Large language models as optimizers. *ICLR 2024*, arXiv:2309.03409.
* Zhu, Y., and Coauthors, 2025: Establishing best practices for building rigorous agentic benchmarks. *NeurIPS 2025 Datasets and Benchmarks*, arXiv:2507.02825.

Not peer reviewed, cited for context only: Baker, B., and Coauthors, 2025, arXiv:2503.11926; Karpathy, A., 2026, autoresearch, github.com/karpathy/autoresearch; Krakovna, V., and Coauthors, 2020, DeepMind blog; METR, 2025, "Recent frontier models are reward hacking"; Novikov, A., and Coauthors, 2025, AlphaEvolve, arXiv:2506.13131; Borthwick, A., S. Ash, and A. Galczak, 2026, RoboPhD, arXiv:2604.04347; Brilliantov, K., A. Hernández-Cano, and E. Abbé, 2026, How much of a harness does a strong agent need for autonomous ML engineering?, arXiv:2609.40303; Cheng, A., and Coauthors, 2025, Let the barbarians in, arXiv:2512.14806; Hambardzumyan, K., and Coauthors, 2026, AIRA2, arXiv:2603.26499; Lange, R. T., Y. Imajuku, and E. Cetin, 2025, ShinkaEvolve, arXiv:2509.19349; Toledo, E., and Coauthors, 2025, AI research agents for machine learning, arXiv:2507.02554.
