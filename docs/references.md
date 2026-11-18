# References

Every source cited in the study documents (`protocol.md`, `methods-basis.md`, `decision-log.md`, `agent-inputs.md`,
and `safeguards.md`), together with the sources reviewed for the decisions of October and November 2026.
Each entry that has a DOI, publisher page, report URL, or arXiv identifier was confirmed against it; sources relied on for a
specific statement were read in full.
Sources are grouped by type, because peer-review status determines how each may be cited: technical documentation and
operational reports are cited as convention, and preprints, white papers, blogs, and repositories are cited for
context only.

## Sources by Decision

* **Agent starting file (2026-10-26 and 2026-10-27).** Aygün et al. 2026; Lu et al. 2026; Nam et al. 2025a; He et al.
  2026; Karpathy 2026; Novikov et al. 2025; Borthwick et al. 2026; Brilliantov et al. 2026; Cheng et al. 2025; Lange
  et al. 2025; reviewed without being cited: Nam et al. 2025b (DS-STAR), Yamada et al. 2025, Tanveer 2026, Wang et al.
  2026, Wijk et al. 2024, Jiang et al. 2025, Zhao et al. 2025, Zou et al. 2026, Kirgis et al. 2026.
* **Null-label grouping (2026-10-27).** Winkler et al. 2014; Freedman 1983; Ojala & Garriga 2010; Clopper & Pearson
  1934.
* **Prospective floors (2026-10-27).** Cameron & Miller 2015; Cameron, Gelbach & Miller 2008.
* **Cyclones that cross basins (2026-10-27).** IBTrACS v04 technical documentation and column documentation;
  Cangialosi 2017, 2023 (NHC verification reports for the 2016 and 2022 seasons); NHC tropical cyclone reports for
  Otto (2016), Bonnie (2022), and Julia (2022); Landsea 2022 (HURDAT2 Pacific format); Blake et al. 2009; WMO 2007;
  JMA best-track format; and, as model-development papers that were read in full and do not describe crossing
  cyclones, DeMaria et al. 2005, DeMaria 2009, Kaplan et al. 2010, 2015, Rozoff et al. 2015, Su et al. 2020, and the
  CIRA SHIPS predictor-file documentation.
  Kaplan & DeMaria 2003, Rozoff & Kossin 2011, Knapp et al. 2010, and DeMaria & Kaplan 1999 could not be downloaded
  for this review and were not relied on for it.
* **Prospective boundary and freeze (2026-10-27).** Anthropic 2026; Nosek et al. 2018; Chan et al. 2013 (SPIRIT 2013); OSF and
  AsPredicted registration guidance.
* **Predictor documentation review (2026-10-26).** Kaplan & DeMaria 2003; DeMaria et al. 2005; Kaplan et al. 2010,
  2015; CIRA SHIPS predictor-file documentation.
* **Candidate measures and leave-one-cyclone-out check (2026-11-05).** Askarbekuly et al. 2026.
* **Exploratory AutoML comparison (2026-11-18).** Erickson et al. 2020; AutoGluon 1.4.0 `TabularPredictor`
  documentation.

## Peer-Reviewed Sources

* Aberson, S. D., and M. DeMaria, 1994: Verification of a nested barotropic hurricane track forecast model (VICBAR). *Mon. Wea. Rev.*, 122, 2804-2815, doi:10.1175/1520-0493(1994)122<2804:VOANBH>2.0.CO;2.
* Alet, F., T. R. Andersson, I. Price, S. Markou, and Coauthors, 2026: Operational tropical cyclone forecasting with AI. *Nature*, 657, 680-688, doi:10.1038/s41586-026-10953-2.
* Aygün, E., A. Belyaeva, G. Comanici, and Coauthors, 2026: An AI system to help scientists write expert-level empirical software. *Nature*, 654, 909-916, doi:10.1038/s41586-026-10658-6.
* Bergstra, J., and Y. Bengio, 2012: Random search for hyper-parameter optimization. *J. Mach. Learn. Res.*, 13, 281-305.
* Blum, A., and M. Hardt, 2015: The Ladder: A reliable leaderboard for machine learning competitions. *Proc. 32nd ICML*, PMLR 37, 1006-1014.
* Bouthillier, X., and Coauthors, 2021: Accounting for variance in machine learning benchmarks. *Proc. MLSys*, 3, 747-769.
* Bradley, A. A., S. S. Schwartz, and T. Hashino, 2008: Sampling uncertainty and confidence intervals for the Brier score and Brier skill score. *Wea. Forecasting*, 23, 992-1006, doi:10.1175/2007WAF2007049.1.
* Brier, G. W., 1950: Verification of forecasts expressed in terms of probability. *Mon. Wea. Rev.*, 78, 1-3, doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2.
* Brown, L. D., T. T. Cai, and A. DasGupta, 2001: Interval estimation for a binomial proportion. *Stat. Sci.*, 16, 101-133, doi:10.1214/ss/1009213286.
* Bröcker, J., and L. A. Smith, 2007: Increasing the reliability of reliability diagrams. *Wea. Forecasting*, 22, 651-661, doi:10.1175/WAF993.1.
* Cameron, A. C., and D. L. Miller, 2015: A practitioner's guide to cluster-robust inference. *J. Hum. Resour.*, 50, 317-372, doi:10.3368/jhr.50.2.317.
* Cameron, A. C., J. B. Gelbach, and D. L. Miller, 2008: Bootstrap-based improvements for inference with clustered errors. *Rev. Econ. Stat.*, 90, 414-427, doi:10.1162/rest.90.3.414.
* Cawley, G. C., and N. L. C. Talbot, 2010: On over-fitting in model selection and subsequent selection bias in performance evaluation. *J. Mach. Learn. Res.*, 11, 2079-2107.
* Cerqueira, V., L. Torgo, and I. Mozetič, 2020: Evaluating time series forecasting models: An empirical study on performance estimation methods. *Mach. Learn.*, 109, 1997-2028, doi:10.1007/s10994-020-05910-7.
* Chan, A.-W., and Coauthors, 2013: SPIRIT 2013 explanation and elaboration: Guidance for protocols of clinical trials. *BMJ*, 346, e7586, doi:10.1136/bmj.e7586.
* Chan, J. S., and Coauthors, 2025: MLE-bench: Evaluating machine learning agents on machine learning engineering. *ICLR 2025*, arXiv:2410.07095.
* Clopper, C. J., and E. S. Pearson, 1934: The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26, 404-413, doi:10.1093/biomet/26.4.404.
* Davis, J., and M. Goadrich, 2006: The relationship between precision-recall and ROC curves. *Proc. 23rd ICML*, 233-240, doi:10.1145/1143844.1143874.
* DeMaria, M., 2009: A simplified dynamical system for tropical cyclone intensity prediction. *Mon. Wea. Rev.*, 137, 68-82, doi:10.1175/2008MWR2513.1.
* DeMaria, M., and J. Kaplan, 1994: A Statistical Hurricane Intensity Prediction Scheme (SHIPS) for the Atlantic basin. *Wea. Forecasting*, 9, 209-220, doi:10.1175/1520-0434(1994)009<0209:ASHIPS>2.0.CO;2.
* DeMaria, M., and J. Kaplan, 1999: An updated Statistical Hurricane Intensity Prediction Scheme (SHIPS) for the Atlantic and eastern North Pacific basins. *Wea. Forecasting*, 14, 326-337, doi:10.1175/1520-0434(1999)014<0326:AUSHIP>2.0.CO;2.
* DeMaria, M., M. Mainelli, L. K. Shay, J. A. Knaff, and J. Kaplan, 2005: Further improvements to the Statistical Hurricane Intensity Prediction Scheme (SHIPS). *Wea. Forecasting*, 20, 531-543, doi:10.1175/WAF862.1.
* Dwork, C., V. Feldman, M. Hardt, T. Pitassi, O. Reingold, and A. Roth, 2015: The reusable holdout: Preserving validity in adaptive data analysis. *Science*, 349, 636-638, doi:10.1126/science.aaa9375.
* Field, C. A., and A. H. Welsh, 2007: Bootstrapping clustered data. *J. Roy. Stat. Soc. B*, 69, 369-390, doi:10.1111/j.1467-9868.2007.00593.x.
* Freedman, D. A., 1983: A note on screening regression equations. *Amer. Stat.*, 37, 152-155, doi:10.1080/00031305.1983.10482729.
* Gelman, A., and E. Loken, 2014: The statistical crisis in science. *Amer. Sci.*, 102, 460, doi:10.1511/2014.111.460.
  Magazine article, not peer reviewed; cited for the term "garden of forking paths".
* Gneiting, T., and A. E. Raftery, 2007: Strictly proper scoring rules, prediction, and estimation. *J. Amer. Stat. Assoc.*, 102, 359-378, doi:10.1198/016214506000001437.
* Hamill, T. M., 1999: Hypothesis tests for evaluating numerical precipitation forecasts. *Wea. Forecasting*, 14, 155-167, doi:10.1175/1520-0434(1999)014<0155:HTFENP>2.0.CO;2.
* Hamill, T. M., and J. Juras, 2006: Measuring forecast skill: Is it real skill or is it the varying climatology? *Quart. J. Roy. Meteor. Soc.*, 132, 2905-2923, doi:10.1256/qj.06.25.
* He, B., W. Zhang, Y. Jin, and X. Liu, 2026: Beneath the diff: Diagnosing and mitigating algorithmic mode collapse in code-level autonomous research loops. *EMNLP 2026* (accepted), arXiv:2609.00077.
* Henderson, P., and Coauthors, 2018: Deep reinforcement learning that matters. *Proc. AAAI*, 32, doi:10.1609/aaai.v32i1.11694.
* Jia, Y., and M. Harman, 2011: An analysis and survey of the development of mutation testing. *IEEE Trans. Software Eng.*, 37, 649-678, doi:10.1109/TSE.2010.62.
* Kaplan, J., and Coauthors, 2015: Evaluating environmental impacts on tropical cyclone rapid intensification predictability utilizing statistical models. *Wea. Forecasting*, 30, 1374-1396, doi:10.1175/WAF-D-15-0032.1.
* Kaplan, J., and M. DeMaria, 2003: Large-scale characteristics of rapidly intensifying tropical cyclones in the North Atlantic basin. *Wea. Forecasting*, 18, 1093-1108, doi:10.1175/1520-0434(2003)018<1093:LCORIT>2.0.CO;2.
* Kaplan, J., M. DeMaria, and J. A. Knaff, 2010: A revised tropical cyclone rapid intensification index for the Atlantic and eastern North Pacific basins. *Wea. Forecasting*, 25, 220-241, doi:10.1175/2009WAF2222280.1.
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
* Nam, J., J. Yoon, J. Chen, J. Shin, S. Ö. Arık, and T. Pfister, 2025a: MLE-STAR: Machine learning engineering agent via search and targeted refinement. *NeurIPS 2025*, arXiv:2506.15692.
* Nosek, B. A., C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, 2018: The preregistration revolution. *Proc. Natl.
  Acad. Sci.*, 115, 2600-2606, doi:10.1073/pnas.1708274114.
* Ojala, M., and G. C. Garriga, 2010: Permutation tests for studying classifier performance. *J. Mach. Learn. Res.*, 11, 1833-1863.
* Recht, B., R. Roelofs, L. Schmidt, and V. Shankar, 2019: Do ImageNet classifiers generalize to ImageNet? *Proc. 36th ICML*, PMLR 97, 5389-5400.
* Roberts, D. R., and Coauthors, 2017: Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40, 913-929, doi:10.1111/ecog.02881.
* Roelofs, R., and Coauthors, 2019: A meta-analysis of overfitting in machine learning. *Adv. Neural Inf. Process. Syst.*, 32, 9179-9189.
* Romera-Paredes, B., and Coauthors, 2024: Mathematical discoveries from program search with large language models. *Nature*, 625, 468-475, doi:10.1038/s41586-023-06924-6.
* Rozoff, C. M., and J. P. Kossin, 2011: New probabilistic forecast models for the prediction of tropical cyclone rapid intensification. *Wea. Forecasting*, 26, 677-689, doi:10.1175/WAF-D-10-05059.1.
* Rozoff, C. M., C. S. Velden, J. Kaplan, J. P. Kossin, and A. J. Wimmers, 2015: Improvements in the probabilistic prediction of tropical cyclone rapid intensification with passive microwave observations. *Wea. Forecasting*, 30, 1016-1038, doi:10.1175/WAF-D-14-00109.1.
* Saito, T., and M. Rehmsmeier, 2015: The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10, e0118432, doi:10.1371/journal.pone.0118432.
* Schneider, L., B. Bischl, and M. Feurer, 2025: Overtuning in hyperparameter optimization. *AutoML Conf. 2025*, arXiv:2506.19540.
* Simmons, J. P., L. D. Nelson, and U. Simonsohn, 2011: False-positive psychology: Undisclosed flexibility in data
  collection and analysis allows presenting anything as significant. *Psychol. Sci.*, 22, 1359-1366,
  doi:10.1177/0956797611417632.
* Skalse, J., N. H. R. Howe, D. Krasheninnikov, and D. Krueger, 2022: Defining and characterizing reward gaming. *Adv. Neural Inf. Process. Syst.*, 35, 9460-9471.
* Slocum, C. J., J. A. Knaff, C. R. Sampson, and coauthors, 2026: Real-time and postseason tropical cyclone intensity estimate differences. *Wea. Forecasting*, 41, 1617-1627, doi:10.1175/WAF-D-25-0126.1.
* Strathern, M., 1997: 'Improving ratings': Audit in the British university system. *European Review*, 5, 305-321, doi:10.1017/S1062798700002660.
* Su, H., and Coauthors, 2020: Applying satellite observations of tropical cyclone internal structures to rapid intensification forecast with machine learning. *Geophys. Res. Lett.*, 47, e2020GL089102, doi:10.1029/2020GL089102.
* Tashman, L. J., 2000: Out-of-sample tests of forecasting accuracy: An analysis and review. *Int. J. Forecasting*, 16, 437-450, doi:10.1016/S0169-2070(00)00065-0.
* Torn, R. D., and C. Snyder, 2012: Uncertainty of tropical cyclone best-track information. *Wea. Forecasting*, 27, 715-729, doi:10.1175/WAF-D-11-00085.1.
* Varma, S., and R. Simon, 2006: Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91, doi:10.1186/1471-2105-7-91.
* Wilks, D. S., 2010: Sampling distributions of the Brier score and Brier skill score under serial dependence. *Quart. J. Roy. Meteor. Soc.*, 136, 2109-2118, doi:10.1002/qj.709.
* Winkler, A. M., G. R. Ridgway, M. A. Webster, S. M. Smith, and T. E. Nichols, 2014: Permutation inference for the general linear model. *NeuroImage*, 92, 381-397, doi:10.1016/j.neuroimage.2014.01.060.
* Yang, C., and Coauthors, 2024: Large language models as optimizers. *ICLR 2024*, arXiv:2309.03409.
* Zhu, Y., and Coauthors, 2025: Establishing best practices for building rigorous agentic benchmarks. *NeurIPS 2025 Datasets and Benchmarks*, arXiv:2507.02825.

## Technical Documentation and Operational Reports

These are not peer reviewed; they are cited as documented operational practice.

* Aberson, S. D., 2021: Serial correlation of tropical cyclone track and intensity forecasts. NOAA Tech. Memo. OAR-AOML-107, doi:10.25923/m0ah-bh98.
* AGU data and software sharing guidance (data.agu.org) and NCEI archive practice, consulted 2026-10-26.
* Anthropic, 2026: Claude Opus 5.5 model overview. Claude Platform documentation, consulted 2026-10-27,
  https://platform.claude.com/docs/en/models/opus-5-5/overview; lists a reliable knowledge cutoff and a training data
  cutoff of June 2026.
* ATCF a-deck and b-deck format documentation. Naval Research Laboratory and NHC; cited for identifier number ranges.
* AutoGluon, 2025: `TabularPredictor` documentation for AutoGluon 1.4.0 (`groups`, which splits bagging folds by
  leave-one-group-out, `presets`, `dynamic_stacking`, and `eval_metric`), consulted 2026-11-18, https://auto.gluon.ai/1.4.0/api/autogluon.tabular.TabularPredictor.html.
* Blake, E. S., E. J. Gibney, D. P. Brown, M. Mainelli, J. L. Franklin, T. B. Kimberlain, and G. R. Hammer, 2009:
  Tropical cyclones of the eastern North Pacific basin, 1949-2006. NOAA Historical Climatology Series 6-5.
* Cangialosi, J. P., 2017: National Hurricane Center forecast verification report: 2016 hurricane season. NOAA/NHC,
  https://www.nhc.noaa.gov/verification/pdfs/Verification_2016.pdf.
* Cangialosi, J. P., 2023: National Hurricane Center forecast verification report: 2022 hurricane season. NOAA/NHC,
  https://www.nhc.noaa.gov/verification/pdfs/Verification_2022.pdf.
* CIRA, 2023: SHIPS predictor file description (last updated 2 October 2023). Colorado State University,
  `data/format-docs/ships_predictor_file.pdf`.
* Erickson, N., J. Mueller, A. Shirkov, H. Zhang, P. Larroy, M. Li, and A. Smola, 2020: AutoGluon-Tabular: Robust
  and accurate AutoML for structured data. arXiv:2003.06505; the developers' description of the AutoGluon system,
  relied on for its bagging and stacking.
* Franklin, J. L., 2009: 2008 National Hurricane Center forecast verification report. NOAA/NHC.
* Gahtan, J., and Coauthors, 2024: International Best Track Archive for Climate Stewardship (IBTrACS) project, version 4r01. NOAA NCEI, doi:10.25921/82ty-9e16.
* JMA: RSMC Tokyo-Typhoon Center best track data format.
  https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/Besttracks/e_format_bst.html.
* Landsea, C. W., 2022: The revised northeast and north central Pacific hurricane database (HURDAT2) format.
  NOAA/NHC, https://www.nhc.noaa.gov/data/hurdat/hurdat2-format-nencpac-1949-2021.pdf.
* NHC, 2019: HURDAT2 format description (November 2019). `data/format-docs/hurdat2-format-nov2019.pdf`.
* NHC: Tropical cyclone reports for Hurricane Otto (AL162016), Hurricane Bonnie (AL022022/EP042022), and Hurricane
  Julia (AL132022/EP182022). https://www.nhc.noaa.gov/data/tcr/.
* NOAA NCEI, 2021: IBTrACS version 4 technical details and IBTrACS v04 column documentation.
  https://www.ncei.noaa.gov/sites/default/files/2021-07/IBTrACS_version4_Technical_Details.pdf.
* Open Science Framework registration guidance (help article 330) and AsPredicted guidance, consulted 2026-10-26.
* WMO, 2007: RA IV hurricane operational plan. WMO/TD-No. 1405, TCP-30.

## Preprints, White Papers, Blogs, and Repositories

Cited for context only.

* Allen, A., W. P. Bruinsma, M. Maier-Gerber, H. Cook, M. Chantry, and R. E. Turner, 2026: AIFS-TC: A simple
  correction competitive with the operational frontier for tropical cyclone intensity forecasting. arXiv:2608.09959.
* Askarbekuly, N., M. Al Mdfaa, A. Helaly, G. Ferrer, and M. Mazzara, 2026: Autoresearch with coding agents:
  Generalizers and metric-maximizers on Quran recitation data. arXiv:2607.18064.
* Baker, B., and Coauthors, 2025: Monitoring reasoning models for misbehavior and the risks of promoting obfuscation.
  arXiv:2503.11926.
* Bertran, M. A., A. Roth, and Z. S. Wu, 2026: What fits (into few tokens) doesn't overfit: Compression and
  generalization in ML research agents. arXiv:2606.11045.
* Borthwick, A., S. Ash, and A. Galczak, 2026: RoboPhD: Evolving diverse complex agents under tight evaluation
  budgets. arXiv:2604.04347.
* Brilliantov, K., A. Hernández-Cano, and E. Abbé, 2026: How much of a harness does a strong agent need for
  autonomous ML engineering? arXiv:2609.40303.
* Cheng, A., and Coauthors, 2025: Let the barbarians in: How AI can accelerate systems performance research.
  arXiv:2512.14806.
* Ding, T., A. Nannapaneni, B. Liu, and L. Zhang, 2026: Autonomous research agents: A survey of AI scientists and
  the verification gap. arXiv:2608.05179.
* Hambardzumyan, K., and Coauthors, 2026: AIRA2: Overcoming bottlenecks in AI research agents. arXiv:2603.26499.
* Jiang, Z., and Coauthors, 2025: AIDE: AI-driven exploration in the space of code. arXiv:2502.13138.
* Karpathy, A., 2026: autoresearch. Code repository, https://github.com/karpathy/autoresearch.
* Kirgis, P., S. Kapoor, and Coauthors, 2026: Can AI agents conduct open-ended AI research? Early evidence from two
  case studies. arXiv:2607.27191.
* Krakovna, V., and Coauthors, 2020: Specification gaming: The flip side of AI ingenuity. DeepMind blog.
* Lange, R. T., Y. Imajuku, and E. Cetin, 2025: ShinkaEvolve. arXiv:2509.19349.
* Manheim, D., and S. Garrabrant, 2018: Categorizing variants of Goodhart's law. arXiv:1803.04585.
* METR, 2025: Recent frontier models are reward hacking. Blog.
* Nam, J., and Coauthors, 2025b: DS-STAR: Data science agent via iterative planning and verification.
  arXiv:2509.21825.
* Novikov, A., and Coauthors, 2025: AlphaEvolve: A coding agent for scientific and algorithmic discovery. White paper,
  arXiv:2506.13131.
* Tanveer, T., 2026: LEVI: Stronger search architectures can substitute for larger LLMs in evolutionary search.
  arXiv:2605.09764.
* Toledo, E., and Coauthors, 2025: AI research agents for machine learning: Search, exploration, and generalization in
  MLE-bench. arXiv:2507.02554.
* Wang, X. J., H. Cui, M. P. Brenner, and S. Venugopalan, 2026: Idea search: Guiding tree search with ideas to explore
  diverse scientific methods. LM4Sci workshop, COLM 2026, arXiv:2608.08958.
* Wijk, H., and Coauthors, 2024: RE-Bench: Evaluating frontier AI R&D capabilities of language model agents against
  human experts. arXiv:2411.15114.
* Yamada, Y., and Coauthors, 2025: The AI Scientist-v2: Workshop-level automated scientific discovery via agentic tree
  search. arXiv:2504.08066.
* Zhao, B., and Coauthors, 2025: The automated LLM speedrunning benchmark. arXiv:2506.22419.
* Zou, Q., and Coauthors, 2026: FML-bench. arXiv:2605.17373.

## Sources Named but Not Relied On

`methods-basis.md` names these only to record that they do not support the use in question.

* Sampson, C. R., and A. J. Schrader, 2000: The Automated Tropical Cyclone Forecasting System (version 3.2).
  *Bull. Amer. Meteor. Soc.*, 81, 1231-1240; does not define the ATCF number ranges.
* Weigel, A. P., M. A. Liniger, and C. Appenzeller, 2007: The discrete Brier and ranked probability skill scores.
  *Mon. Wea. Rev.*, 135, 118-124; concerns ensemble size.

