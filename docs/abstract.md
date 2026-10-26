# AGU26 IN002 Abstract (IMP-856)

> [!IMPORTANT]
> **Submitted and frozen.** Do not revise this document unless the submission is formally reopened and a change
> is explicitly requested.

## AGU Session

[IN002 - Accelerating Scientific Discovery in Earth System Science with Agentic AI][agu-session]

[agu-session]: https://agu.confex.com/agu/agu26/prelim.cgi/Session/279909

The rapid growth of multi-scale Earth observations presents unprecedented opportunities for discovery, yet
exploiting them demands new approaches for hypothesis generation, predictive understanding, and synthesis across
workflows. Recent advances in large language models (LLMs) and agentic AI systems capable of autonomous planning,
reasoning, and action offer pathways to enable AI-assisted discovery. This session invites contributions on the
responsible use of LLMs and agentic AI in Earth science applications, including carbon, water, ecosystem, and
atmospheric processes. We welcome studies on orchestrating heterogeneous data and models; AI-driven hypothesis
generation, falsification, and scientific reasoning; human-AI collaborative systems that combine domain expertise
with AI exploration; as well as benchmarking, evaluation, and reliability in Earth science applications. By
uniting Earth scientists and AI researchers, this session aims to define a new frontier where scalable, adaptive,
and collaborative AI systems not only streamline research workflows but actively contribute to scientific
discovery and predictive understanding of Earth system dynamics.

**Primary Convener**

Huiqi Wang, University of California Berkeley

**Conveners**

* Qing Zhu, Lawrence Berkeley National Laboratory
* Trevor Keenan, University of California, Berkeley
* Forrest Hoffman, Oak Ridge National Laboratory

**Student/Early Career Convener**

Jianing Fang, Columbia University

## Title

Testing Autoresearch in Earth Science: Potential Benefits, Failure Modes, and Required Safeguards in Tropical
Cyclone Rapid Intensification

## Abstract

Autoresearch places an AI agent in a loop: the agent changes machine-learning model code, a fixed non-AI
evaluator returns a validation loss, and the process repeats. Unlike fixed-space hyperparameter optimization, the
agent can change features, preprocessing, and model structure, expanding the search space but also expanding the
risk of validation overfitting and scientific error.

To test whether autoresearch can outperform a fixed optimizer without introducing scientific error, we model
tropical cyclone rapid intensification: whether a storm's maximum wind will rise by ≥30 knots in 24 hours. The
task offers a measurable outcome, an operational baseline in the SHIPS rapid-intensification guidance used by the
National Hurricane Center, and a common challenge: recorded storm intensities may later be revised.

In each autoresearch iteration, the agent revises rapid-intensification model code, which the evaluator fits on a
1982–2015 SHIPS training set that describes each storm and its conditions. The evaluator calculates Brier scores
on a 2016–2020 validation set and returns only that score to the agent. After a set number of iterations, the model
with the lowest Brier score is frozen. We repeat the process across autoresearch runs to measure run-to-run
variation, then evaluate each frozen model once on a 2021–2023 historical test set and a prospective test set of
eligible 2026 storms. Separately, we insert known errors, including future information, incorrect sources or
units, faulty calculations, and duplicated cases, and log whether checks detect them.

The work demonstrates the fundamentals of autoresearch in Earth science while keeping data controls, test-set
evaluation, and scientific interpretation in expert hands. It also assesses whether lower validation loss
generalizes to unseen data and identifies the safeguards needed to ensure auditable, scientifically defensible
results.

## Plain-Language Summary

Autoresearch uses an AI agent to revise machine-learning model code repeatedly. After each revision, a fixed,
non-AI evaluator tests the model on the same validation years and returns one error score, which the agent uses to
guide the next revision. Unlike a search over a fixed list of model settings, this process can change the data
features, preprocessing, and model structure. That flexibility may reveal useful approaches, but it can also
overfit the validation data or introduce errors.

We study this process by modeling rapid strengthening in tropical cyclones. The models are trained on historical
storm and environmental records from 1982–2015 and guided by scores from 2016–2020 validation data. The model with
the lowest validation error from each repeated run is frozen and tested once on unseen historical data from
2021–2023 and on eligible storms from the 2026 season. We also insert known data and processing errors and record
whether the evaluation checks detect them. The goal is to determine whether autoresearch improvements carry over
to new data and which safeguards are needed for auditable, scientifically defensible Earth science results.
