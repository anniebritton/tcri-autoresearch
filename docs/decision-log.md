# Decision Log

This log records design choices that the study lead questioned, pushed back on, or reversed, so that reviewers and
co-authors can see where the protocol was contested and what they may want to check for themselves.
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
