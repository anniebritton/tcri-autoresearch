# Reports

Written deliverables from building and exercising the harness. Each one is reproducible from the CLI. Measured
quantities come from the retrieved data; the few projections are labelled as such.

**These reports must not be on a filesystem an agent can reach.** They carry partition sizes, event rates,
reference values, and locked-test statistics. The same rule that keeps study numbers out of `CLAUDE.md` applies
here — the difference is only that this directory is not auto-loaded.

* [`identity-inspection.md`](identity-inspection.md) — physical-cyclone identity in the developmental record:
  invests, duplicates, and basin crossings. Run before pipeline construction, as the research plan requires.
* [`identity-review-packet.md`](identity-review-packet.md) — decision sheet for the domain reviewer: the 14 same-basin
  pairs with track figures, every case the deduplication rule resolves, and the two hand-offs decided 2026-10-15.
  Regenerate with `uv run python scripts/identity_review_packet.py`.
* [`allowlist.md`](allowlist.md) — the **provisional, unapproved** predictor allowlist, what it excludes, and
  the open questions for domain review.
* [`agent-isolation.md`](agent-isolation.md) — the sandbox requirements for the headless agent arm, how each is
  met, the evidence, and what remains open.
* [`pilot-report.md`](pilot-report.md) — one end-to-end pass: measured cost, the defects an adversarial review
  found, known limitations carried forward, and an explicit list of what the pilot does not establish.
* [`methods-basis.md`](methods-basis.md) — every non-agent method, its verified peer-reviewed or operational
  basis, whether that basis covers our use, and the changes required before the protocol freezes.
* [`rii-coverage.md`](rii-coverage.md) — matched coverage of the operational SHIPS-RII 30 kt / 24 h probability
  over eligible 2016-2023 cases, from the NHC `stext` archive. Case counts only; no labels are read.
* [`controls.md`](controls.md) — the historical controls: the constrained null-label generator and its measured
  leakage, the temporal-leakage positive test, the seeded pipeline defects, and the split demonstration.
* [`realtime-path.md`](realtime-path.md) — the versioned 2026 capture, the locked 2026 case table built through
  the historical rules, the developmental-versus-real-time field provenance, and eligibility counts without labels.
* [`floor-simulation.md`](floor-simulation.md) — the fitting-period subsampling simulation that sets the
  prospective event and cyclone floors.

None of these opens the locked historical test or the prospective test.
