# Reports

Written deliverables from building and exercising the harness. Each one is reproducible from the CLI. Measured
quantities come from the retrieved data; the few projections are labelled as such.

**These reports must not be on a filesystem an agent can reach.** They carry partition sizes, event rates,
reference values, and locked-test statistics. The same rule that keeps study numbers out of `CLAUDE.md` applies
here — the difference is only that this directory is not auto-loaded.

* [`identity-inspection.md`](identity-inspection.md) — physical-cyclone identity in the developmental record:
  invests, duplicates, and basin crossings. Run before pipeline construction, as the research plan requires.
* [`allowlist.md`](allowlist.md) — the **provisional, unapproved** predictor allowlist, what it excludes, and
  the open questions for domain review.
* [`agent-isolation.md`](agent-isolation.md) — the sandbox requirements for the headless agent arm, how each is
  met, the evidence, and what remains open.
* [`pilot-report.md`](pilot-report.md) — one end-to-end pass: measured cost, the defects an adversarial review
  found, known limitations carried forward, and an explicit list of what the pilot does not establish.
* [`methods-basis.md`](methods-basis.md) — every non-agent method, its verified peer-reviewed or operational
  basis, whether that basis covers our use, and the changes required before the protocol freezes.
* [`realtime-path.md`](realtime-path.md) — the versioned 2026 capture, the locked 2026 case table built through
  the historical rules, the developmental-versus-real-time field provenance, and eligibility counts without labels.

None of these opens the locked historical test or the prospective test.
