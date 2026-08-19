# Cyclone Identity Inspection

Inspection of physical-cyclone identity in the developmental record, run before pipeline construction as the
research plan requires. Reproduce with `uv run python -m tcri.cli resolve-identity`.

Inputs are the 1982-2023 CIRA developmental files and the HURDAT2 revision retrieved 2026-08-19.
Both are pinned in their collections' `provenance.json`.

## Why This Matters

An ATCF identifier is not a physical-cyclone identifier. Partition integrity depends on the physical identity:
every case from one storm must fall in exactly one partition, or the agent can select on validation data that
shares a storm with the fitting set.

## The Three Questions

### Do Invest And Named Phases Appear Under Separate Identifiers

Not in this record. The developmental files contain **zero** cases with invest numbers (`90`-`99`) and **zero**
with internal training numbers (`80`-`89`). All 31,846 cases carry numbered-storm identifiers.

The invest-renumbering problem is therefore a real-time concern only. It applies to the 2026 prospective
capture, where invest numbers are reused within a season, and not to the historical partitions.

### Do Duplicate Cases Exist After The Join

Yes, and the cause is basin crossing rather than a join defect.

* No duplicate `(ATCF identifier, initialization time)` rows exist: 0 of 31,846.
* After merging cross-basin identifiers, 150 rows share a `(physical cyclone, initialization time)` key,
  concentrated in five storms.

These are storms carried in both the Atlantic and eastern Pacific developmental files during the overlap. The
deduplication rule prefers a record that carries a label, then the one with the most non-missing allowlisted
predictors, then breaks ties on (basin, storm number), removing 75 rows.

Label preference had to come first, and this was a defect found in review. SHIPS writes byte-identical
predictor blocks under both identifiers of a crosser, so predictor completeness always tied and the
alphabetical fallback always kept the Atlantic leg — even where only the Pacific leg carried a label. Two cases
were affected, Gert 1993 and Joan/Miriam 1988, and the bias ran one direction every time. The rule is
provisional and listed for domain review.

| Physical cyclone | Duplicated rows |
|---|---|
| `AL022022` (Bonnie) | 68 |
| `AL162016` (Otto) | 48 |
| `AL132022` (Julia) | 30 |
| `AL081993` (Gert) | 2 |
| `AL111988` (Joan) | 2 |

### Which Basin Crossings Affect An In-Scope Case

Six, each detected at **exactly 0.0 km** separation at a shared synoptic time:

| Atlantic | Eastern Pacific | First coincidence |
|---|---|---|
| `AL022022` Bonnie | `EP042022` Bonnie | 2022-07-07 12 UTC |
| `AL132022` Julia | `EP182022` Julia | 2022-10-10 12 UTC |
| `AL162016` Otto | `EP222016` Otto | 2016-11-22 12 UTC |
| `AL102010` Hermine | `EP112010` Eleven | 2010-09-04 18 UTC |
| `AL081993` Gert | `EP141993` Unnamed | 1993-09-21 18 UTC |
| `AL111988` Joan | `EP131988` Miriam | 1988-10-23 06 UTC |

All six are documented crossers, and three kept their name across the basin change while three were renamed.
Joan/Miriam and Otto are standard textbook cases, which is a useful check that the detector finds what it
should.

## Method And Its Sensitivity

Identifiers are grouped by co-location: for every pair present at the same synoptic time, the great-circle
separation of centers is computed, and a pair is merged when it is an **Atlantic-to-Pacific** pair separated by
less than 150 km.

Same-basin proximity is never merged, at any distance. NHC does not assign two numbers to one system within a
basin, so two nearby same-basin identifiers are two distinct storms — an ordinary configuration during close
interaction. Merging them would destroy real cases.

An eastern-Pacific and a central-Pacific identifier are likewise never merged on proximity. Renumbering on a
basin crossing is an Atlantic-to-Pacific transit; `EP` and `CP` numbers denote genuinely distinct storms, so
the renumbering assumption does not transfer. No such pair occurs in the record, but the rule required one leg
to be Atlantic rather than merely differing in prefix.

The merge threshold turns out not to matter. The cross-basin separation distribution is degenerate: six pairs
at exactly 0.0 km, and **no cross-basin pair anywhere between 0 and 500 km**. Any threshold in that range
produces the same six merges, so the result is not an artifact of the 150 km choice.

## Review Queue

Fourteen pairs are co-located within 500 km at a shared time and are not merged. There is no lower bound on
this band: two of the fourteen are closer than the 150 km merge threshold, at 94 km and 134 km, and are held
back because they are same-basin rather than because of distance. They are recorded in
`agu-26/data/derived/identity_ambiguous_pairs.csv` for domain review.

| Pair | Separation | Season |
|---|---|---|
| `EP171990` / `EP181990` | 94 km | 1990 |
| `EP052024` / `EP062024` | 134 km | 2024 |
| `EP122005` / `EP132005` | 165 km | 2005 |
| `AL101995` / `AL121995` | 302 km | 1995 |
| `EP112018` / `EP122018` | 381 km | 2018 |
| `EP101988` / `EP171988` | 397 km | 1988 |
| `EP082001` / `EP092001` | 430 km | 2001 |
| `AL082023` / `AL112023` | 448 km | 2023 |
| `CP012013` / `CP022013` | 470 km | 2013 |
| `EP151993` / `EP161993` | 470 km | 1993 |
| `AL121990` / `AL141990` | 478 km | 1990 |
| `AL062023` / `AL112023` | 487 km | 2023 |
| `EP011985` / `EP031985` | 488 km | 1985 |
| `AL072004` / `AL082004` | 488 km | 2004 |

The closest three deserve attention. A 94 km separation between two numbered same-basin systems is close
enough that the pair should be checked against the season's storm history rather than assumed distinct.

## Result

* 1,572 identifiers resolve to 1,566 physical cyclones across the best-track record from 1982.
* In the case table, 1,400 identifiers resolve to 1,394 physical cyclones.
* Partition integrity holds: no physical cyclone spans two partitions, and no physical-time case occurs twice
  after deduplication. Both are asserted in `tcri.cases.assert_partition_integrity` and covered by tests.

## Outstanding

* The plan calls for IBTrACS `SID` and `USA_ATCF_ID` as the authoritative cross-basin key. This inspection uses
  track co-location instead. The six merges are unambiguous enough that IBTrACS is unlikely to change them, but
  the join has not been done and remains a freeze-gate item.
* **Sequential hand-offs are invisible to this method.** Merging requires a shared synoptic time, so a storm
  renamed across basins with a gap between its two tracks is never detected. Two cases exist in range:
  `AL031996`/`EP071996` (Cesar/Douglas, 6 h gap, 195 km) and `EP012008`/`AL012008` (Alma/Arthur, 12 h, 283 km).
  Both fall inside the fitting partition, so partition integrity holds today; the cost is to cyclone-clustered
  resampling, which treats one physical storm as two. The partition assertions cannot catch this, because
  unmerged identifiers carry distinct physical ids and pass silently.
* The 14 same-basin review pairs need domain sign-off.
* The deduplication rule needs domain sign-off.
