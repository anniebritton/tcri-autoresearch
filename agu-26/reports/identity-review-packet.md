# Identity Review Packet

Decision sheet for the physical-cyclone identity questions that need domain sign-off.
Prepared for the domain reviewer; no item below has been reviewed yet.
Nothing here changes the mapping or the deduplication rule; the reviewer's decisions are applied afterwards.

Regenerate with `uv run python scripts/identity_review_packet.py` after `tcri resolve-identity`.
Inputs are `identity_ambiguous_pairs.csv`, `best_track.parquet`, `cases.parquet`, and `identity_mapping.parquet` in `agu-26/data/derived/`, built from the pinned HURDAT2 and CIRA developmental files.
Background: [`identity-inspection.md`](identity-inspection.md).

Eligibility is given as a partition name only; best-track winds, outcomes, and scores are omitted.
HURDAT2 status is shown as stage only (tropical, subtropical, extratropical, other), because the depression, storm, and hurricane codes are wind bands that would bound an outcome wind.

## Same-Basin Review Pairs

14 pairs of identifiers in the same basin are within 500 km of each other at a shared synoptic time.
The current method never merges a same-basin pair; each decision confirms or overturns the assumption that the pair is two storms.
Pairs are ordered by minimum separation.

| # | Pair | Names | Minimum separation | Season |
|---|---|---|---|---|
| 1 | `EP171990` / `EP181990` | Norbert / Unnamed | 94 km | 1990 |
| 2 | `EP052024` / `EP062024` | Emilia / Fabio | 134 km | 2024 |
| 3 | `EP122005` / `EP132005` | Lidia / Max | 165 km | 2005 |
| 4 | `AL101995` / `AL121995` | Iris / Karen | 302 km | 1995 |
| 5 | `EP112018` / `EP122018` | Ileana / John | 381 km | 2018 |
| 6 | `EP101988` / `EP171988` | John / Unnamed | 397 km | 1988 |
| 7 | `EP082001` / `EP092001` | Gil / Henriette | 430 km | 2001 |
| 8 | `AL082023` / `AL112023` | Franklin / Jose | 448 km | 2023 |
| 9 | `CP012013` / `CP022013` | Pewa / Unala | 470 km | 2013 |
| 10 | `EP151993` / `EP161993` | Max / Norma | 470 km | 1993 |
| 11 | `AL121990` / `AL141990` | Josephine / Lili | 478 km | 1990 |
| 12 | `AL062023` / `AL112023` | Gert / Jose | 487 km | 2023 |
| 13 | `EP011985` / `EP031985` | Andres / Carlos | 488 km | 1985 |
| 14 | `AL072004` / `AL082004` | Gaston / Hermine | 488 km | 2004 |

### 1. `EP171990` Norbert And `EP181990` Unnamed

| | `EP171990` | `EP181990` |
|---|---|---|
| HURDAT2 name | NORBERT | UNNAMED |
| First fix | 1990-09-10 00 UTC | 1990-09-09 18 UTC |
| Last fix | 1990-09-19 12 UTC | 1990-09-12 18 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `fit` | eligible cases in `fit` |

* Minimum separation: 94 km at 1990-09-12 18 UTC.
* Tracks in time: overlap of 66 h; 12 shared fix times, 4 within 500 km.

![EP171990 and EP181990 tracks](figures/identity-review/EP171990_EP181990.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 2. `EP052024` Emilia And `EP062024` Fabio

| | `EP052024` | `EP062024` |
|---|---|---|
| HURDAT2 name | EMILIA | FABIO |
| First fix | 2024-08-04 12 UTC | 2024-08-05 06 UTC |
| Last fix | 2024-08-10 18 UTC | 2024-08-08 00 UTC |
| Stage at closest approach | tropical | other |
| Developmental cases | no developmental cases (season after the developmental record) | no developmental cases (season after the developmental record) |

* No effect on any partition: neither identifier has developmental cases.
* Minimum separation: 134 km at 2024-08-08 00 UTC.
* Tracks in time: overlap of 66 h; 12 shared fix times, 5 within 500 km.

![EP052024 and EP062024 tracks](figures/identity-review/EP052024_EP062024.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 3. `EP122005` Lidia And `EP132005` Max

| | `EP122005` | `EP132005` |
|---|---|---|
| HURDAT2 name | LIDIA | MAX |
| First fix | 2005-09-17 12 UTC | 2005-09-17 12 UTC |
| Last fix | 2005-09-19 00 UTC | 2005-09-22 12 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `fit` | eligible cases in `fit` |

* Minimum separation: 165 km at 2005-09-19 00 UTC.
* Tracks in time: overlap of 36 h; 7 shared fix times, 5 within 500 km.

![EP122005 and EP132005 tracks](figures/identity-review/EP122005_EP132005.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 4. `AL101995` Iris And `AL121995` Karen

| | `AL101995` | `AL121995` |
|---|---|---|
| HURDAT2 name | IRIS | KAREN |
| First fix | 1995-08-22 12 UTC | 1995-08-26 12 UTC |
| Last fix | 1995-09-07 12 UTC | 1995-09-03 00 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `fit` | eligible cases in `fit` |

* Minimum separation: 302 km at 1995-09-03 00 UTC.
* Tracks in time: overlap of 180 h; 31 shared fix times, 4 within 500 km.

![AL101995 and AL121995 tracks](figures/identity-review/AL101995_AL121995.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 5. `EP112018` Ileana And `EP122018` John

| | `EP112018` | `EP122018` |
|---|---|---|
| HURDAT2 name | ILEANA | JOHN |
| First fix | 2018-08-04 18 UTC | 2018-08-05 12 UTC |
| Last fix | 2018-08-07 06 UTC | 2018-08-13 18 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `validation` | eligible cases in `validation` |

* Minimum separation: 381 km at 2018-08-07 06 UTC.
* Tracks in time: overlap of 42 h; 8 shared fix times, 2 within 500 km.

![EP112018 and EP122018 tracks](figures/identity-review/EP112018_EP122018.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 6. `EP101988` John And `EP171988` Unnamed

| | `EP101988` | `EP171988` |
|---|---|---|
| HURDAT2 name | JOHN | UNNAMED |
| First fix | 1988-08-16 18 UTC | 1988-08-14 00 UTC |
| Last fix | 1988-08-21 06 UTC | 1988-08-16 18 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `fit` | no developmental cases |

* Minimum separation: 397 km at 1988-08-16 18 UTC.
* Tracks in time: overlap of 0 h; 1 shared fix time, 1 within 500 km.
* `EP171988`'s last fix is at the same time as `EP101988`'s first fix.

![EP101988 and EP171988 tracks](figures/identity-review/EP101988_EP171988.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 7. `EP082001` Gil And `EP092001` Henriette

| | `EP082001` | `EP092001` |
|---|---|---|
| HURDAT2 name | GIL | HENRIETTE |
| First fix | 2001-09-04 06 UTC | 2001-09-04 12 UTC |
| Last fix | 2001-09-09 18 UTC | 2001-09-08 12 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `fit` | eligible cases in `fit` |

* Minimum separation: 430 km at 2001-09-08 12 UTC.
* Tracks in time: overlap of 96 h; 17 shared fix times, 2 within 500 km.

![EP082001 and EP092001 tracks](figures/identity-review/EP082001_EP092001.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 8. `AL082023` Franklin And `AL112023` Jose

| | `AL082023` | `AL112023` |
|---|---|---|
| HURDAT2 name | FRANKLIN | JOSE |
| First fix | 2023-08-19 18 UTC | 2023-08-29 00 UTC |
| Last fix | 2023-09-09 18 UTC | 2023-09-01 18 UTC |
| Stage at closest approach | extratropical | tropical |
| Developmental cases | eligible cases in `locked_test` | eligible cases in `locked_test` |

* Minimum separation: 448 km at 2023-09-01 18 UTC.
* Tracks in time: overlap of 90 h; 16 shared fix times, 1 within 500 km.

![AL082023 and AL112023 tracks](figures/identity-review/AL082023_AL112023.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 9. `CP012013` Pewa And `CP022013` Unala

| | `CP012013` | `CP022013` |
|---|---|---|
| HURDAT2 name | PEWA | UNALA |
| First fix | 2013-08-15 00 UTC | 2013-08-12 06 UTC |
| Last fix | 2013-08-25 06 UTC | 2013-08-19 06 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | no developmental cases (basin not in the developmental files) | no developmental cases (basin not in the developmental files) |

* No effect on any partition: neither identifier has developmental cases.
* Minimum separation: 470 km at 2013-08-19 06 UTC.
* Tracks in time: overlap of 102 h; 18 shared fix times, 1 within 500 km.

![CP012013 and CP022013 tracks](figures/identity-review/CP012013_CP022013.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 10. `EP151993` Max And `EP161993` Norma

| | `EP151993` | `EP161993` |
|---|---|---|
| HURDAT2 name | MAX | NORMA |
| First fix | 1993-09-30 00 UTC | 1993-10-02 18 UTC |
| Last fix | 1993-10-04 00 UTC | 1993-10-06 12 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `fit` | eligible cases in `fit` |

* Minimum separation: 470 km at 1993-10-04 00 UTC.
* Tracks in time: overlap of 30 h; 6 shared fix times, 1 within 500 km.

![EP151993 and EP161993 tracks](figures/identity-review/EP151993_EP161993.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 11. `AL121990` Josephine And `AL141990` Lili

| | `AL121990` | `AL141990` |
|---|---|---|
| HURDAT2 name | JOSEPHINE | LILI |
| First fix | 1990-09-21 06 UTC | 1990-10-06 06 UTC |
| Last fix | 1990-10-06 12 UTC | 1990-10-15 12 UTC |
| Stage at closest approach | tropical | subtropical |
| Developmental cases | eligible cases in `fit` | eligible cases in `fit` |

* Minimum separation: 478 km at 1990-10-06 06 UTC.
* Tracks in time: overlap of 6 h; 2 shared fix times, 1 within 500 km.

![AL121990 and AL141990 tracks](figures/identity-review/AL121990_AL141990.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 12. `AL062023` Gert And `AL112023` Jose

| | `AL062023` | `AL112023` |
|---|---|---|
| HURDAT2 name | GERT | JOSE |
| First fix | 2023-08-19 00 UTC | 2023-08-29 00 UTC |
| Last fix | 2023-09-04 12 UTC | 2023-09-01 18 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `locked_test` | eligible cases in `locked_test` |

* Minimum separation: 487 km at 2023-09-01 00 UTC.
* Tracks in time: overlap of 90 h; 16 shared fix times, 2 within 500 km.

![AL062023 and AL112023 tracks](figures/identity-review/AL062023_AL112023.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 13. `EP011985` Andres And `EP031985` Carlos

| | `EP011985` | `EP031985` |
|---|---|---|
| HURDAT2 name | ANDRES | CARLOS |
| First fix | 1985-06-05 18 UTC | 1985-06-07 18 UTC |
| Last fix | 1985-06-12 06 UTC | 1985-06-10 18 UTC |
| Stage at closest approach | tropical | tropical |
| Developmental cases | eligible cases in `fit` | eligible cases in `fit` |

* Minimum separation: 488 km at 1985-06-10 18 UTC.
* Tracks in time: overlap of 72 h; 13 shared fix times, 1 within 500 km.

![EP011985 and EP031985 tracks](figures/identity-review/EP011985_EP031985.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

### 14. `AL072004` Gaston And `AL082004` Hermine

| | `AL072004` | `AL082004` |
|---|---|---|
| HURDAT2 name | GASTON | HERMINE |
| First fix | 2004-08-27 12 UTC | 2004-08-27 18 UTC |
| Last fix | 2004-09-03 00 UTC | 2004-08-31 12 UTC |
| Stage at closest approach | tropical | extratropical |
| Developmental cases | eligible cases in `fit` | eligible cases in `fit` |

* Minimum separation: 488 km at 2004-08-31 12 UTC.
* Tracks in time: overlap of 90 h; 16 shared fix times, 1 within 500 km.

![AL072004 and AL082004 tracks](figures/identity-review/AL072004_AL082004.svg)

Decision: [ ] merge  [ ] keep separate   Reason: ____

## Deduplication Rule

A basin-crossing storm appears in both developmental files during the crossing, so one physical case can arrive twice under two identifiers.
The current rule keeps one record per physical cyclone and initialization time:

1. prefer the record whose own best track has a fix 24 h after initialization;
2. then the record with more non-missing allowlisted predictors;
3. then the earlier (basin, storm number), which keeps the Atlantic leg.

Steps 2 and 3 compare predictor counts, not values; where the two records' values differ, the choice changes what a candidate sees.
Where both records have a fix 24 h later, both carry the same label, so the choice never changes a label.

Decision on the rule: [ ] accept  [ ] change   Reason: ____

The rule resolves 75 physical-time cases, 26 of them ineligible under either choice.
Each row names the record kept, the step that decided it, whether the two records' predictor values are identical, and whether the choice can affect eligibility.

### `AL022022` (`AL022022` / `EP042022`), partition `locked_test`

Allowlisted predictors whose values differ between the records in at least one row: `CFLX_h+000`, `ND16_h+000`, `ND18_h+000`, `ND20_h+000`, `ND22_h+000`, `ND24_h+000`, `ND26_h+000`, `ND28_h+000`, `NDFR_h+000`, `NDML_h+000`, `NO20_h+000`, `NOHC_h+000`, `NSST_h+000`, `NSTA_h+000`, `NTFR_h+000`, `NTMX_h+000`.

| Initialization | Kept | Removed | Why | Predictor values | Eligibility | Decision |
|---|---|---|---|---|---|---|
| 2022-07-01 06 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (107 predictors each); basin, storm-number order | differ in 14 columns | ineligible under either choice; cannot affect any result | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-01 12 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (115 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-01 18 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-02 00 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-02 06 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-02 12 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | differ in 1 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-02 18 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-03 00 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-03 06 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-03 12 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-03 18 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-04 00 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-04 06 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 1 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-04 12 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 1 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-04 18 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-05 00 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-05 06 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-05 12 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-05 18 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 1 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-06 00 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 14 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-06 06 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-06 12 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-06 18 UTC | `EP042022` | `AL022022` | step 2: more allowlisted predictors present (122 vs 121) | differ in 14 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-07 00 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-07 06 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | differ in 13 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-07 12 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-07 18 UTC | `AL022022` | `EP042022` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-08 00 UTC | `AL022022` | `EP042022` | step 2: more allowlisted predictors present (122 vs 120) | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-08 06 UTC | `AL022022` | `EP042022` | step 2: more allowlisted predictors present (122 vs 120) | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-08 12 UTC | `AL022022` | `EP042022` | step 2: more allowlisted predictors present (122 vs 120) | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-08 18 UTC | `AL022022` | `EP042022` | step 2: more allowlisted predictors present (122 vs 120) | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-09 00 UTC | `AL022022` | `EP042022` | step 2: more allowlisted predictors present (122 vs 120) | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-09 06 UTC | `AL022022` | `EP042022` | step 2: more allowlisted predictors present (122 vs 119) | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |
| 2022-07-09 12 UTC | `AL022022` | `EP042022` | step 2: more allowlisted predictors present (122 vs 119) | differ in 15 columns | eligible under either choice | [ ] keep `AL022022` [ ] keep `EP042022` |

### `AL081993` (`AL081993` / `EP141993`), partition `fit`

Allowlisted predictors whose values differ between the records in at least one row: `CD20_h-006`, `CD20_h-012`, `CD26_h-006`, `CD26_h-012`, `COHC_h-006`, `COHC_h-012`, `CSST_h-006`, `CSST_h-012`, `DSST_h-006`, `DSST_h-012`, `DSTA_h-006`, `DSTA_h-012`, `HE05_h+000`, `HE07_h+000`, `NAGE_h+000`, `NAGE_h-006`, `NAGE_h-012`, `OAGE_h+000`, `OAGE_h-006`, `OAGE_h-012`, `REFC_h+000`, `RSST_h-006`, `RSST_h-012`.

| Initialization | Kept | Removed | Why | Predictor values | Eligibility | Decision |
|---|---|---|---|---|---|---|
| 1993-09-21 18 UTC | `EP141993` | `AL081993` | step 1: only the kept record has a best-track fix 24 h later | differ in 23 columns | ineligible under either choice; cannot affect any result | [ ] keep `AL081993` [ ] keep `EP141993` |

### `AL111988` (`AL111988` / `EP131988`), partition `fit`

Allowlisted predictors whose values differ between the records in at least one row: `CD20_h-006`, `CD20_h-012`, `CD26_h-006`, `CD26_h-012`, `COHC_h-006`, `COHC_h-012`, `CSST_h-006`, `CSST_h-012`, `DSST_h-006`, `DSST_h-012`, `DSTA_h-006`, `DSTA_h-012`, `HE05_h+000`, `HE07_h+000`, `NAGE_h+000`, `NAGE_h-006`, `NAGE_h-012`, `OAGE_h+000`, `OAGE_h-006`, `OAGE_h-012`, `RSST_h-006`, `RSST_h-012`.

| Initialization | Kept | Removed | Why | Predictor values | Eligibility | Decision |
|---|---|---|---|---|---|---|
| 1988-10-23 06 UTC | `EP131988` | `AL111988` | step 1: only the kept record has a best-track fix 24 h later | differ in 22 columns | eligibility depends on the choice | [ ] keep `AL111988` [ ] keep `EP131988` |

### `AL132022` (`AL132022` / `EP182022`), partition `locked_test`

Allowlisted predictors whose values differ between the records in at least one row: `CFLX_h+000`, `ND16_h+000`, `ND18_h+000`, `ND20_h+000`, `ND22_h+000`, `ND24_h+000`, `ND26_h+000`, `ND28_h+000`, `NDFR_h+000`, `NDML_h+000`, `NO20_h+000`, `NOHC_h+000`, `NSST_h+000`, `NSTA_h+000`, `NTFR_h+000`, `NTMX_h+000`.

| Initialization | Kept | Removed | Why | Predictor values | Eligibility | Decision |
|---|---|---|---|---|---|---|
| 2022-10-07 00 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (108 predictors each); basin, storm-number order | differ in 15 columns | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-07 06 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (115 predictors each); basin, storm-number order | differ in 15 columns | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-07 12 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 13 columns | eligible under either choice | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-07 18 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 14 columns | eligible under either choice | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-08 00 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 14 columns | eligible under either choice | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-08 06 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 9 columns | eligible under either choice | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-08 12 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 11 columns | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-08 18 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-09 00 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-09 06 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 1 columns | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-09 12 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (114 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-09 18 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (123 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-10 00 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (123 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-10 06 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (123 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |
| 2022-10-10 12 UTC | `AL132022` | `EP182022` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL132022` [ ] keep `EP182022` |

### `AL162016` (`AL162016` / `EP222016`), partition `validation`

Allowlisted predictors whose values differ between the records in at least one row: `CFLX_h+000`, `ND16_h+000`, `ND18_h+000`, `ND20_h+000`, `ND22_h+000`, `ND24_h+000`, `ND26_h+000`, `ND28_h+000`, `NDML_h+000`, `NO20_h+000`, `NOHC_h+000`, `NSST_h+000`, `NSTA_h+000`, `NTFR_h+000`, `NTMX_h+000`.

| Initialization | Kept | Removed | Why | Predictor values | Eligibility | Decision |
|---|---|---|---|---|---|---|
| 2016-11-20 18 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (108 predictors each); basin, storm-number order | differ in 10 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-21 00 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (115 predictors each); basin, storm-number order | differ in 14 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-21 06 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 13 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-21 12 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 14 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-21 18 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 13 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-22 00 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 11 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-22 06 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 11 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-22 12 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 15 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-22 18 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 11 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-23 00 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 11 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-23 06 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 1 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-23 12 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 1 columns | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-23 18 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-24 00 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-24 06 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-24 12 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-24 18 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-25 00 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-25 06 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-25 12 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | eligible under either choice | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-25 18 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (120 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-26 00 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | identical | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-26 06 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (121 predictors each); basin, storm-number order | differ in 1 columns | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |
| 2016-11-26 12 UTC | `AL162016` | `EP222016` | step 3: same on steps 1-2 (122 predictors each); basin, storm-number order | differ in 1 columns | ineligible under either choice; cannot affect any result | [ ] keep `AL162016` [ ] keep `EP222016` |

## Sequential Hand-Offs, Decided 2026-10-15 UTC

Track overlap cannot detect a storm renamed across basins when its two tracks share no synoptic time.
Both cases in range were decided by Annie Britton on 2026-10-15 UTC and are recorded in `tcri.identity.MANUAL_MERGES`; they need no further decision.

| First leg | Second leg | Gap | Distance across gap | Decision | Same physical id in mapping |
|---|---|---|---|---|---|
| `AL031996` Cesar | `EP071996` Douglas | 6 h | 195 km | merged by review | yes |
| `EP012008` Alma | `AL012008` Arthur | 12 h | 283 km | kept separate | no |
