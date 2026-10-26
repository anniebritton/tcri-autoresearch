# `stext` data dictionary

Applies to the `*_ships.txt` files in `data/capture2026/`, `data/rt2026/stext/`, and `data/nhc-archive-stext/`. NOAA describes `stext` as diagnostic intermediate SHIPS
output containing predictor values and contributions, including rapid-intensification indicators.[1] It is
human-readable, semi-structured model guidance—not a stable rectangular table and not an official NHC forecast.

Blocks vary by basin, storm state, data availability, and model eligibility. Parse by headings and row labels,
not absolute line number.

## File identity and header

The filename follows `YYMMDDCC<basin><storm-number><season-year>_ships.txt`; see the data
[README](../README.md#real-time-files-and-their-identity) for storm-number rules and joining. The first banner identifies the
driving model version (for example GFS), basin, year, SHIPS product, IR/ocean-heat-content availability, storm
name and ATCF ID, and initialization time. These are presentation fields and should be retained as provenance.

## Primary intensity forecast table

| Row | Interpretation | Units | Source |
|---|---|---|---|
| `TIME (HR)` | Forecast lead relative to initialization, normally 0-168 h at 6 h initially and 12 h after 24 h in this display | h | capture |
| `V (KT) NO LAND` | SHIPS statistical-dynamical intensity forecast without inland-decay adjustment (`SHIP`) | kt | [2], capture |
| `V (KT) LAND` | Decay-SHIPS forecast with inland-decay adjustment (`DSHP`/DSHIPS) | kt | [2], capture |
| `V (KT) LGEM` | Logistic Growth Equation Model intensity forecast | kt | [2], capture |
| `Storm Type` | Display classification such as `TROP`, `SUBT`, or `EXTR` at each lead | category | capture |

NHC describes SHIPS as a multiple-regression statistical-dynamical model using climatology, persistence,
environmental atmosphere, and ocean predictors; DSHIPS adds inland decay; LGEM uses a simplified dynamical
growth framework and a subset of SHIPS predictors.[2]

## Environmental predictor display

These labels are display-scale versions of predictors described more fully in the
[`lsdiag` dictionary](lsdiag.md). They are already printed in physical/display units; do not apply
the `lsdiag` ×10 storage scale again.

| Row | Interpretation | Units/source |
|---|---|---|
| `SHEAR (KT)` | Deep-layer vertical-shear magnitude | kt; [3] |
| `SHEAR ADJ (KT)` | Shear adjustment predictor shown by the operational product | kt; capture |
| `SHEAR DIR` | Shear-vector heading; 90° denotes westerly shear in the predictor specification | degrees; [3] |
| `SST (C)` | Sea-surface temperature along forecast track | °C; [3] |
| `POT. INT. (KT)` | Maximum potential intensity | kt; [3] |
| `200 MB T (C)` | 200 hPa environmental temperature | °C; [3] |
| `200 MB VXT (C)` | 200 hPa symmetric-vortex temperature perturbation | °C; [3] |
| `TH_E DEV (C)` | Equivalent-potential-temperature departure predictor | °C; [3] |
| `700-500 MB RH` | Mid-level relative humidity | %; [3] |
| `MODEL VTX (KT)` | Model-vortex intensity diagnostic; `LOST` means the tracker no longer has the vortex | kt/status; capture |
| `850 MB ENV VOR` | 850 hPa environmental vorticity | 10⁻⁷ s⁻¹; [3] |
| `200 MB DIV` | 200 hPa divergence | 10⁻⁷ s⁻¹; [3] |
| `700-850 TADV` | 850-700 hPa temperature-advection predictor | displayed model scale; [3] |
| `LAND (KM)` | Distance to major landmass; negative display values occur after inland passage | km; [3], capture |
| `LAT (DEG N)`, `LONG(DEG W)` | Forecast-track position | degrees; [3] |
| `STM SPEED (KT)` | Forecast storm translation speed | kt; capture |
| `HEAT CONTENT` | Upper-ocean heat content | kJ cm⁻²; [3] |

The following prose diagnostics may appear immediately below the table: track model; initial heading/speed;
storm-motion components; prior 12 h maximum wind; steering-layer pressure; GOES IR brightness-temperature
statistics; and a preliminary rapid-intensification (RI) probability. Treat each as a named scalar with the unit
printed in the label. The preliminary `DV ≥ 35 kt in 36 h` value is not interchangeable with every probability in
the later multi-threshold RI matrix.

## Intensity-change contribution table

`INDIVIDUAL CONTRIBUTIONS TO INTENSITY CHANGE` decomposes the SHIPS forecast change at each lead. All rows are
additive contributions in knots; rounding means the displayed rows may not reproduce `TOTAL CHANGE` exactly.

| Row | Component represented |
|---|---|
| `SAMPLE MEAN CHANGE` | Development-sample mean intensity change |
| `SST POTENTIAL` | SST/maximum-potential-intensity contribution |
| `VERTICAL SHEAR MAG`, `VERTICAL SHEAR ADJ`, `VERTICAL SHEAR DIR` | Shear magnitude, adjustment, and direction contributions |
| `PERSISTENCE` | Recent intensity-change persistence |
| `200/250 MB TEMP.` | Upper-tropospheric temperature |
| `THETA_E EXCESS` | Equivalent-potential-temperature excess |
| `700-500 MB RH` | Mid-level moisture |
| `MODEL VTX TENDENCY` | Dynamical-model vortex tendency |
| `850 MB ENV VORTICITY`, `200 MB DIVERGENCE` | Environmental vorticity/divergence |
| `850-700 T ADVEC` | Lower-tropospheric temperature advection |
| `ZONAL STORM MOTION` | Zonal motion |
| `STEERING LEVEL PRES` | Steering-layer pressure |
| `DAYS FROM CLIM. PEAK` | Seasonal climatology |
| `GOES PREDICTORS` | Satellite infrared predictors |
| `OCEAN HEAT CONTENT` | Upper-ocean heat content |
| `RI POTENTIAL` | Rapid-intensification potential term |
| `TOTAL CHANGE` | Forecast intensity change relative to current maximum wind |

The physical predictor families are defined in CIRA's SHIPS predictor specification.[3] The contribution labels
and their additive presentation are taken directly from the captured operational product.[4]

## SHIPS rapid-intensification guidance

### Predictor table

The `SHIPS-RII PREDICTOR TABLE` reports, for a named threshold/window, each predictor's current value, its RI
training range, a 0-1 scaled value, and percent contribution. Predictors observed in the capture include:

| Product label | Interpretation |
|---|---|
| `12 HR PERSISTENCE` | Intensity change/persistence over the preceding 12 h |
| `MULTI-LAYER SHEAR` | Combined vertical-shear predictor |
| `OCEAN HEAT CONTENT` | Upper-ocean heat content |
| `MAXIMUM WIND` | Current maximum sustained wind |
| `STD DEV OF IR BR TEMP` | Spatial variability of infrared brightness temperature |
| `BL DRY-AIR FLUX` | Boundary-layer dry-air flux predictor |
| `POT = MPI-VMAX` | Difference between potential and current intensity |
| `Avg. IR BT 0-120 km` | Mean inner-core infrared brightness temperature |
| `D200` | 200 hPa divergence |
| `%area of TPW <45 mm upshear` | Fraction of the upshear quadrant below the TPW threshold |

The predictor meanings align with CIRA's field specification.[3] A displayed contribution is a model diagnostic,
not a causal attribution.

### Probabilities and thresholds

The product prints several threshold/window pairs such as `20 kt / 12 h`, `25/24`, `30/24`, `35/24`, `40/24`,
`45/36`, `55/48`, and `65/72`. For each pair, `SHIPS Prob RI` is the SHIPS-RII probability and the following ratio
compares it with the displayed climatological mean.

The `Matrix of RI probabilities` can contain rows labeled `SHIPS-RII`, `Logistic`, `Bayesian`, `Consensus`,
`DTOPS`, and `SDCON`. Preserve the method label, threshold, time window, and initialization identity with every
probability. Do not average method rows or substitute `Consensus` for `SHIPS-RII` without an explicit analysis
decision. These labels are operational product labels; the cited public predictor document does not fully
specify every 2026 matrix algorithm.

## Optional diagnostic blocks

| Heading | Interpretation | Parsing note |
|---|---|---|
| `ANNULAR HURRICANE INDEX (AHI)` | Annular-structure screening and 0-100 fit index | Keep screen pass/fail counts and status text with the score |
| `PROBLTY OF AT LEAST 1 SCNDRY EYEWL FORMTN EVENT` | Secondary-eyewall-formation probabilities for interval and cumulative windows | Distinguish `CLIMO(%)` from full-model `PROB(%)` |
| `DSHIPS INTENSITY FORECAST ADJUSTED RELATIVE TO ONSET OF ERC WEAKENING PHASE` | DSHIPS scenarios conditioned on possible eyewall-replacement-cycle timing | `DIS` is a dissipation status, not a wind speed |

Not every file includes or successfully runs every block. Absence of a block is not a zero probability.

## Missing and status tokens

| Token/pattern | Interpretation |
|---|---|
| `LOST` | Model vortex not tracked at that lead |
| `DIS` | Dissipated in the displayed scenario |
| `xx.x`, `xxx.x` | Missing/unavailable formatted latitude or longitude |
| `N/A` | Diagnostic not available or not applicable |
| `9999`, `999.0%`, or similar all-9 values | Numeric sentinel; convert to missing after checking the field width/context |
| Missing row/block | Product not emitted or model not run; never coerce to zero |

## References

1. [NOAA/NHC, *Automated Tropical Cyclone Forecast (ATCF) Data Files / Text Files*](https://ftp.nhc.noaa.gov/atcf/README), updated 2024-05-24.
2. [NOAA/NHC, *Numerical Models—Statistical Models*](https://www.nhc.noaa.gov/modelsummary.shtml).
3. [CIRA, *SHIPS Predictor Files*](https://rammb.cira.colostate.edu/research/tropical_cyclones/ships/data/ships_predictor_file_2022.pdf), updated 2022-05-04.
4. [NOAA/NHC live `stext` directory](https://ftp.nhc.noaa.gov/atcf/stext/), source of the captured operational records.
