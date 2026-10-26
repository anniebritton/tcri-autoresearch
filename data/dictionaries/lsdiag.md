# `lsdiag` data dictionary

Applies to the real-time `*_lsdiag.dat` files in `data/capture2026/` and `data/rt2026/lsdiag/`, the real-time input files for the SHIPS regression model.
NOAA calls these model-input files; they are not official forecasts or verifying observations.[1]

The closest public field specification is CIRA's 2022 retrospective SHIPS predictor document.[2] The 2026 live
files differ from that document: they omit some retrospective rows and add ocean-analysis families. Definitions
below come from [2] unless a row is marked **capture** (directly observable in the retained 2026 files) or
**inference** (a structural mapping that needs confirmation before scientific use).

## Parsing contract

| Property | Interpretation | Source |
|---|---|---|
| Encoding/layout | ASCII, fixed-width records; one descriptor at the right end of every row | [2], capture |
| Case boundary | `HEAD` begins a case and `LAST` ends it; each retained file contains one case | [2], capture |
| Time axis | `TIME` is hours relative to initialization. Current files show `-12`, `-6`, `0`, then 6-hourly through `120`. | capture |
| Alignment | Values occupy five-character time slots. Many rows leave the `-12`/`-6` slots blank and begin at hour 0. Do not use a simple whitespace split to align time-series values. | capture |
| Missing | `9999` means unavailable; blank leading slots mean that the row does not cover those time positions | [2], capture |
| Scaling | Many values are stored as physical value times 10, 100, or a stated power of ten. Apply the scale in the dictionary; do not infer scale from magnitude. | [2] |
| Centering | Predictors are storm-centered unless a definition names the NCEP/GFS vortex center or another center | [2] |
| Trailing text | A descriptor can have ancillary text (for example `LON W` or an ocean-product number). It is not another time-series value. Only the `RSST` number is publicly documented as analysis age in days.[2] | [2], capture |

## Identity and track records

| Descriptor | Meaning | Units/scale | Source |
|---|---|---|---|
| `HEAD` | Four-character storm name, `YYMMDD`, UTC cycle, maximum wind, latitude, longitude, minimum sea-level pressure, ATCF storm ID, and record marker | kt; degrees; hPa | [2] |
| `TIME` | Relative time for the fixed-width value slots | h | [2], capture |
| `DELV` | Intensity change relative to hour 0; land-crossing intervals may be missing | kt | [2] |
| `LAT` | Storm latitude versus time | degrees north × 10 | [2] |
| `LON` | Storm longitude versus time; retained files append `W` | degrees west × 10 | [2], capture |
| `DTL` | Distance to nearest major landmass versus time | km | [2] |
| `LAST` | End-of-case marker | n/a | [2] |

The public retrospective schema also documents `VMAX`, `MSLP`, `TYPE`, `HIST`, and `INCV`, but those rows are
not present in this retained real-time schema. Their absence should not be converted into zero-valued fields.

## Sea-surface and upper-ocean records

| Descriptor/family | Meaning | Units/scale | Source/status |
|---|---|---|---|
| `CSST` | Climatological sea-surface temperature (SST) | °C × 10 | [2] |
| `RSST` | Weekly Reynolds SST; trailing number is analysis age | °C × 10; age in days | [2] |
| `DSST` | Daily Reynolds SST | °C × 10 | [2] |
| `DSTA` | Daily Reynolds SST averaged at the center and points 50 km north/east/south/west | °C × 10 | [2] |
| `CD20`, `CD26` | Climatological depths of the 20 °C and 26 °C isotherms from 2005-2010 NCODA analyses | m | [2] |
| `COHC` | Climatological ocean heat content | kJ cm⁻² | [2] |
| `XDST` | Climatological value of daily Reynolds SST | °C × 10 | [2] |
| `XNST`, `XOHC` | Climatological counterparts of documented NCODA SST and heat-content variables | same as `NSST`, `NOHC` | [2] |
| `NSST` | SST from the NCODA analysis | °C × 10 | [2] |
| `NSTA` | NCODA SST, five-point spatial average as for `DSTA` | °C × 10 | [2] |
| `NTMX` | Maximum temperature in the NCODA vertical profile | °C × 10 | [2] |
| `NDTX` | Depth of that maximum temperature; called `NDMX` in the 2022 prose but `NDTX` in the retained schema | m | [2], capture |
| `NDML` | Mixed-layer depth, normally where temperature is 0.5 °C colder than the surface; rare inversions may be negative | m | [2] |
| `ND30`, `ND28`, `ND26`, `ND24`, `ND22`, `ND20`, `ND18`, `ND16` | NCODA depth of the named-temperature isotherm | m | [2] |
| `NDFR` | Depth of the lowest NCODA model level | m | [2] |
| `NTFR` | Temperature at the lowest NCODA model level | °C × 10 | [2] |
| `NOHC` | NCODA ocean heat content relative to the 26 °C isotherm | kJ cm⁻² | [2] |
| `NO20` | NCODA ocean heat content relative to the 20 °C isotherm | kJ cm⁻² | [2] |
| `YDST`, `YNST`, `YOHC` | Additional climatological/reference-looking ocean rows parallel to `XDST`, `XNST`, `XOHC`; the exact source system and semantics are not defined in [2] | unknown; values resemble corresponding `X*` scales | **capture; do not use scientifically without source confirmation** |
| `SSST`, `SSTA` | Additional operational SST family, structurally parallel to `NSST`, `NSTA` | apparently °C × 10 | **inference from row order/naming; source system undocumented in [2]** |
| `STMX`, `SDTX`, `SDML` | Additional profile family, structurally parallel to `NTMX`, `NDTX`, `NDML` | apparently °C × 10; m; m | **inference** |
| `SD30`, `SD28`, `SD26`, `SD24`, `SD22`, `SD20`, `SD18`, `SD16` | Additional profile-family isotherm depths | apparently m | **inference** |
| `SDFR`, `STFR`, `SOHC`, `SO20` | Additional profile-family lowest-level depth/temperature and heat-content fields, parallel to `NDFR`, `NTFR`, `NOHC`, `NO20` | apparently m; °C × 10; kJ cm⁻² | **inference** |

## Thermodynamic and moisture environment

| Descriptor | Meaning | Units/scale | Source |
|---|---|---|---|
| `E000` | 1000 hPa equivalent potential temperature, averaged 200-800 km from center | K × 10 | [2] |
| `EPOS`, `ENEG` | Mean positive/negative difference between surface-parcel and environmental equivalent potential temperature; `ENEG` omits the minus sign | °C × 10 | [2] |
| `EPSS`, `ENSS` | As `EPOS`/`ENEG`, compared with saturated environmental equivalent potential temperature | °C × 10 | [2] |
| `RHLO`, `RHMD`, `RHHI` | Relative humidity in 850-700, 700-500, and 500-300 hPa layers, averaged 200-800 km | % | [2] |
| `T000` | 1000 hPa temperature, averaged 200-800 km | °C × 10 | [2] |
| `R000` | 1000 hPa relative humidity, averaged 200-800 km | % | [2] |
| `Z000` | 1000 hPa height departure from the U.S. Standard Atmosphere | m | [2] |
| `T150`, `T200`, `T250` | Temperature at named pressure level, averaged 200-800 km | °C × 10 | [2] |
| `VVAV` | Mean 0-15 km parcel vertical velocity including entrainment, ice phase, and condensate weight | m s⁻¹ × 100 | [2] |
| `VMFX` | Density-weighted version of `VVAV` | m s⁻¹ × 100 | [2] |
| `VVAC` | `VVAV` using 0-500 km soundings with the GFS vortex removed | m s⁻¹ × 100 | [2] |
| `O500`, `O700` | Pressure vertical velocity at 500/700 hPa, averaged 0-1000 km | hPa day⁻¹ | [2] |
| `CFLX` | Dry-air predictor based on the surface-moisture-flux difference between observed GFS humidity and air mixed from 500 hPa to the surface | source document gives no scale | [2] |

## Wind, vorticity, shear, and vortex structure

| Descriptor | Meaning | Units/scale | Source |
|---|---|---|---|
| `U200` | 200 hPa zonal wind, 200-800 km average | kt × 10 | [2] |
| `U20C`, `V20C` | 200 hPa zonal/meridional wind, 0-500 km average | kt × 10 | [2] |
| `PSLV` | At hour 0, steering-layer center-of-mass pressure plus packed motion, environmental-flow, constraint, and vertical-weight diagnostics in later fixed slots; see [2] before parsing | hPa plus mixed packed scales | [2] |
| `Z850` | 850 hPa vorticity, 0-1000 km average | s⁻¹ × 10⁷ | [2] |
| `D200` | 200 hPa divergence, 0-1000 km average | s⁻¹ × 10⁷ | [2] |
| `REFC`, `PEFC` | Relative/planetary eddy momentum-flux convergence, 100-600 km average | m s⁻¹ day⁻¹ | [2] |
| `TLAT`, `TLON` | Latitude/longitude of the 850 hPa vortex center in the NCEP analysis | degrees × 10 | [2] |
| `TWAC`, `TWXC` | Mean (0-600 km) and maximum symmetric tangential wind at 850 hPa | m s⁻¹ × 10 | [2] |
| `G150`, `G200`, `G250` | Symmetric-vortex temperature perturbation from gradient thermal wind at named level, averaged 200-800 km | °C × 10 | [2] |
| `V000`, `V850`, `V500`, `V300` | Azimuthal-mean tangential wind at 500 km radius and named pressure level | m s⁻¹ × 10 | [2] |
| `TGRD` | 850-700 hPa temperature-gradient magnitude, 0-500 km average | °C m⁻¹ × 10⁷ | [2] |
| `TADV` | 850-700 hPa temperature advection, 0-500 km average | °C s⁻¹ × 10⁶ | [2] |
| `PENC` | Azimuthal-mean surface pressure at the outer vortex edge | (hPa − 1000) × 10 | [2] |
| `SHRD`, `SHTD` | 850-200 hPa shear magnitude and heading, 200-800 km; 90° is westerly shear | kt × 10; degrees | [2] |
| `SHRS`, `SHTS` | 850-500 hPa shear magnitude and heading | kt × 10; degrees | [2] |
| `SHRG` | Generalized 850-200 hPa shear using levels from 1000 to 100 hPa | kt × 10 | [2] |
| `SHDC`, `SDDC` | Vortex-removed counterpart of `SHRD` and its heading, averaged 0-500 km about the 850 hPa vortex center | kt × 10; degrees | [2] |
| `SHGC` | Vortex-removed counterpart of `SHRG`, averaged 0-500 km about the 850 hPa vortex center | kt × 10 | [2] |
| `DIVC` | `D200` centered at the 850 hPa vortex location | s⁻¹ × 10⁷ | [2] |
| `PENV` | Surface pressure averaged 200-800 km | (hPa − 1000) × 10 | [2] |
| `VMPI` | Emanuel-equation maximum potential intensity | kt | [2] |
| `HE07`, `HE05` | Storm-motion-relative helicity over 1000-700 and 1000-500 hPa, averaged 200-800 km | m² s⁻² × 10 | [2] |

## Total precipitable water records

`MTPW` packs 21 hour-0 GFS total-precipitable-water (TPW) diagnostics into fixed slots. `PW01`-`PW21` are their
time-dependent counterparts in the same order.[2]

| Position/row | Meaning | Units/scale |
|---|---|---|
| 1 / `PW01` | 0-200 km mean TPW | mm × 10 |
| 2 / `PW02` | 0-200 km TPW standard deviation | mm × 10 |
| 3-4 / `PW03`, `PW04` | 200-400 km mean and standard deviation | mm × 10 |
| 5-6 / `PW05`, `PW06` | 400-600 km mean and standard deviation | mm × 10 |
| 7-8 / `PW07`, `PW08` | 600-800 km mean and standard deviation | mm × 10 |
| 9-10 / `PW09`, `PW10` | 800-1000 km mean and standard deviation | mm × 10 |
| 11-12 / `PW11`, `PW12` | 0-400 km mean and standard deviation | mm × 10 |
| 13-14 / `PW13`, `PW14` | 0-600 km mean and standard deviation | mm × 10 |
| 15-16 / `PW15`, `PW16` | 0-800 km mean and standard deviation | mm × 10 |
| 17-18 / `PW17`, `PW18` | 0-1000 km mean and standard deviation | mm × 10 |
| 19 / `PW19` | Area below 45 mm TPW in the 0-500 km, 90° upshear quadrant | % |
| 20 / `PW20` | Mean TPW in that upshear quadrant | mm × 10 |
| 21 / `PW21` | 0-500 km mean TPW | mm × 10 |

## Satellite and image-derived records

| Descriptor | Meaning | Units/scale | Source |
|---|---|---|---|
| `IR00` | Packed 20-value GOES infrared record at initialization; positions are detailed below | mixed | [2] |
| `IRM1`, `IRM3` | Same packed IR record at approximately 1.5 h and 3 h before initialization | mixed | [2] |
| `IRXX` | Proxy IR record generated from non-satellite predictors; intended only to fill missing `IR00` | mixed | [2] |
| `PC00`, `PCM1`, `PCM3` | IR-image principal components and related variables at 0, −1.5, and −3 h | source document gives no component scales | [2] |

`IR00`/`IRM1`/`IRM3` positions: (1) image time `hhmm` relative to the case; (2-3) mean and standard deviation of
GOES channel-4 brightness temperature at 0-200 km; (4-5) the same at 100-300 km; (6-11) percent of the 50-200 km
area colder than −10, −20, −30, −40, −50, and −60 °C; (12-13) maximum and mean brightness temperature at
0-30 km; (14) radius of the maximum; (15-16) minimum and mean brightness temperature at 20-120 km; (17) radius
of the minimum; and (18-20) storm-size estimation variables. Temperatures are °C × 10, radii are km, and areas
are percent.[2]

## References

1. [NOAA/NHC, *Automated Tropical Cyclone Forecast (ATCF) Data Files / Text Files*](https://ftp.nhc.noaa.gov/atcf/README), updated 2024-05-24.
2. [CIRA, *SHIPS Predictor Files*](https://rammb.cira.colostate.edu/research/tropical_cyclones/ships/data/ships_predictor_file_2022.pdf), updated 2022-05-04.
3. [NOAA/NHC, *Numerical Models—Statistical Models*](https://www.nhc.noaa.gov/modelsummary.shtml).
4. [NOAA/NHC live `lsdiag` directory](https://ftp.nhc.noaa.gov/atcf/lsdiag/), source of the captured records.
