# Land Mask

Natural Earth 1:10m physical land polygons, version 5.1.1, public domain.

The mask decides the position-only land rule in `src/tcri/landmask.py`: a case is excluded when its best-track center is over land at initialization, or over land for more than one hour of the 24-hour outcome window, following the one-hour tolerance of Kaplan & DeMaria (2003).
The rule reads positions only, never stage or intensity.

| Item | Value |
|---|---|
| Source | [Natural Earth 1:10m physical vectors](https://www.naturalearthdata.com/downloads/10m-physical-vectors/), via `naciscdn.org` |
| Retrieved | 2026-10-15 00:37 UTC |
| Upstream last modified | 2022-05-13 |
| Integrity manifest | [`files.sha256`](files.sha256); retrieval details in [`provenance.json`](provenance.json) |

The payload is gitignored and refetchable; unzip `ne_10m_land.zip` in this directory to restore the shapefile the evaluator reads.

## Reading Cautions

* The mask includes small islands.
  At a typical translation speed of about 18 km/h, a straight pass over a 25 km island such as Barbados takes about 100 minutes and excludes the case; a faster pass may not.
  That follows from the one-hour tolerance and is a domain-review item.
* Positions between best-track fixes are interpolated linearly every 10 minutes, using every HURDAT2 fix including non-synoptic landfall entries.
