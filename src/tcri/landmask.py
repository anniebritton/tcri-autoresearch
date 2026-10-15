"""Position-only land rule for case eligibility.

A case is excluded when the best-track center is over land at initialization, or over
land for more than one hour of the 24-hour outcome window. The one-hour tolerance
follows Kaplan & DeMaria (2003), who treated a system over land for one hour or less as
an over-water system.

The rule uses positions only. Kaplan & DeMaria also required the system to remain
tropical through the window; that condition is deliberately not adopted, because a
system's stage at t+24 h is correlated with its intensity change, and conditioning the
population on it is the defect that removed the earlier `DELV` rule (see `cases.py`).

Positions between best-track fixes are interpolated linearly in latitude and
longitude every `STEP_MINUTES`. Every fix is used, including HURDAT2's non-synoptic
landfall entries, which pin the path where it matters most. The mask is Natural Earth
1:10m land, version 5.1.1, which includes small islands; the one-hour tolerance keeps
a brief island passage from excluding a case.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from tcri import config

STEP_MINUTES = 10
MAX_MINUTES_OVER_LAND = 60


@lru_cache(maxsize=1)
def land_geometry():
    """Natural Earth 1:10m land as one prepared shapely geometry."""
    import shapefile
    import shapely
    from shapely.geometry import shape

    reader = shapefile.Reader(str(config.LANDMASK_SHAPEFILE))
    geometry = shapely.union_all([shape(record.__geo_interface__) for record in reader.shapes()])
    shapely.prepare(geometry)
    return geometry


def over_land(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    import shapely

    return shapely.contains_xy(land_geometry(), np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))


def _track_times(track: pd.DataFrame) -> np.ndarray:
    return _minutes(track["init_iso"])


def _minutes(iso: pd.Series) -> np.ndarray:
    """UTC timestamps as integer minutes since the epoch."""
    return pd.to_datetime(iso, utc=True).dt.tz_localize(None).to_numpy().astype("datetime64[m]").astype(np.int64)


def land_flags(cases: pd.DataFrame, best_track: pd.DataFrame, key: str = "physical_id") -> pd.DataFrame:
    """Per case: center over land at t=0, and minutes over land from t=0 to t+24 h.

    Tracks are joined on `key`, the physical cyclone by default, so a storm filed
    under two ATCF identifiers is followed across its basin crossing as one path.
    `cases` needs `key` and `init_iso`; `best_track` needs `key`, `init_iso`,
    `bt_lat`, and `bt_lon`. A case whose track does not cover the full window gets
    NaN minutes; it already lacks an outcome label and is excluded on that ground.
    """
    window = config.OUTCOME_WINDOW_H * 60
    offsets = np.arange(0, window + 1, STEP_MINUTES)
    results = []
    tracks = {
        value: group.sort_values("init_iso").drop_duplicates("init_iso")
        for value, group in best_track.groupby(key)
    }

    for value, group in cases.groupby(key):
        track = tracks.get(value)
        if track is None or track[["bt_lat", "bt_lon"]].isna().all().any():
            for index in group.index:
                results.append((index, np.nan, np.nan))
            continue
        track = track.dropna(subset=["bt_lat", "bt_lon"])
        times = _track_times(track)
        lats = track["bt_lat"].to_numpy(dtype=float)
        lons = track["bt_lon"].to_numpy(dtype=float)
        starts = _minutes(group["init_iso"])

        sample_times = (starts[:, None] + offsets[None, :]).ravel()
        covered = (sample_times >= times[0]) & (sample_times <= times[-1])
        flags = np.zeros(sample_times.shape, dtype=bool)
        if covered.any():
            flags[covered] = over_land(
                np.interp(sample_times[covered], times, lats),
                np.interp(sample_times[covered], times, lons),
            )
        flags = flags.reshape(len(starts), len(offsets))
        complete = covered.reshape(len(starts), len(offsets)).all(axis=1)
        # Each sample stands for one step of path; the t=0 sample is the
        # initialization itself and also decides the over-water test.
        minutes = flags[:, 1:].sum(axis=1) * STEP_MINUTES
        for index, at_init, total, full in zip(group.index, flags[:, 0], minutes, complete):
            results.append((index, bool(at_init), float(total) if full else np.nan))

    out = pd.DataFrame(results, columns=["_index", "land_at_init", "land_minutes_window"]).set_index("_index")
    return out.reindex(cases.index)
