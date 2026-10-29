"""Pre-freeze simulation that sets the prospective event and cyclone floors.

A prospective skill claim needs a cyclone-cluster interval on the paired Brier
difference that excludes zero, and that interval is only informative once enough
events and cyclones have accumulated (docs/protocol.md, "2026 Season Handling";
Cameron & Miller 2015 on few clusters, who set no minimum). The floors are therefore set by asking, on
fitting-period data only, how wide that interval is expected to be at a given number
of events or cyclones.

Three steps:

1. Out-of-sample forecasts on the fitting partition by leave-one-season-out: for each
   fitting season, the baseline candidate is refitted on the other seasons and
   predicts the held-out one, through the evaluator's ordinary candidate boundary. The
   base-rate reference for that fold is the per-basin event frequency of the other
   seasons, so the reference never sees the season it scores either.
2. Subsampling by season, as the plan specifies: fitting seasons are drawn in random
   order, and each drawn season contributes all its cyclones in chronological order
   until the subsample holds at least k events (or exactly n cyclones). Within-season
   covariation, such as an active or a quiet year, is kept. The cyclone-cluster
   percentile interval of the paired difference, baseline minus reference, is
   computed on each subsample, and the expected half-width is the mean over
   replicates, with its Monte Carlo standard error.
3. Floors: the smallest grid value from which every larger grid value has a mean
   half-width below the target by more than two Monte Carlo standard errors, under
   every one of several independent simulation seeds.

Validation, locked, and prospective data are never read: the only partition requested
from the evaluator is `fit`. The candidate is the frozen baseline, written by the
investigators, so the folds run under `process` isolation; the container boundary
guards against an adversarial candidate, which this is not.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tcri import analysis, config
from tcri.evaluator import Evaluator

EVENT_GRID = (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 175, 200, 250, 300)
CYCLONE_GRID = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100, 125, 150, 200, 250, 300)

# Replicates per grid point and bootstrap resamples per replicate. The resample count
# is below the frozen 10,000 because the quantity is the mean half-width over many
# replicates, not one interval; at 2,000 resamples the percentile half-width of a
# single replicate varies by about one percent between seeds.
REPLICATES = 1_000
SIMULATION_RESAMPLES = 2_000
SIMULATION_SEEDS = (20261016, 20261017, 20261018)


def out_of_sample(
    evaluator: Evaluator,
    candidate_path: Path,
    isolation: str = "process",
    workers: int = 4,
) -> dict[str, np.ndarray]:
    """Leave-one-season-out forecasts and fold-wise references on the fitting partition."""
    fit_x, fit_y, meta = evaluator.matrices("fit")
    seasons = meta["season"].to_numpy()
    basins = meta["basin"].astype(str).to_numpy()
    clusters = meta["physical_id"].astype(str).to_numpy()
    candidate = np.full(len(fit_y), np.nan)
    reference = np.full(len(fit_y), np.nan)

    def fold(season: int) -> None:
        held = seasons == season
        train = ~held
        p, failure = evaluator.predict(
            candidate_path, fit_x[train], fit_y[train], fit_x[held], clusters[held], isolation=isolation
        )
        if failure is not None:
            raise RuntimeError(f"fold {season} failed: {failure.status} {failure.stderr_tail[-500:]}")
        candidate[held] = p
        overall = fit_y[train].mean()
        for basin in np.unique(basins[held]):
            in_basin = train & (basins == basin)
            rate = fit_y[in_basin].mean() if in_basin.any() else overall
            reference[held & (basins == basin)] = rate

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fold, sorted(np.unique(seasons))))
    return {
        "candidate": candidate,
        "reference": reference,
        "y": fit_y,
        "clusters": clusters,
        "seasons": seasons,
        "basins": basins,
        "init_iso": meta["init_iso"].astype(str).to_numpy(),
    }


def _half_width(differences, codes, chosen, seed, n_resamples, level) -> tuple[float, bool]:
    mask = np.isin(codes, chosen)
    samples = analysis.cluster_bootstrap_mean(differences[mask], codes[mask], seed, n_resamples)
    lower, upper = analysis._interval(samples, level)
    return float((upper - lower) / 2), bool(upper < 0 or lower > 0)


def _season_sequences(codes, n_clusters, seasons, init_iso) -> dict:
    """Each season's cyclones in chronological order of their first case."""
    first = {}
    for code, season, init in zip(codes, seasons, init_iso):
        if code not in first or init < first[code][1]:
            first[code] = (season, init)
    by_season: dict = {}
    for code in sorted(first, key=lambda c: first[c][1]):
        by_season.setdefault(first[code][0], []).append(code)
    return {season: np.array(members) for season, members in by_season.items()}


def simulate(
    p_a: np.ndarray,
    p_b: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    seasons: np.ndarray,
    init_iso: np.ndarray,
    event_grid=EVENT_GRID,
    cyclone_grid=CYCLONE_GRID,
    replicates: int = REPLICATES,
    n_resamples: int = SIMULATION_RESAMPLES,
    seed: int = SIMULATION_SEEDS[0],
    level: float = config.INTERVAL_LEVEL,
) -> dict:
    """Expected interval half-width of the paired difference against events and cyclones.

    A replicate orders the data as whole seasons in random order, each season's
    cyclones chronologically, and takes the shortest prefix holding at least k events
    (or exactly n cyclones). Grid points the data cannot reach are skipped.
    """
    y = np.asarray(y, float)
    differences = analysis.case_differences(p_a, p_b, y)
    codes, n_clusters = analysis._cluster_codes(clusters)
    cluster_events = np.bincount(codes, weights=y, minlength=n_clusters)
    cluster_cases = np.bincount(codes, minlength=n_clusters)
    by_season = _season_sequences(codes, n_clusters, np.asarray(seasons), np.asarray(init_iso))
    season_keys = sorted(by_season)
    cluster_season = np.empty(n_clusters, dtype=int)
    for season, members in by_season.items():
        cluster_season[members] = season
    rng = np.random.default_rng(seed)

    def sequence() -> np.ndarray:
        order = rng.permutation(len(season_keys))
        return np.concatenate([by_season[season_keys[i]] for i in order])

    def run(stop) -> dict:
        widths, excludes, n_cyc, n_events, n_cases, n_seasons = [], [], [], [], [], []
        for _ in range(replicates):
            seq = sequence()
            chosen = seq[:stop(seq)]
            width, excl = _half_width(differences, codes, chosen, int(rng.integers(2**63)), n_resamples, level)
            widths.append(width)
            excludes.append(excl)
            n_cyc.append(len(chosen))
            n_events.append(cluster_events[chosen].sum())
            n_cases.append(cluster_cases[chosen].sum())
            n_seasons.append(len(np.unique(cluster_season[chosen])))
        widths = np.array(widths)
        return {
            "mean_half_width": float(widths.mean()),
            "mc_se": float(widths.std(ddof=1) / np.sqrt(len(widths))),
            "p10_half_width": float(np.quantile(widths, 0.1)),
            "p90_half_width": float(np.quantile(widths, 0.9)),
            "fraction_excluding_zero": float(np.mean(excludes)),
            "mean_cyclones": float(np.mean(n_cyc)),
            "mean_events": float(np.mean(n_events)),
            "mean_cases": float(np.mean(n_cases)),
            "mean_seasons": float(np.mean(n_seasons)),
        }

    by_events = {
        int(k): run(lambda seq, k=k: int(np.searchsorted(np.cumsum(cluster_events[seq]), k)) + 1)
        for k in event_grid if k <= cluster_events.sum()
    }
    by_cyclones = {int(n): run(lambda seq, n=n: n) for n in cyclone_grid if n <= n_clusters}
    return {
        "target_half_width": config.PROSPECTIVE_TARGET_HALF_WIDTH,
        "replicates": replicates,
        "resamples": n_resamples,
        "seed": seed,
        "full_sample": {
            "n_cases": int(len(y)), "n_events": int(y.sum()), "n_cyclones": int(n_clusters),
            "n_seasons": len(season_keys), "difference": float(differences.mean()),
        },
        "by_events": by_events,
        "by_cyclones": by_cyclones,
    }


def floor(tables: list[dict], target: float = config.PROSPECTIVE_TARGET_HALF_WIDTH) -> int | None:
    """Smallest grid value from which every larger value is below target by > 2 MC SE in every table.

    Grid values are ordered numerically: tables reloaded from JSON have string keys, which
    sort as text ("100" before "45") and would return the wrong floor.
    """
    keys = sorted(tables[0], key=int)

    def clear(key) -> bool:
        return all(table[key]["mean_half_width"] + 2 * table[key]["mc_se"] < target for table in tables)

    for i, key in enumerate(keys):
        if all(clear(later) for later in keys[i:]):
            return int(key)
    return None
