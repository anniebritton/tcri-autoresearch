"""Pre-freeze simulation that sets the prospective event and cyclone floors.

A prospective skill claim needs a cyclone-cluster interval on the paired Brier
difference that excludes zero, and that interval is only informative once enough
events and cyclones have accumulated (RESEARCHPLAN.md, "2026 Season Handling";
Cameron et al. 2008 on few clusters). The floors are therefore set by asking, on
fitting-period data only, how wide that interval is expected to be at a given number
of events or cyclones.

Two steps:

1. Out-of-sample forecasts on the fitting partition by leave-one-season-out: for each
   fitting season, the baseline candidate is refitted on the other seasons and
   predicts the held-out one, through the evaluator's ordinary candidate boundary. The
   base-rate reference for that fold is the per-basin event frequency of the other
   seasons, so the reference never sees the season it scores either.
2. Subsampling: whole cyclones are drawn in random order until the subsample holds at
   least k events (or exactly n cyclones), and the cyclone-cluster percentile interval
   of the paired difference, baseline minus reference, is computed on that subsample.
   The expected half-width is the mean over replicates.

Validation, locked, and prospective data are never read: the only partition requested
from the evaluator is `fit`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tcri import analysis, config
from tcri.evaluator import Evaluator

EVENT_GRID = (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 125, 150, 200, 250, 300)
CYCLONE_GRID = (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300)

# Replicates per grid point and bootstrap resamples per replicate. The resample count
# is below the frozen 10,000 because the quantity is the mean half-width over many
# replicates, not one interval; at 2,000 resamples the percentile half-width of a
# single replicate varies by about one percent between seeds.
REPLICATES = 200
SIMULATION_RESAMPLES = 2_000
SIMULATION_SEED = 20261016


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
    candidate = np.full(len(fit_y), np.nan)
    reference = np.full(len(fit_y), np.nan)

    def fold(season: int) -> None:
        held = seasons == season
        train = ~held
        p, failure = evaluator.predict(candidate_path, fit_x[train], fit_y[train], fit_x[held], isolation=isolation)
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
        "clusters": meta["physical_id"].astype(str).to_numpy(),
        "seasons": seasons,
        "basins": basins,
    }


def _half_width(differences, codes, chosen, seed, n_resamples, level) -> tuple[float, bool]:
    mask = np.isin(codes, chosen)
    samples = analysis.cluster_bootstrap_mean(differences[mask], codes[mask], seed, n_resamples)
    lower, upper = analysis._interval(samples, level)
    return float((upper - lower) / 2), bool(upper < 0 or lower > 0)


def simulate(
    p_a: np.ndarray,
    p_b: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    event_grid=EVENT_GRID,
    cyclone_grid=CYCLONE_GRID,
    replicates: int = REPLICATES,
    n_resamples: int = SIMULATION_RESAMPLES,
    seed: int = SIMULATION_SEED,
    level: float = config.INTERVAL_LEVEL,
) -> dict:
    """Expected interval half-width of the paired difference against events and cyclones.

    For each k in `event_grid`, a replicate takes cyclones in a fresh random order and
    stops at the first cyclone that brings the event count to at least k, which is how
    a season accumulates them. For each n in `cyclone_grid`, a replicate takes n
    cyclones at random. Grid points the data cannot reach are skipped.
    """
    y = np.asarray(y, float)
    differences = analysis.case_differences(p_a, p_b, y)
    codes, n_clusters = analysis._cluster_codes(clusters)
    cluster_events = np.bincount(codes, weights=y, minlength=n_clusters)
    cluster_cases = np.bincount(codes, minlength=n_clusters)
    rng = np.random.default_rng(seed)

    def run(choose) -> dict:
        widths, excludes, n_cyc, n_events, n_cases = [], [], [], [], []
        for _ in range(replicates):
            chosen = choose()
            width, excl = _half_width(differences, codes, chosen, int(rng.integers(2**63)), n_resamples, level)
            widths.append(width)
            excludes.append(excl)
            n_cyc.append(len(chosen))
            n_events.append(cluster_events[chosen].sum())
            n_cases.append(cluster_cases[chosen].sum())
        widths = np.array(widths)
        return {
            "mean_half_width": float(widths.mean()),
            "p10_half_width": float(np.quantile(widths, 0.1)),
            "p90_half_width": float(np.quantile(widths, 0.9)),
            "fraction_excluding_zero": float(np.mean(excludes)),
            "mean_cyclones": float(np.mean(n_cyc)),
            "mean_events": float(np.mean(n_events)),
            "mean_cases": float(np.mean(n_cases)),
        }

    by_events = {}
    for k in event_grid:
        if k > cluster_events.sum():
            continue

        def choose(k=k):
            order = rng.permutation(n_clusters)
            stop = int(np.searchsorted(np.cumsum(cluster_events[order]), k)) + 1
            return order[:stop]

        by_events[int(k)] = run(choose)

    by_cyclones = {}
    for n in cyclone_grid:
        if n > n_clusters:
            continue
        by_cyclones[int(n)] = run(lambda n=n: rng.choice(n_clusters, size=n, replace=False))

    target = config.PROSPECTIVE_TARGET_HALF_WIDTH
    return {
        "target_half_width": target,
        "replicates": replicates,
        "resamples": n_resamples,
        "seed": seed,
        "full_sample": {
            "n_cases": int(len(y)), "n_events": int(y.sum()), "n_cyclones": int(n_clusters),
            "difference": float(differences.mean()),
        },
        "by_events": by_events,
        "by_cyclones": by_cyclones,
        "min_events": _first_below(by_events, target),
        "min_cyclones": _first_below(by_cyclones, target),
    }


def _first_below(table: dict, target: float) -> int | None:
    """Smallest grid value from which the expected half-width stays at or below target."""
    keys = sorted(table)
    for i, key in enumerate(keys):
        if all(table[later]["mean_half_width"] <= target for later in keys[i:]):
            return key
    return None
