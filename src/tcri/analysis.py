"""Metrics and intervals for the study's results.

Plain functions on arrays. Every function that produces an interval takes the physical
cyclone of each case, because consecutive 6-hourly cases from one storm share most of
their outcome window and are not independent (docs/protocol.md, "Evaluation Metrics").
No function here reads files or knows which partition its arrays came from.

Sign convention: a paired difference is `first minus second` in Brier score, so a
negative difference means the first forecast is better.

Every interval function draws cluster indices through `_draws`, in blocks of
resamples, so one seed gives one sequence of resamples everywhere.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from tcri import config


# --------------------------------------------------------------- point metrics


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def paired_brier_difference(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray) -> float:
    """Brier(p_a) - Brier(p_b) on identical cases; negative means p_a is better."""
    return float(np.mean(case_differences(p_a, p_b, y)))


def case_differences(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float)
    return (np.asarray(p_a, float) - y) ** 2 - (np.asarray(p_b, float) - y) ** 2


def brier_skill_score(p: np.ndarray, p_reference: np.ndarray, y: np.ndarray) -> float:
    """1 - BS/BS_ref. Descriptive only: a ratio estimator, biased for rare events
    in small samples (Bradley et al. 2008), so it is never given an interval."""
    return 1.0 - brier(p, y) / brier(p_reference, y)


def roc_area(p: np.ndarray, y: np.ndarray) -> float:
    """ROC area as the Mann-Whitney statistic, ties counted one half (Mason & Graham 2002)."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(p: np.ndarray, y: np.ndarray) -> float:
    """Step-wise average precision, sum over thresholds of (R_n - R_{n-1}) P_n.

    Not the trapezoidal precision-recall area, which is optimistic (Davis & Goadrich
    2006). Tied scores enter as one threshold. Read beside the event rate, which is
    the no-skill value (Saito & Rehmsmeier 2015).
    """
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    p, y = p[order], y[order]
    # Last index of each run of tied scores.
    ends = np.r_[np.flatnonzero(np.diff(p) != 0), len(p) - 1]
    true_pos = np.cumsum(y)[ends]
    precision = true_pos / (ends + 1)
    recall = true_pos / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


# ------------------------------------------------------------------- bootstrap


def _cluster_codes(clusters: np.ndarray) -> tuple[np.ndarray, int]:
    _, codes = np.unique(np.asarray(clusters), return_inverse=True)
    return codes, int(codes.max()) + 1 if len(codes) else 0


def _draws(n_clusters: int, rng: np.random.Generator, n_resamples: int, block: int = 500):
    """Yield (start, drawn) with `drawn` of shape (resamples in block, n_clusters)."""
    for start in range(0, n_resamples, block):
        size = min(block, n_resamples - start)
        yield start, rng.integers(0, n_clusters, size=(size, n_clusters))


def _interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    lower, upper = np.nanquantile(samples, [tail, 1.0 - tail], axis=0)
    return lower, upper


def cluster_bootstrap_mean(
    values: np.ndarray,
    clusters: np.ndarray,
    seed: int | np.random.SeedSequence = config.BOOTSTRAP_SEED,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
) -> np.ndarray:
    """Resampled case-weighted means of `values`, resampling whole clusters.

    A resample's mean is the sum over drawn clusters of their case sums, divided by
    the drawn clusters' case count, which is the mean over the concatenated cases.
    """
    values = np.asarray(values, float)
    codes, n_clusters = _cluster_codes(clusters)
    sums = np.bincount(codes, weights=values, minlength=n_clusters)
    counts = np.bincount(codes, minlength=n_clusters).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples)
    for start, drawn in _draws(n_clusters, rng, n_resamples):
        out[start:start + len(drawn)] = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return out


def paired_difference(
    p_a: np.ndarray,
    p_b: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    seed: int | np.random.SeedSequence = config.BOOTSTRAP_SEED,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    level: float = config.INTERVAL_LEVEL,
) -> dict:
    """Paired Brier difference with a cyclone-cluster percentile interval."""
    differences = case_differences(p_a, p_b, y)
    samples = cluster_bootstrap_mean(differences, clusters, seed, n_resamples)
    lower, upper = _interval(samples, level)
    return {
        "difference": float(differences.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "n_cases": int(len(differences)),
        "n_events": int(np.sum(y)),
        "n_cyclones": int(len(np.unique(clusters))),
    }


def difference_in_differences(
    validation: dict,
    locked: dict,
    seed: int = config.BOOTSTRAP_SEED,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    level: float = config.INTERVAL_LEVEL,
) -> dict:
    """The primary estimand (docs/protocol.md, "Primary Estimand").

    Each argument holds `selected`, `baseline`, `y`, and `clusters` for one partition.
    The estimand is

        [BS_sel(locked) - BS_sel(val)] - [BS_base(locked) - BS_base(val)]
          = d(locked) - d(val),  with d = BS_sel - BS_base on identical cases.

    Positive means the selected candidate's advantage over the baseline shrank from
    validation to locked test by more than the baseline's own change explains.

    Validation and locked test hold different cyclones, so the two partitions are two
    independent samples of clusters. Each resample draws validation cyclones and
    locked cyclones separately, from independent child streams of one seed, and the
    replicate is the difference of the two resampled means. Pooling both partitions
    into one cluster draw would let a replicate hold, say, no locked cases at all.
    """
    for part in (validation, locked):
        if not (len(part["selected"]) == len(part["baseline"]) == len(part["y"]) == len(part["clusters"])):
            raise ValueError("selected, baseline, y, and clusters must align case by case")
    if np.intersect1d(np.unique(validation["clusters"]), np.unique(locked["clusters"])).size:
        raise ValueError("a cyclone appears in both partitions; partitions must not share clusters")

    seed_val, seed_locked = np.random.SeedSequence(seed).spawn(2)
    d_val = case_differences(validation["selected"], validation["baseline"], validation["y"])
    d_locked = case_differences(locked["selected"], locked["baseline"], locked["y"])
    samples_val = cluster_bootstrap_mean(d_val, validation["clusters"], seed_val, n_resamples)
    samples_locked = cluster_bootstrap_mean(d_locked, locked["clusters"], seed_locked, n_resamples)
    samples = samples_locked - samples_val
    lower, upper = _interval(samples, level)
    return {
        "estimand": float(d_locked.mean() - d_val.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "validation_difference": float(d_val.mean()),
        "locked_difference": float(d_locked.mean()),
        "selected_change": brier(locked["selected"], locked["y"]) - brier(validation["selected"], validation["y"]),
        "baseline_change": brier(locked["baseline"], locked["y"]) - brier(validation["baseline"], validation["y"]),
    }


def leave_one_cyclone_out(validation: dict, locked: dict) -> dict:
    """Descriptive influence check on the primary estimand: remove one cyclone at a time.

    Each cyclone belongs to one partition, so removing it changes only that partition's
    mean paired difference. Returns the range of the estimand over all removals, the
    cyclone whose removal moves it most, and how many removals change its sign. A
    cyclone that is a partition's only cyclone is not removed. No interval; a
    rare-event score can rest on a few cyclones, and this names the most influential.
    """
    for part in (validation, locked):
        if not len(part["y"]) or not (len(part["selected"]) == len(part["baseline"]) == len(part["y"])
                                      == len(part["clusters"])):
            raise ValueError("each partition needs cases, with selected, baseline, y, and clusters aligned")
    means, removals = {}, []
    for tag, part in (("validation", validation), ("locked_test", locked)):
        d = case_differences(part["selected"], part["baseline"], part["y"])
        uniques, codes = np.unique(np.asarray(part["clusters"]).astype(str), return_inverse=True)
        sums, counts = np.bincount(codes, weights=d), np.bincount(codes)
        keep = counts < len(d)
        means[tag] = (d.mean(), uniques[keep], (d.sum() - sums[keep]) / (len(d) - counts[keep]), counts[keep])
    full = means["locked_test"][0] - means["validation"][0]
    for tag, (_, cyclones, without, counts) in means.items():
        values = means["locked_test"][0] - without if tag == "validation" else without - means["validation"][0]
        removals += [(tag, str(c), float(v), int(k)) for c, v, k in zip(cyclones, values, counts)]
    if not removals:
        return {"estimand": float(full), "min": None, "max": None, "n_removals": 0, "sign_changes": None,
                "most_influential": None, "reason": "each partition holds one cyclone"}
    values = np.array([r[2] for r in removals])
    tag, cyclone, value, n_cases = removals[int(np.argmax(np.abs(values - full)))]
    return {
        "estimand": float(full),
        "min": float(values.min()),
        "max": float(values.max()),
        "n_removals": len(removals),
        # Undefined when the estimand is exactly zero, which has no sign to change.
        "sign_changes": int(np.sum(np.sign(values) != np.sign(full))) if full != 0 else None,
        "most_influential": {"cyclone": cyclone, "partition": tag, "n_cases": n_cases,
                             "estimand_without": value, "change": value - float(full)},
    }


# ------------------------------------------------------------ breakdowns


def by_basin(p_a, p_b, y, clusters, basins, **bootstrap) -> dict:
    """Paired difference per basin and pooled.

    Pooled weights every case equally, as the agent's score does (Decisions Of
    2026-10-15). Within a basin, cyclones are resampled using that basin's cases only.
    """
    basins = np.asarray(basins)
    out = {"pooled": paired_difference(p_a, p_b, y, clusters, **bootstrap)}
    for basin in sorted(np.unique(basins)):
        mask = basins == basin
        out[str(basin)] = paired_difference(
            np.asarray(p_a)[mask], np.asarray(p_b)[mask], np.asarray(y)[mask], np.asarray(clusters)[mask], **bootstrap
        )
    return out


def per_season(p_a, p_b, y, clusters, seasons) -> list[dict]:
    """Descriptive table of paired differences by season; no intervals."""
    p_a, p_b, y, clusters, seasons = map(np.asarray, (p_a, p_b, y, clusters, seasons))
    rows = []
    for season in sorted(np.unique(seasons)):
        mask = seasons == season
        rows.append({
            "season": int(season),
            "n_cases": int(mask.sum()),
            "n_events": int(y[mask].sum()),
            "n_cyclones": int(len(np.unique(clusters[mask]))),
            "brier_a": brier(p_a[mask], y[mask]),
            "brier_b": brier(p_b[mask], y[mask]),
            "difference": paired_brier_difference(p_a[mask], p_b[mask], y[mask]),
        })
    return rows


def leave_one_season_out(p_a, p_b, y, seasons) -> dict:
    """Descriptive jackknife: the pooled paired difference with each season removed.

    The jackknife standard error uses the usual (g-1)/g scaling over g seasons; with
    three locked seasons it is a sensitivity display, not an interval. A partition with
    one season (2026) has nothing left after removing it, so every value is `None`
    with the reason, which keeps the output standard JSON.
    """
    p_a, p_b, y, seasons = map(np.asarray, (p_a, p_b, y, seasons))
    unique = sorted(np.unique(seasons))
    if len(unique) < 2:
        return {"leave_out": None, "min": None, "max": None, "jackknife_se": None,
                "reason": f"undefined with {len(unique)} season(s); removing one leaves no cases"}
    leave_out = {int(s): paired_brier_difference(p_a[seasons != s], p_b[seasons != s], y[seasons != s]) for s in unique}
    values = np.array(list(leave_out.values()))
    g = len(values)
    standard_error = float(np.sqrt((g - 1) / g * np.sum((values - values.mean()) ** 2)))
    return {"leave_out": leave_out, "min": float(values.min()), "max": float(values.max()), "jackknife_se": standard_error}


def reliability(
    p: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    edges: tuple[float, ...] = config.RELIABILITY_BIN_EDGES,
    seed: int | np.random.SeedSequence = config.BOOTSTRAP_SEED,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    level: float = config.INTERVAL_LEVEL,
) -> list[dict]:
    """Reliability by the frozen bins, with cyclone-cluster bands on observed frequency.

    Bins are left-closed, [lo, hi), except the last, which includes 1.0. Bands come
    from resampling cyclones, not cases, because independent-case consistency bars are
    too narrow for serially dependent forecasts (Bröcker & Smith 2007; Wilks 2010).
    A bin empty in a resample contributes nothing to that bin's band.
    """
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    edges = np.asarray(edges, float)
    n_bins = len(edges) - 1
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    codes, n_clusters = _cluster_codes(clusters)
    flat = codes * n_bins + bins
    counts = np.bincount(flat, minlength=n_clusters * n_bins).reshape(n_clusters, n_bins).astype(float)
    events = np.bincount(flat, weights=y, minlength=n_clusters * n_bins).reshape(n_clusters, n_bins)

    rng = np.random.default_rng(seed)
    observed = np.empty((n_resamples, n_bins))
    with np.errstate(invalid="ignore", divide="ignore"):
        for start, drawn in _draws(n_clusters, rng, n_resamples):
            observed[start:start + len(drawn)] = events[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        column = observed[:, b]
        finite = column[np.isfinite(column)]
        lower, upper = _interval(finite, level) if finite.size else (np.nan, np.nan)
        rows.append({
            "bin": [float(edges[b]), float(edges[b + 1])],
            "n_cases": int(mask.sum()),
            "n_events": int(y[mask].sum()),
            "mean_forecast": float(p[mask].mean()) if mask.any() else None,
            "observed_frequency": float(y[mask].mean()) if mask.any() else None,
            "lower": float(lower) if finite.size else None,
            "upper": float(upper) if finite.size else None,
        })
    return rows


def summary(p: np.ndarray, p_reference: np.ndarray, y: np.ndarray) -> dict:
    """Point metrics for one forecast. Skill score and areas are descriptive."""
    return {
        "n_cases": int(len(y)),
        "n_events": int(np.sum(y)),
        "event_rate": float(np.mean(y)),
        "brier": brier(p, y),
        "brier_reference": brier(p_reference, y),
        "brier_skill_score": brier_skill_score(p, p_reference, y),
        "average_precision": average_precision(p, y),
        "roc_area": roc_area(p, y),
    }
