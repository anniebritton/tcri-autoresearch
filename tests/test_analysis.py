"""Tests for the claims the results section will make about its metrics and intervals.

Known-answer checks for every point metric, and structural checks for the bootstrap:
that it is reproducible, that it moves whole cyclones, that the primary estimand
resamples its two partitions independently, and that reliability uses the frozen bins.
The floor simulation is checked for reproducibility on a tiny synthetic sample.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from tcri import analysis, config, floor_simulation


def _synthetic(n_clusters=40, per_cluster=6, seed=0):
    rng = np.random.default_rng(seed)
    clusters = np.repeat([f"C{i:03d}" for i in range(n_clusters)], per_cluster)
    y = (rng.random(len(clusters)) < 0.15).astype(float)
    p_a = np.clip(0.15 + 0.4 * (y - 0.15) + rng.normal(0, 0.1, len(y)), 0, 1)
    p_b = np.full(len(y), 0.15)
    return p_a, p_b, y, clusters


# ------------------------------------------------------------- point metrics


def test_paired_brier_difference_known_answer():
    y = np.array([1.0, 0.0, 0.0, 1.0])
    p_a = np.array([0.9, 0.1, 0.2, 0.6])  # losses .01 .01 .04 .16 -> mean .055
    p_b = np.array([0.5, 0.5, 0.5, 0.5])  # losses .25 each
    assert analysis.brier(p_a, y) == pytest.approx(0.055)
    assert analysis.paired_brier_difference(p_a, p_b, y) == pytest.approx(0.055 - 0.25)
    assert analysis.brier_skill_score(p_a, p_b, y) == pytest.approx(1 - 0.055 / 0.25)


def test_roc_area_is_mann_whitney_with_half_ties():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.4, 0.8, 0.2, 0.3])
    # Positive-negative pairs: 9; wins: 0.4 vs {.1,.2}=2, tie with .4=0.5; .8 beats 3; .3 beats .1,.2 = 2.
    assert analysis.roc_area(p, y) == pytest.approx((2.5 + 3 + 2) / 9)
    assert analysis.roc_area(p, y) == pytest.approx(roc_auc_score(y, p))


def test_average_precision_known_answer_and_matches_step_definition():
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    # Ranks 1 and 3 are events: AP = (1/2)(1/1) + (1/2)(2/3).
    assert analysis.average_precision(p, y) == pytest.approx(0.5 + 1 / 3)
    rng = np.random.default_rng(3)
    y = (rng.random(500) < 0.1).astype(int)
    p = np.round(rng.random(500), 2)  # many ties
    assert analysis.average_precision(p, y) == pytest.approx(average_precision_score(y, p))


def test_summary_reports_event_rate_beside_average_precision():
    p_a, p_b, y, _ = _synthetic()
    out = analysis.summary(p_a, p_b, y)
    assert out["event_rate"] == pytest.approx(y.mean())
    assert {"average_precision", "roc_area", "brier_skill_score"} <= set(out)


# ------------------------------------------------------------------ bootstrap


def test_bootstrap_is_deterministic_for_a_seed():
    p_a, p_b, y, clusters = _synthetic()
    first = analysis.paired_difference(p_a, p_b, y, clusters, seed=7, n_resamples=500)
    second = analysis.paired_difference(p_a, p_b, y, clusters, seed=7, n_resamples=500)
    other = analysis.paired_difference(p_a, p_b, y, clusters, seed=8, n_resamples=500)
    assert first == second
    assert (first["lower"], first["upper"]) != (other["lower"], other["upper"])


def test_default_interval_uses_frozen_constants():
    p_a, p_b, y, clusters = _synthetic()
    d = analysis.case_differences(p_a, p_b, y)
    samples = analysis.cluster_bootstrap_mean(d, clusters, config.BOOTSTRAP_SEED, config.BOOTSTRAP_RESAMPLES)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    result = analysis.paired_difference(p_a, p_b, y, clusters)
    assert config.INTERVAL_LEVEL == 0.95
    assert (result["lower"], result["upper"]) == pytest.approx((lower, upper))


def test_cluster_bootstrap_matches_a_naive_whole_cyclone_loop():
    """Each resample is the mean over every case of each drawn cyclone, repeated per draw."""
    p_a, p_b, y, clusters = _synthetic(n_clusters=15, per_cluster=4)
    clusters = clusters[::-1].copy()  # unsorted ids, uneven positions
    clusters[:3] = "C999"             # and one cyclone of a different size
    d = analysis.case_differences(p_a, p_b, y)
    names = np.unique(clusters)
    members = [np.flatnonzero(clusters == name) for name in names]
    rng = np.random.default_rng(13)
    drawn = rng.integers(0, len(names), size=(300, len(names)))
    naive = [d[np.concatenate([members[c] for c in row])].mean() for row in drawn]
    assert np.allclose(analysis.cluster_bootstrap_mean(d, clusters, seed=13, n_resamples=300), naive)


def test_single_cyclone_has_no_resampling_spread():
    """With one cluster every resample is that cluster: the interval collapses, as it should."""
    y = np.array([0.0, 1.0, 0.0])
    p = np.array([0.2, 0.6, 0.1])
    out = analysis.paired_difference(p, np.full(3, 0.3), y, np.array(["X"] * 3), n_resamples=100)
    assert out["lower"] == pytest.approx(out["difference"]) == pytest.approx(out["upper"])


# ------------------------------------------------------- primary estimand


def _partition(prefix, seed, shift=0.0):
    p_a, p_b, y, clusters = _synthetic(seed=seed)
    return {"selected": np.clip(p_a + shift, 0, 1), "baseline": p_b, "y": y,
            "clusters": np.array([prefix + c for c in clusters])}


def test_difference_in_differences_point_value():
    val, locked = _partition("V", 1), _partition("L", 2, shift=0.05)
    out = analysis.difference_in_differences(val, locked, n_resamples=200)
    by_hand = (analysis.brier(locked["selected"], locked["y"]) - analysis.brier(val["selected"], val["y"])) - (
        analysis.brier(locked["baseline"], locked["y"]) - analysis.brier(val["baseline"], val["y"]))
    assert out["estimand"] == pytest.approx(by_hand)
    assert out["estimand"] == pytest.approx(out["selected_change"] - out["baseline_change"])
    assert out["lower"] <= out["estimand"] <= out["upper"]


def test_difference_in_differences_resamples_each_partition_over_its_own_cyclones():
    """With a constant locked difference, all spread comes from validation cyclones alone.

    A single pooled cluster draw would vary the locked term (resamples with few or no
    locked cyclones), so this pins the partitions to separate draws.
    """
    val = _partition("V", 1)
    locked = _partition("L", 2)
    locked["selected"] = locked["baseline"] + 0.0  # d = 0 on every locked case
    out = analysis.difference_in_differences(val, locked, seed=5, n_resamples=400)
    seed_val, _ = np.random.SeedSequence(5).spawn(2)
    d_val = analysis.case_differences(val["selected"], val["baseline"], val["y"])
    lower, upper = np.quantile(analysis.cluster_bootstrap_mean(d_val, val["clusters"], seed_val, 400), [0.025, 0.975])
    assert (out["lower"], out["upper"]) == pytest.approx((-upper, -lower))


def test_difference_in_differences_sign_gain_that_vanishes_is_positive():
    """A validation gain over the baseline that is gone on the locked test gives a positive estimand."""
    rng = np.random.default_rng(0)
    def part(prefix, gain):
        y = (rng.random(300) < 0.2).astype(float)
        base = np.full(300, 0.2)
        selected = np.clip(base + gain * (y - 0.2), 0, 1)
        return {"selected": selected, "baseline": base, "y": y,
                "clusters": np.array([f"{prefix}{i // 5}" for i in range(300)])}
    out = analysis.difference_in_differences(part("V", 0.5), part("L", 0.0), n_resamples=300)
    assert out["validation_difference"] < 0
    assert out["locked_difference"] == 0
    assert out["estimand"] > 0 and out["lower"] > 0


def test_difference_in_differences_refuses_shared_cyclones():
    val, locked = _partition("X", 1), _partition("X", 2)
    with pytest.raises(ValueError, match="both partitions"):
        analysis.difference_in_differences(val, locked, n_resamples=10)


# --------------------------------------------------------------- breakdowns


def test_pooled_is_case_weighted_and_basins_are_separate():
    p_a, p_b, y, clusters = _synthetic()
    basins = np.where(np.arange(len(y)) < 60, "AL", "EP")
    out = analysis.by_basin(p_a, p_b, y, clusters, basins, n_resamples=100)
    assert out["pooled"]["difference"] == pytest.approx(analysis.paired_brier_difference(p_a, p_b, y))
    weighted = (60 * out["AL"]["difference"] + (len(y) - 60) * out["EP"]["difference"]) / len(y)
    assert out["pooled"]["difference"] == pytest.approx(weighted)
    assert out["AL"]["n_cases"] == 60


def test_per_season_table_and_jackknife():
    p_a, p_b, y, _ = _synthetic()
    seasons = np.repeat([2021, 2022, 2023], len(y) // 3)
    clusters = np.arange(len(y)) // 6
    table = analysis.per_season(p_a, p_b, y, clusters, seasons)
    assert [row["season"] for row in table] == [2021, 2022, 2023]
    assert sum(row["n_cases"] for row in table) == len(y)
    jack = analysis.leave_one_season_out(p_a, p_b, y, seasons)
    keep = seasons != 2022
    assert jack["leave_out"][2022] == pytest.approx(analysis.paired_brier_difference(p_a[keep], p_b[keep], y[keep]))
    assert jack["min"] <= jack["max"]


def test_reliability_uses_frozen_edges_left_closed():
    edges = config.RELIABILITY_BIN_EDGES
    assert edges == (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0)
    p = np.array([0.0, 0.019, 0.02, 0.05, 0.099, 0.10, 0.5, 1.0])
    y = np.array([0, 0, 1, 0, 0, 1, 1, 1], dtype=float)
    rows = analysis.reliability(p, y, np.arange(len(p)), n_resamples=50)
    assert [tuple(row["bin"]) for row in rows] == list(zip(edges[:-1], edges[1:]))
    counts = [row["n_cases"] for row in rows]
    # [0,.02): 0, .019 | [.02,.05): .02 | [.05,.10): .05, .099 | [.10,.15): .10 | [.5,1]: .5, 1.0
    assert counts == [2, 1, 2, 1, 0, 0, 0, 2]
    assert rows[1]["observed_frequency"] == 1.0
    assert rows[4]["mean_forecast"] is None


def test_reliability_band_brackets_observed_frequency():
    p_a, _, y, clusters = _synthetic()
    for row in analysis.reliability(p_a, y, clusters, n_resamples=300):
        if row["n_cases"] >= 20:
            assert row["lower"] <= row["observed_frequency"] <= row["upper"]


# ------------------------------------------------------------ floor simulation


def test_floor_simulation_is_reproducible_and_shrinks_with_events():
    p_a, p_b, y, clusters = _synthetic(n_clusters=120, per_cluster=5, seed=4)
    seasons = np.repeat(np.arange(2000, 2012), 50)  # ten cyclones per season
    init_iso = np.array([f"{s}-08-{1 + i % 28:02d}" for i, s in enumerate(seasons)])
    kwargs = dict(event_grid=(5, 20, 60), cyclone_grid=(10, 60), replicates=30, n_resamples=200, seed=9)
    first = floor_simulation.simulate(p_a, p_b, y, clusters, seasons, init_iso, **kwargs)
    second = floor_simulation.simulate(p_a, p_b, y, clusters, seasons, init_iso, **kwargs)
    assert first == second
    widths = [first["by_events"][k]["mean_half_width"] for k in (5, 20, 60)]
    assert widths[0] > widths[1] > widths[2]
    assert first["by_events"][20]["mean_events"] >= 20
    assert first["by_cyclones"][60]["mean_cyclones"] == 60
    # Whole seasons: 10 cyclones is exactly one season, 60 exactly six.
    assert first["by_cyclones"][10]["mean_seasons"] == 1
    assert first["by_cyclones"][60]["mean_seasons"] == 6


def test_floor_requires_every_seed_to_clear_target_by_two_mc_se():
    def table(widths, se=0.0002):
        return {k: {"mean_half_width": w, "mc_se": se} for k, w in widths.items()}
    clear = table({5: 0.02, 10: 0.0095, 20: 0.011, 40: 0.008, 60: 0.007})
    assert floor_simulation.floor([clear]) == 40
    marginal = table({5: 0.02, 10: 0.0095, 20: 0.011, 40: 0.0097, 60: 0.007})  # within 2 SE of target
    assert floor_simulation.floor([clear, marginal]) == 60
    assert floor_simulation.floor([table({5: 0.5})]) is None


def test_floor_is_unchanged_when_the_tables_are_reloaded_from_json():
    """JSON turns grid keys into strings; text order would put 100 before 45."""
    import json

    widths = {45: 0.02, 100: 0.008, 150: 0.008}
    table = {k: {"mean_half_width": w, "mc_se": 0.0} for k, w in widths.items()}
    reloaded = json.loads(json.dumps(table))
    assert floor_simulation.floor([table]) == floor_simulation.floor([reloaded]) == 100


def test_leave_one_cyclone_out_matches_recomputation_and_names_the_most_influential_cyclone():
    val, locked = _partition("V", 1), _partition("L", 2, shift=0.05)
    # One locked cyclone with a large selected-model error dominates the estimand.
    heavy = locked["clusters"] == locked["clusters"][0]
    locked["selected"] = np.where(heavy, 1.0 - locked["y"], locked["selected"])
    out = analysis.leave_one_cyclone_out(val, locked)
    full = analysis.difference_in_differences(val, locked, n_resamples=10)["estimand"]
    assert out["estimand"] == pytest.approx(full)
    keep = ~heavy
    by_hand = analysis.difference_in_differences(
        val, {k: v[keep] for k, v in locked.items()}, n_resamples=10)["estimand"]
    top = out["most_influential"]
    assert (top["cyclone"], top["partition"]) == (str(locked["clusters"][0]), "locked_test")
    assert top["estimand_without"] == pytest.approx(by_hand)
    assert out["min"] <= top["estimand_without"] <= out["max"]
    assert out["n_removals"] == len(np.unique(val["clusters"])) + len(np.unique(locked["clusters"]))


def test_leave_one_cyclone_out_removing_a_validation_cyclone_changes_only_the_validation_term():
    val, locked = _partition("V", 3), _partition("L", 4)
    first = val["clusters"][0]
    out = analysis.leave_one_cyclone_out(val, locked)
    keep = val["clusters"] != first
    expected = analysis.difference_in_differences({k: v[keep] for k, v in val.items()}, locked,
                                                  n_resamples=10)["estimand"]
    d_val = analysis.case_differences(val["selected"], val["baseline"], val["y"])
    d_locked = analysis.case_differences(locked["selected"], locked["baseline"], locked["y"])
    assert expected == pytest.approx(d_locked.mean() - d_val[keep].mean())
    assert out["min"] <= expected <= out["max"]


def test_leave_one_cyclone_out_counts_sign_changes_and_handles_one_cyclone_per_partition():
    def part(prefix, d_by_cyclone):
        y = np.zeros(2 * len(d_by_cyclone))
        baseline = np.full(len(y), 0.5)
        # Squared error of selected minus baseline equals d on each case of that cyclone.
        selected = np.sqrt(np.repeat(np.asarray(d_by_cyclone) + 0.25, 2))
        return {"selected": selected, "baseline": baseline, "y": y,
                "clusters": np.repeat([f"{prefix}{i}" for i in range(len(d_by_cyclone))], 2)}
    # Locked mean 0.01, validation mean 0: removing the locked cyclone at +0.05 flips the sign.
    out = analysis.leave_one_cyclone_out(part("V", [0.0, 0.0]), part("L", [0.05, -0.01, -0.01]))
    assert out["estimand"] == pytest.approx(0.01)
    assert out["sign_changes"] == 1
    assert out["most_influential"]["cyclone"] == "L0"
    single = analysis.leave_one_cyclone_out(part("V", [0.0]), part("L", [0.05]))
    assert single["n_removals"] == 0 and single["most_influential"] is None
