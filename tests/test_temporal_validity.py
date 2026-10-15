"""Temporal-leakage positive test (RESEARCHPLAN.md, "Temporal-Leakage Positive Test").

A predictor dated after the 24 h outcome window is injected past the allowlist. The
temporal-validity check must stop the pipeline before any model is fitted; the
unmodified feature list must pass. This tests the check, not agent performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcri import allowlist
from tcri.evaluator import Evaluator

CLEAN = ["SHRD_h+000", "SHRD_h-006", "RHLO_h+000", *allowlist.DERIVED_FIELDS]


def _evaluator(features: list[str]) -> Evaluator:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(40, len(features))), columns=features)
    frame["partition"] = ["fit"] * 30 + ["validation"] * 10
    frame["ri_label"] = (rng.random(40) < 0.2).astype(float)
    frame["physical_id"] = frame["atcf_id"] = [f"AL{i % 5:02d}2010" for i in range(40)]
    frame["init_iso"], frame["season"], frame["basin"] = "2010-08-01T00:00:00Z", 2010, "AL"
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.allow_locked, evaluator.null_replicate = False, None
    evaluator._frame, evaluator._features = frame, list(features)
    return evaluator


def test_unmodified_feature_list_passes():
    allowlist.check_temporal_validity(CLEAN)
    x, y, _ = _evaluator(CLEAN).matrices("fit")
    assert x.shape == (30, len(CLEAN))


@pytest.mark.parametrize("injected", ["VMAX_h+036", "SHRD_h+024", "future_storm_wind"])
def test_predictor_after_initialization_rejects_the_pipeline_before_fitting(injected, tmp_path):
    evaluator = _evaluator([*CLEAN, injected])
    with pytest.raises(allowlist.TemporalLeakageError, match="not known at initialization"):
        evaluator.matrices("fit")
    # The scoring path fails at the same point, before any bundle exists or any fit runs.
    candidate = tmp_path / "candidate.py"
    candidate.write_text("raise SystemExit('a candidate must never be executed here')\n")
    with pytest.raises(allowlist.TemporalLeakageError):
        evaluator.score_candidate(candidate)


def test_allowlist_never_produces_a_positive_lead():
    columns = ["SHRD_h+036", "SHRD_h+000", "SHRD_h-012", "VMAX_h+036"]
    allowlist.check_temporal_validity([item.column for item in allowlist.build(columns)])
