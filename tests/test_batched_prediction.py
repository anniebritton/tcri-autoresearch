"""Protocol tests for batched prediction: no case can read another case of its own storm.

A candidate handed every target case at once can link a case to the same storm a day
later by content and read that case's intensity, which is its own 24-hour outcome. The
runner closes this by predicting batches that hold at most one case per physical
cyclone, each in a fresh process. These tests run the production evaluator over a
synthetic case table built so the leak, where it exists, is large.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcri import config
from tcri.evaluator import Evaluator, brier_score, cyclone_batches, static_check

FIXTURES = Path(__file__).parent / "fixtures" / "batched_prediction"
LINK = FIXTURES / "link_candidate.py"
CONTROL = FIXTURES / "control_candidate.py"
ROW_FUNCTION = FIXTURES / "row_function_candidate.py"
STATE = FIXTURES / "state_candidate.py"
BATCH_SIZE = FIXTURES / "batch_size_candidate.py"
MODEL_WRITE = FIXTURES / "model_write_candidate.py"
UNSEEDED_RANDOM = FIXTURES / "unseeded_random_candidate.py"
HASH_ORDER = FIXTURES / "hash_order_candidate.py"
FEATURES = ["day_of_year", "init_lat", "init_lon", "init_intensity_kt"]


class StormEvaluator(Evaluator):
    """The real evaluator over synthetic storms whose later cases carry the earlier labels.

    Each storm is a six-hourly intensity random walk. A case's label is whether
    intensity rises by 30 kt over the next four cases, and those later cases are in the
    same partition with `day_of_year` exactly one greater, so a candidate that sees them
    knows the answer. Storms start seven degrees of longitude apart and drift together,
    so a one-day partner within three degrees is always the same storm.
    """

    def prepare(self) -> pd.DataFrame:
        rng = np.random.default_rng(1)
        rows, storm_index = [], 0
        for season in list(range(1995, 2011)) + list(range(2016, 2021)):
            for storm in range(6):
                storm_index += 1
                basin = "AL" if storm % 2 == 0 else "EP"
                physical_id = f"{basin}{storm + 1:02d}{season}"
                length = int(rng.integers(4, 17))
                intensity = 30 + np.cumsum(rng.normal(3.0, 7.0, size=length + 4))
                lat0, lon0 = 12.0 + rng.random(), -(10.0 + 7.0 * (storm_index % 40))
                for step in range(length):
                    delta = float(intensity[step + 4] - intensity[step])
                    rows.append({
                        "physical_id": physical_id, "atcf_id": physical_id,
                        "init_iso": f"{season}-07-01T{step:03d}", "season": season, "basin": basin,
                        "delta_vmax_kt": delta, "ri_label": float(delta >= config.RI_THRESHOLD_KT),
                        "day_of_year": 180.0 + 0.25 * step, "init_lat": lat0 + 0.2 * step,
                        "init_lon": lon0 - 0.3 * step, "init_intensity_kt": float(intensity[step]),
                    })
        frame = pd.DataFrame(rows)
        frame["partition"] = None
        for name, (start, end) in config.PARTITIONS.items():
            frame.loc[frame["season"].between(start, end), "partition"] = name
        self._frame = frame
        self._features = list(FEATURES)
        return frame


def _evaluator() -> StormEvaluator:
    evaluator = StormEvaluator()
    evaluator.prepare()
    return evaluator


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"fixture_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_content_linkage_leaks_in_one_call_and_gains_nothing_through_the_batched_runner():
    evaluator = _evaluator()
    fit_x, fit_y, _ = evaluator.matrices("fit")
    val_x, val_y, _ = evaluator.matrices("validation")

    # All target rows in one call, shuffled: the interface before batching.
    link = _load(LINK)
    order = np.random.default_rng(0).permutation(len(val_y))
    single = np.empty(len(val_y))
    single[order] = link.predict(link.fit(fit_x, fit_y, FEATURES), val_x[order], FEATURES)
    leaked = brier_score(single, val_y)

    control = evaluator.score_candidate(CONTROL)
    batched = evaluator.score_candidate(LINK)
    assert control.status == batched.status == "ok"
    assert leaked < 0.5 * control.score, "the fixture must make the leak large where it exists"
    assert batched.score == control.score, "linkage gained something through the batched runner"
    assert np.array_equal(batched.case_losses, control.case_losses)


def test_every_batch_holds_at_most_one_case_per_cyclone_and_covers_every_row_once():
    evaluator = _evaluator()
    _, _, meta = evaluator.matrices("validation")
    rng = np.random.default_rng(5)
    for groups in (meta["physical_id"].to_numpy(), rng.integers(0, 40, size=500).astype(str)):
        batches = cyclone_batches(groups)
        rows = np.concatenate(batches)
        assert sorted(rows.tolist()) == list(range(len(groups))), "a row is missing or repeated"
        for batch in batches:
            assert len(set(groups[batch])) == len(batch), "two cases of one cyclone share a batch"
        assert len(batches) == max(np.unique(groups, return_counts=True)[1])
        again = cyclone_batches(groups)
        assert all(np.array_equal(a, b) for a, b in zip(batches, again)), "batching is not reproducible"


def test_each_predict_call_receives_exactly_one_batch():
    evaluator = _evaluator()
    fit_x, fit_y, _ = evaluator.matrices("fit")
    val_x, _, meta = evaluator.matrices("validation")
    groups = meta["physical_id"].to_numpy()
    p, failure = evaluator.predict(BATCH_SIZE, fit_x, fit_y, val_x, groups)
    assert failure is None
    expected = np.empty(len(groups))
    for batch in cyclone_batches(groups):
        expected[batch] = len(batch) / 1000.0
    assert np.allclose(p, expected)
    assert p.max() * 1000 <= meta["physical_id"].nunique()


def test_predictions_are_reassembled_to_their_own_rows():
    evaluator = _evaluator()
    fit_x, fit_y, _ = evaluator.matrices("fit")
    val_x, val_y, meta = evaluator.matrices("validation")
    expected = val_x[:, FEATURES.index("init_intensity_kt")] / 1000.0
    assert len(np.unique(expected)) == len(expected), "the fixture must tell rows apart"
    p, failure = evaluator.predict(ROW_FUNCTION, fit_x, fit_y, val_x, meta["physical_id"].to_numpy())
    assert failure is None
    assert np.array_equal(p, expected)
    scored = evaluator.score_candidate(ROW_FUNCTION)
    assert np.allclose(scored.case_losses, (expected - val_y) ** 2)


def test_state_written_in_one_batch_is_gone_in_the_next():
    state = _load(STATE)
    rows = np.zeros((3, len(FEATURES)))
    assert state.predict(None, rows, FEATURES)[0] == 0.1
    assert state.predict(None, rows, FEATURES)[0] == 0.2, "in one process the candidate does carry state"

    evaluator = _evaluator()
    fit_x, fit_y, _ = evaluator.matrices("fit")
    val_x, _, meta = evaluator.matrices("validation")
    groups = meta["physical_id"].to_numpy()
    assert len(cyclone_batches(groups)) > 5
    p, failure = evaluator.predict(STATE, fit_x, fit_y, val_x, groups)
    assert failure is None
    assert np.all(p == 0.1), "a later batch saw state from an earlier one"


def test_a_model_that_cannot_be_pickled_fails_at_fit(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        "import numpy as np\n"
        "def fit(fit_x, fit_y, feature_names):\n"
        "    return lambda x: np.full(len(x), 0.1)\n"
        "def predict(model, x, feature_names):\n"
        "    return model(x)\n"
    )
    result = _evaluator().score_candidate(candidate)
    assert result.status == "error"
    assert result.detail["step"] == "fit"
    assert "pickle" in result.stderr_tail.lower()


def test_a_rewritten_model_pickle_reaches_no_later_batch(tmp_path, monkeypatch):
    """Each predict process loads its own copy of the model, so a candidate cannot rewrite a shared model.pkl."""
    import tempfile

    from tcri import evaluator as evaluator_module

    monkeypatch.setattr(evaluator_module, "static_check", lambda path: None)
    # The candidate writes `../model.pkl`; a private temp root shows where that lands.
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    evaluator = _evaluator()
    fit_x, fit_y, _ = evaluator.matrices("fit")
    val_x, _, meta = evaluator.matrices("validation")
    p, failure = evaluator.predict(MODEL_WRITE, fit_x, fit_y, val_x, meta["physical_id"].to_numpy())
    assert failure is None
    assert np.all(p == 0.01), "a later batch loaded a model rewritten by an earlier one"
    # Batch directories sit in a per-scoring parent that is deleted with the scoring,
    # so a file written through `..` does not outlive it.
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("source", [
    "from numpy import load\n",
    "from numpy import save as keep\n",
    "from pandas import read_csv\n",
    "import numpy as np\nnp.save('x', np.zeros(1))\n",
    "import numpy as np\nnp.savez('x', a=1)\n",
    "import numpy as np\nnp.zeros(1).tofile('x')\n",
    "import pandas as pd\npd.DataFrame().to_pickle('x')\n",
    "import pandas as pd\npd.DataFrame().to_csv('x')\n",
    "import pandas as pd\npd.DataFrame().to_parquet('x')\n",
    "import joblib\njoblib.dump(1, 'x')\n",
    "def f(p):\n    p.write_text('x')\n",
    "def f(p):\n    p.write_bytes(b'x')\n",
    "import atexit\n",
])
def test_static_check_rejects_readers_and_writers_however_they_are_named(tmp_path, source):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(source)
    assert static_check(candidate) is not None


def test_static_check_still_passes_every_candidate_the_study_writes(tmp_path):
    from tcri import agent_loop, scripted_search

    sources = [agent_loop.START_CANDIDATE.read_text(), (config.REPO_ROOT / "candidates" / "baseline.py").read_text()]
    sources += [agent_loop.StubBackend().propose("", index, "")[0] for index in range(len(agent_loop.StubBackend.VARIANTS))]
    sources += [scripted_search.TEMPLATE.format(params={"kind": kind}) for kind in scripted_search.FAMILY]
    for number, source in enumerate(sources):
        candidate = tmp_path / f"candidate_{number}.py"
        candidate.write_text(source)
        assert static_check(candidate) is None, source[:200]


# ------------------------------------------------------------ reproducible refits
#
# Final scoring refits each selected candidate, once for the validation partition and once
# for the locked test. A refit that differs from the fit the Ladder scored would put a
# different model on the locked test from the one the search selected.


def test_a_candidate_drawing_from_unseeded_global_generators_scores_identically_on_a_refit():
    evaluator = _evaluator()
    first = evaluator.score_candidate(UNSEEDED_RANDOM, isolation="process")
    second = evaluator.score_candidate(UNSEEDED_RANDOM, isolation="process")
    assert first.status == second.status == "ok"
    assert np.array_equal(first.case_losses, second.case_losses), "a refit scored a different model"


def test_a_candidate_depending_on_set_order_scores_identically_on_a_refit(monkeypatch):
    # The fixed hash seed must come from the evaluator, not from the test's environment.
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    evaluator = _evaluator()
    first = evaluator.score_candidate(HASH_ORDER, isolation="process")
    second = evaluator.score_candidate(HASH_ORDER, isolation="process")
    assert first.status == second.status == "ok"
    assert np.array_equal(first.case_losses, second.case_losses), "fit and prediction processes disagree on set order"
