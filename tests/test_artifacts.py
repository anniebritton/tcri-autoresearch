"""Tests for the descriptive measures of an agent run's candidate files.

The predictor count runs the real `Evaluator.predict` path with process isolation over
a small synthetic case table, so the fit, the batch, and the row order are production
code; only the case table is synthetic.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcri import artifacts, config
from tcri.agent_loop import Attempt, code_sha256
from tcri.evaluator import Evaluator


class TinyEvaluator(Evaluator):
    """Fitting rows only, four features; labels depend on `B_h+000`, and `D_h+000` is constant."""

    def prepare(self) -> pd.DataFrame:
        rng = np.random.default_rng(1)
        n = 400
        b = rng.normal(size=n)
        self._frame = pd.DataFrame({
            "physical_id": [f"AL{i // 4:02d}2000" for i in range(n)], "atcf_id": "AL012000",
            "init_iso": "2000-08-01T00:00:00Z", "season": 2000, "basin": "AL", "delta_vmax_kt": 0.0,
            "ri_label": (b > 1).astype(float), "partition": "fit",
            "A_h+000": rng.normal(size=n), "B_h+000": b,
            "C_h+000": np.where(np.arange(n) % 2 == 0, 1.0, 2.0), "D_h+000": 5.0,
        })
        self._features = ["A_h+000", "B_h+000", "C_h+000", "D_h+000"]
        return self._frame


USES_B = '''"""Uses one predictor."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def fit(fit_x, fit_y, feature_names):
    j = feature_names.index("B_h+000")
    return j, LogisticRegression().fit(fit_x[:, [j]], fit_y)


def predict(model, x, feature_names):
    j, clf = model
    return clf.predict_proba(x[:, [j]])[:, 1]
'''


def _evaluator() -> TinyEvaluator:
    evaluator = TinyEvaluator()
    evaluator.prepare()
    return evaluator


def test_static_measures_resolve_imports_and_skip_docstrings_comments_and_structural_literals():
    source = '''"""Module docstring
spanning lines."""
import sklearn.ensemble as ens
from sklearn import linear_model
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize

# a comment line
def fit(fit_x, fit_y, feature_names):
    """Function docstring."""
    flag = True
    a = ens.HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05)
    b = linear_model.LogisticRegression(C=0.05, max_iter=1)
    return a, b, StandardScaler(), 0, 1.0, 2


def predict(model, x, feature_names):
    return minimize(len, x[:, 0] * 0.3)
'''
    m = artifacts.static_measures(source)
    assert m["model_classes"] == ["HistGradientBoostingClassifier", "LogisticRegression"]
    assert m["model_family"] == "HistGradientBoostingClassifier+LogisticRegression"
    assert m["uses_scipy_optimize"] is True
    # 3, 0.05, 0.05, 2, 0.3; not 0, 1, 1.0, or True
    assert m["numeric_literals"] == 5 and m["distinct_numeric_literals"] == 4
    assert m["lines_of_code"] == 11  # four imports, two defs, five body lines


def test_static_measures_of_the_starting_stub_and_an_unparsable_file():
    stub = artifacts.static_measures((config.REPO_ROOT / "candidates" / "start.py").read_text())
    assert stub["model_family"] == "no model class" and stub["numeric_literals"] == 0
    assert artifacts.static_measures("def fit(:\n")["parsed"] is False


def test_predictors_used_counts_only_the_column_the_predictions_depend_on(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(USES_B)
    out = artifacts.predictors_used(_evaluator(), candidate, isolation="process", n_rows=50)
    assert out["status"] == "ok"
    assert out["used"] == ["B_h+000"] and out["n_predictors_used"] == 1
    assert out["n_predictors_offered"] == 4 and out["n_untestable"] == 1


def test_predictors_used_by_the_starting_stub_is_zero():
    out = artifacts.predictors_used(_evaluator(), config.REPO_ROOT / "candidates" / "start.py",
                                    isolation="process", n_rows=50)
    assert out["n_predictors_used"] == 0


def test_run_measures_reports_every_kept_candidate_and_counts_predictors_for_the_selected_one(tmp_path):
    stub = (config.REPO_ROOT / "candidates" / "start.py").read_text()
    records = [
        Attempt(index=0, status="ok", score=0.06, rationale="", wall_seconds=1.0, ladder_improved=True),
        Attempt(index=1, status="ok", score=0.05, rationale="", wall_seconds=1.0, ladder_improved=True),
        Attempt(index=2, status="agent_error", score=None, rationale="", wall_seconds=0.0),
        Attempt(index=3, status="ok", score=0.07, rationale="", wall_seconds=1.0),
    ]
    for record, code in zip(records, [stub, USES_B, None, stub]):
        if code is not None:
            (tmp_path / f"candidate_{record.index:04d}.py").write_text(code)
            record.code_sha256 = code_sha256(code)
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(asdict(r)) + "\n" for r in records))

    result = artifacts.run_measures(tmp_path, _evaluator(), isolation="process")
    assert result["selected_index"] == 1
    rows = {row["index"]: row for row in result["candidates"]}
    assert sorted(rows) == [0, 1, 3]
    assert rows[1]["model_family"] == "LogisticRegression"
    assert rows[1]["predictors"]["used"] == ["B_h+000"]
    assert "predictors" not in rows[0] and "predictors" not in rows[3]

    static = artifacts.run_measures(tmp_path)
    assert all("predictors" not in row for row in static["candidates"])


def test_predictors_used_is_undefined_for_a_candidate_whose_predictions_are_random(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(USES_B.replace("return clf.predict_proba(x[:, [j]])[:, 1]",
                                        "return np.clip(clf.predict_proba(x[:, [j]])[:, 1]"
                                        " + np.random.default_rng().normal(0, 1e-3, len(x)), 0, 1)"))
    out = artifacts.predictors_used(_evaluator(), candidate, isolation="process", n_rows=50)
    assert out["status"] == "nondeterministic" and out["n_predictors_used"] is None


def _write_log(path: Path, records: list[dict], manifest: dict | None = None) -> None:
    (path / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    if manifest is not None:
        (path / "manifests.jsonl").write_text(json.dumps(manifest) + "\n")


def test_old_logs_and_unhashed_candidate_files_are_refused(tmp_path):
    old = {"index": 0, "status": "ok", "score": 0.06, "rationale": "", "wall_seconds": 1.0}
    _write_log(tmp_path, [old])
    with pytest.raises(ValueError, match="predates Ladder records"):
        artifacts.run_measures(tmp_path)
    _write_log(tmp_path, [{**old, "ladder_improved": True}])
    (tmp_path / "candidate_0000.py").write_text("x = 1\n")
    with pytest.raises(RuntimeError, match="logged no hash"):
        artifacts.run_measures(tmp_path)


def test_null_replicate_comes_from_records_and_manifest_that_agree(tmp_path):
    record = asdict(Attempt(index=0, status="ok", score=0.06, rationale="", wall_seconds=1.0, null_replicate=3))
    _write_log(tmp_path, [record], {"null_replicate": 3})
    assert artifacts.null_replicate_of(tmp_path) == 3
    _write_log(tmp_path, [record], {"null_replicate": None})
    with pytest.raises(ValueError, match="disagree"):
        artifacts.null_replicate_of(tmp_path)


class SeasonsEvaluator(TinyEvaluator):
    """TinyEvaluator's cases spread over 2008-2012, four cases per cyclone, one season per cyclone."""

    def prepare(self) -> pd.DataFrame:
        frame = super().prepare()
        frame["season"] = 2008 + (np.arange(len(frame)) // 4) % 5
        frame["physical_id"] = [f"AL{i // 4:03d}{2008 + (i // 4) % 5}" for i in range(len(frame))]
        return frame


def _importance(candidate: Path, **kwargs) -> dict:
    evaluator = SeasonsEvaluator()
    evaluator.prepare()
    return artifacts.permutation_importance(evaluator, candidate, isolation="process", last_fit_season=2010,
                                            versions_per_batch=3, timeout_seconds=120, **kwargs)


def test_version_groups_keep_the_two_unchanged_copies_in_different_batches():
    from tcri.evaluator import cyclone_batches
    n, versions = 7, 2 + 4 * 5
    groups = artifacts.version_groups(n, versions, 3)
    for batch in cyclone_batches(groups):
        rows, version = batch % n, batch // n
        unchanged = rows[version < 2]
        assert len(unchanged) == len(set(unchanged))  # copy 0 and copy 1 of a row never share a batch
        assert np.bincount(rows, minlength=n).max() <= 3


def test_permutation_importance_is_positive_only_for_the_predictor_the_candidate_uses(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(USES_B)
    out = _importance(candidate)
    assert out["status"] == "ok"
    assert out["fit_seasons"] == [2008, 2010] and out["target_seasons"] == [2011, 2012]
    assert out["target_cases"] == 160 and out["target_cyclones"] == 40
    importance = out["importance"]
    assert importance["B_h+000"]["mean"] > 0.01
    assert all(importance[name]["mean"] == 0.0 for name in ("A_h+000", "C_h+000", "D_h+000"))
    assert out["untestable"] == ["D_h+000"]


def test_permutation_importance_is_undefined_for_a_candidate_that_reads_the_rest_of_its_batch(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(USES_B.replace("return clf.predict_proba(x[:, [j]])[:, 1]",
                                        "return np.clip(clf.predict_proba(x[:, [j]])[:, 1] + 1e-3 * np.nanmean(x[:, 0]), 0, 1)"))
    assert _importance(candidate)["status"] == "batch_dependent"


def test_release_importance_describes_only_the_ladder_releases(tmp_path):
    stub = (config.REPO_ROOT / "candidates" / "start.py").read_text()
    records = [
        Attempt(index=0, status="ok", score=0.06, rationale="", wall_seconds=1.0, ladder_improved=True),
        Attempt(index=1, status="ok", score=0.07, rationale="", wall_seconds=1.0),
        Attempt(index=2, status="ok", score=0.05, rationale="", wall_seconds=1.0, ladder_improved=True),
    ]
    for record, code in zip(records, [stub, stub, USES_B]):
        (tmp_path / f"candidate_{record.index:04d}.py").write_text(code)
        record.code_sha256 = code_sha256(code)
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(asdict(r)) + "\n" for r in records))
    evaluator = SeasonsEvaluator()
    evaluator.prepare()
    original = artifacts.permutation_importance
    try:
        artifacts.permutation_importance = lambda ev, path, *a, **k: original(
            ev, path, "process", versions_per_batch=3, timeout_seconds=120)
        result = artifacts.release_importance(tmp_path, evaluator, isolation="process", out=tmp_path / "out.json")
    finally:
        artifacts.permutation_importance = original
    assert [row["index"] for row in result["releases"]] == [0, 2] and result["selected_index"] == 2
    assert result["releases"][1]["importance"]["importance"]["B_h+000"]["mean"] > 0.01
    assert json.loads((tmp_path / "out.json").read_text())["release_indices"] == [0, 2]


def test_release_importance_checks_every_release_file_before_fitting_anything(tmp_path):
    stub = (config.REPO_ROOT / "candidates" / "start.py").read_text()
    records = [
        Attempt(index=0, status="ok", score=0.06, rationale="", wall_seconds=1.0, ladder_improved=True,
                code_sha256=code_sha256(stub)),
        Attempt(index=1, status="ok", score=0.05, rationale="", wall_seconds=1.0, ladder_improved=True),
    ]
    (tmp_path / "candidate_0000.py").write_text(stub)
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(asdict(r)) + "\n" for r in records))
    with pytest.raises(ValueError, match=r"without a kept candidate file: \[1\]"):
        artifacts.release_importance(tmp_path, evaluator=None)  # no evaluator: any fit would fail first


def test_model_family_names_the_added_libraries_models_and_not_their_data_containers():
    source = """
import lightgbm as lgb
import xgboost
from catboost import CatBoostClassifier, Pool
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

def fit(X, y):
    a = lgb.LGBMClassifier(n_estimators=10)
    b = lgb.train({}, lgb.Dataset(X, y), callbacks=[lgb.early_stopping(5)])
    c = xgboost.train({}, xgboost.DMatrix(X, y))
    d = CatBoostClassifier().fit(Pool(X, y))
    e = sm.Logit(y, X).fit()
    return a, b, c, d, e, LogisticRegression()
"""
    m = artifacts.static_measures(source)
    assert m["model_classes"] == ["CatBoostClassifier", "LGBMClassifier", "LogisticRegression", "Logit",
                                  "lightgbm.train", "xgboost.train"]
    assert m["wide_memory_libraries"] == ["catboost", "lightgbm", "statsmodels", "xgboost"]


def test_statsmodels_models_count_and_link_functions_do_not():
    source = """
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.families.links import Probit

def fit(df, X, y):
    a = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.Logit()))
    b = smf.logit("y ~ x", df)
    c = Probit()
    return a, b, c
"""
    assert artifacts.static_measures(source)["model_classes"] == ["GLM", "statsmodels.logit"]


def test_a_loaded_booster_alone_is_not_a_model_class():
    source = "import lightgbm as lgb\n\ndef fit(path):\n    return lgb.Booster(model_file=path)\n"
    m = artifacts.static_measures(source)
    assert m["model_family"] == "no model class" and m["wide_memory_libraries"] == ["lightgbm"]
