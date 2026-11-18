"""`docs/agent-inputs.md` quotes exactly what a headless session receives.

The document is the reviewer's record of the agent's inputs, so every verbatim block in
it must match the code that produces that input. A change to the task text, the
instruction, the smoke test, the starting file, the history renderer, or the feature list
fails here until the document is updated with it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tcri import config, headless, sandbox
from tcri.agent_loop import START_CANDIDATE, Attempt, build_prompt

DOC = (config.REPO_ROOT / "docs" / "agent-inputs.md").read_text()


def _fenced(language: str) -> list[str]:
    """Bodies of every fenced block with this language tag, at any fence length."""
    pattern = re.compile(rf"^(`{{3,}}){language}\n(.*?)\n\1$", re.MULTILINE | re.DOTALL)
    return [match.group(2) for match in pattern.finditer(DOC)]


def test_task_text_is_verbatim():
    assert headless.CONTRACT.strip() in _fenced("markdown")


def test_instruction_is_verbatim():
    assert headless.INSTRUCTION in _fenced("text")


def test_smoke_test_is_verbatim():
    assert headless.SMOKE_TEST.strip() in _fenced("python")


def test_starting_file_is_verbatim():
    assert START_CANDIDATE.read_text().strip() in _fenced("python")


def test_frozen_baseline_is_not_shown_as_an_agent_input():
    """The baseline is the estimand's reference and never reaches a session."""
    baseline = (config.REPO_ROOT / "candidates" / "baseline.py").read_text().strip()
    assert baseline not in _fenced("python")


def test_first_history_is_verbatim():
    rendered = build_prompt([], {}, contract="").strip()
    assert rendered in _fenced("text")


def test_history_forms_are_verbatim():
    attempts = [
        Attempt(index=0, status="ok", score=None, rationale="<one sentence from RATIONALE.txt>",
                wall_seconds=0.0, released=0.111111, ladder_improved=True),
        Attempt(index=1, status="ok", score=None, rationale="<one sentence>",
                wall_seconds=0.0, released=0.111111, ladder_improved=False),
        Attempt(index=2, status="rejected_static_check", score=None, rationale="<one sentence>", wall_seconds=0.0),
        Attempt(index=3, status="audit_failed", score=None, rationale="withheld", wall_seconds=0.0),
    ]
    codes = {0: "<candidate file>", 1: "<candidate file>", 2: "<candidate file>"}
    rendered = build_prompt(attempts, codes, contract="").strip()
    assert rendered in _fenced("text")


def test_wide_memory_task_text_differs_only_in_the_quoted_library_sentences():
    """The arm's task text is the primary text with the sentences the document quotes swapped in."""
    assert headless.WIDE_MEMORY_LIBRARIES in _fenced("markdown")
    assert headless.PRIMARY_LIBRARIES in headless.CONTRACT
    assert headless.WIDE_MEMORY_CONTRACT == headless.CONTRACT.replace(
        headless.PRIMARY_LIBRARIES, headless.WIDE_MEMORY_LIBRARIES)
    assert headless.WIDE_MEMORY_CONTRACT != headless.CONTRACT


def test_wide_memory_history_forms_are_verbatim():
    attempts = [
        Attempt(index=0, status="ok", score=None, rationale="<one sentence from RATIONALE.txt>",
                wall_seconds=0.0, released=0.111111, ladder_improved=True),
        Attempt(index=1, status="ok", score=None, rationale="<one sentence>",
                wall_seconds=0.0, released=0.111111, ladder_improved=False),
        Attempt(index=2, status="error", score=None, rationale="<one sentence>", wall_seconds=0.0,
                error="Traceback (most recent call last):\n  ...\nValueError: <message, never shown>"),
        Attempt(index=3, status="timeout", score=None, rationale="<one sentence>", wall_seconds=0.0),
        Attempt(index=4, status="ok", score=None, rationale="<one sentence>",
                wall_seconds=0.0, released=0.111111, ladder_improved=True),
        Attempt(index=5, status="audit_failed", score=None, rationale="withheld", wall_seconds=0.0),
    ]
    codes = {0: "<earlier candidate file, never shown>", 1: "<candidate file, never shown>",
             2: "<candidate file, never shown>", 3: "<candidate file, never shown>", 4: "<candidate file>"}
    rendered = build_prompt(attempts, codes, contract="", arm="wide-memory").strip()
    assert rendered in _fenced("text")
    assert "never shown" not in rendered


def test_wide_memory_first_history_is_the_primary_one():
    assert build_prompt([], {}, contract="", arm="wide-memory") == build_prompt([], {}, contract="")


def test_session_tools_match_the_sandbox():
    assert ", ".join(f"`{tool}`" for tool in sandbox.AGENT_TOOLS) in DOC
    assert f"`{config.AGENT_MODEL}`" in DOC
    version = re.search(r"CLAUDE_CODE_VERSION=(\S+)", (config.SANDBOX_DIR / "Dockerfile").read_text()).group(1)
    assert f"Claude Code {version}" in DOC


def test_feature_list_matches_the_evaluator():
    if not (config.DERIVED_DIR / "cases.parquet").exists():
        pytest.skip("derived case table not built; run tcri build-dataset and resolve-identity")
    from tcri.evaluator import Evaluator

    evaluator = Evaluator()
    evaluator.prepare()
    listed = [block for block in _fenced("text") if "init_intensity_kt" in block]
    assert len(listed) == 1
    assert listed[0].split() == evaluator.features


def _clause(opening: str) -> set[str]:
    """Backticked words in the task-text paragraph containing `opening`, from there on."""
    paragraph = next(p for p in headless.CONTRACT.split("\n\n") if opening in p)
    return set(re.findall(r"`([^`]+)`", paragraph[paragraph.index(opening):]))


def test_wide_memory_task_text_lists_the_arm_static_check_rules():
    from tcri import evaluator

    listed = set(re.findall(r"`([^`]+)`", headless.WIDE_MEMORY_LIBRARIES))
    assert listed == evaluator.WIDE_MEMORY_FORBIDDEN_ATTRIBUTES | evaluator.WIDE_MEMORY_FORBIDDEN_KEYWORDS


def test_task_text_lists_each_static_check_rule_in_its_own_clause():
    """A candidate is never rejected for a rule the agent was not told."""
    from tcri import evaluator

    assert _clause("It may not import") == set(evaluator.FORBIDDEN_IMPORTS)
    assert _clause("It may not use any of these as a plain name") - {"open(...)", "input = x"} == set(evaluator.FORBIDDEN_NAMES)
    listed = _clause("It may not access any of these as an attribute")
    assert listed - {"model.load(...)", "from numpy import load", "write_"} == set(evaluator.FORBIDDEN_ATTRIBUTES)
    for word in ("`write_`", "`global`", "`nonlocal`", "f-string", "docstring"):
        assert word in headless.CONTRACT


@pytest.mark.parametrize(
    "source",
    [
        "import sys\n",
        "x = open\n",
        "input = 1\n",
        "def f(m):\n    return m.load()\n",
        "from numpy import load\n",
        "from x import write_thing\n",
        "def f(m):\n    m.write_bytes(1)\n",
        "def f():\n    global g\n",
        "def f(a, b):\n    return f'{a}/{b}'\n",
        "def f():\n    pass\n\n'not a docstring /'\n",
    ],
)
def test_task_text_examples_are_rejected(tmp_path, source):
    from tcri import evaluator

    path = tmp_path / "candidate.py"
    path.write_text(source)
    assert evaluator.static_check(path) is not None


def test_stub_uses_the_real_task_text():
    from tcri.agent_loop import StubBackend

    assert StubBackend.contract == headless.CONTRACT


def test_predictor_table_documents_every_listed_feature():
    """The per-field table (a freeze gate) has one complete row per candidate-visible feature."""
    import csv

    listed = next(block for block in _fenced("text") if "init_intensity_kt" in block).split()
    with (config.DATA_ROOT / "dictionaries" / "predictor-table.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["field"] for row in rows] == listed
    assert all(value.strip() for row in rows for value in row.values())


def test_agent_feature_file_gives_definitions_only_for_every_listed_feature():
    """The agent receives name, definition, units, and valid time; provenance stays with the investigators."""
    import csv
    import io

    listed = next(block for block in _fenced("text") if "init_intensity_kt" in block).split()
    rows = list(csv.DictReader(io.StringIO(headless.feature_dictionary(listed))))
    assert [row["name"] for row in rows] == listed
    assert set(rows[0]) == {"name", "definition", "units", "valid_time"}
    with pytest.raises(RuntimeError, match="no row"):
        headless.feature_dictionary(["NOT_A_FEATURE"])

