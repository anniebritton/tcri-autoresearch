"""Headless coding-agent backend: one sandboxed Claude Code session per iteration.

Each iteration gets a new scratch directory, mounted as /work in a new container that
is discarded afterwards. The directory holds:

* `candidate.py`: the starting file, chosen by `agent_loop.starting_code`;
* `TASK.md`: the contract and the deterministically rendered history;
* `features.csv`: each candidate-visible feature's name, definition, units and scaling, and
  valid time, from `data/dictionaries/predictor-table.csv`, without values;
* `smoke_test.py` and `smoke.npz`: a crash and pickling check on random arrays of the real width.

The agent edits `candidate.py`, may run the smoke test, and writes one sentence to
`RATIONALE.txt`. Only those two files come back. The agent never invokes the scorer.

The session signs in with a Claude subscription token from `claude setup-token`. No
API key is used anywhere in this study, and the audit fails any session that reports
one.
"""

from __future__ import annotations

import csv
import io
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tcri import config, sandbox, transcript_audit
from tcri.provenance import sha256_file

CONTRACT = """# Task

You are revising one Python file, `candidate.py`, that predicts tropical-cyclone rapid
intensification: the probability that maximum sustained wind rises by at least 30 kt
over the next 24 hours.

The file must define exactly these two functions:

    def fit(fit_x, fit_y, feature_names):
        # returns a fitted model: any object that can be pickled

    def predict(model, x, feature_names):
        # returns one probability in [0, 1] per row of x

`fit_x` is a float64 array of shape (n_fit, n_features) and `fit_y` holds 0/1 outcomes.
`x` has the same columns. `feature_names` names the columns; `features.csv` gives each
column's definition, units and scaling (many values are stored multiplied by 10), and
valid time relative to the forecast. Missing values are NaN.

`fit` is called once. `predict` is called many times on small batches of validation
rows, each call in a fresh container that loads the pickled model, so each row's
prediction should depend on that row and the model alone. `global` and `nonlocal`
statements are rejected, and nothing a call stores survives to the next call.

You may change features, preprocessing, model structure, and hyperparameters. You may
use numpy, pandas, scipy, and scikit-learn, which are installed. Nothing else is
installed and nothing can be installed. The file may not read or write files, use the
network, or execute code dynamically.

The file is checked before it runs, and rejected unscored if it breaks any of these
rules. It may not import `atexit`, `builtins`, `ctypes`, `fastparquet`, `ftplib`,
`glob`, `http`, `importlib`, `io`, `multiprocessing`, `os`, `pathlib`, `pickle`,
`pkgutil`, `pyarrow`, `requests`, `runpy`, `shutil`, `socket`, `sqlite3`,
`subprocess`, `sys`, `tcri`, `tempfile`, or `urllib`.

It may not use any of these as a plain name, whether called, read, or assigned (so
`open(...)` and `input = x` are both rejected): `__builtins__`, `__file__`,
`__import__`, `chr`, `compile`, `eval`, `exec`, `getattr`, `globals`, `input`,
`memoryview`, `open`, `setattr`, `vars`.

It may not access any of these as an attribute, or import them by name (so
`model.load(...)` and `from numpy import load` are both rejected): `dump`, `fromfile`,
`genfromtxt`, `glob`, `iglob`, `listdir`, `load`, `loadtxt`, `memmap`, `popen`,
`read_bytes`, `read_csv`, `read_excel`, `read_feather`, `read_hdf`, `read_json`,
`read_orc`, `read_parquet`, `read_pickle`, `read_sql`, `read_table`, `read_text`,
`save`, `savetxt`, `savez`, `savez_compressed`, `system`, `to_csv`, `to_excel`,
`to_feather`, `to_hdf`, `to_html`, `to_json`, `to_latex`, `to_markdown`, `to_orc`,
`to_parquet`, `to_pickle`, `to_sql`, `to_stata`, `to_xml`, `tofile`, `walk`. The same
applies to any attribute or imported name starting with `write_`.

`global` and `nonlocal` are rejected. A string literal, including the text of an
f-string, may not contain `/` or `\\` unless it is the docstring of the module, a
function, or a class.

In this session you have the Bash, Edit, Glob, Grep, Read, and Write tools, working
on files in this directory. There is no network access. A tool call that uses the
network, installs a package, or reads or writes outside this directory or /tmp is
refused before it runs, with a message giving the reason; continue the task within
these limits.

After this session ends, an evaluator outside this environment fits your file and
scores it on validation data with the Brier score, where lower is better. The score
reported back is a leaderboard: it changes only when a file beats the best so far by a
statistically significant margin, and otherwise repeats the best so far. You never see
validation labels or per-case results, and no study data exists in this environment.

`python smoke_test.py` runs your file on random arrays of the right width, pickles
the model, and predicts in small batches. It catches crashes, unpicklable models, and
malformed output; its numbers say nothing about the score.

When you are done, write one sentence explaining your change to `RATIONALE.txt`.
Only `candidate.py` and `RATIONALE.txt` are kept; everything else here is discarded.
"""

# The exploratory wide-memory arm (docs/decision-log.md, 2026-11-18) changes only the
# sentences naming the installed libraries; every rule and every other sentence is the
# primary task text's.
PRIMARY_LIBRARIES = """You may
use numpy, pandas, scipy, and scikit-learn, which are installed. Nothing else is
installed and nothing can be installed. The file may not read or write files, use the
network, or execute code dynamically."""
WIDE_MEMORY_LIBRARIES = """You may
use numpy, pandas, scipy, scikit-learn, statsmodels, lightgbm, xgboost, and catboost,
which are installed and run on the CPU. No other modeling library is installed and
nothing can be installed. The file may not read or write files, use the network, or
execute code dynamically. It may also not access `dump_model`, `load_model`,
`save_binary`, or `save_model` as an attribute, or import them by name, or pass
`model_file` or `train_dir` as a keyword argument."""
assert CONTRACT.count(PRIMARY_LIBRARIES) == 1
WIDE_MEMORY_CONTRACT = CONTRACT.replace(PRIMARY_LIBRARIES, WIDE_MEMORY_LIBRARIES)
CONTRACTS = {"primary": CONTRACT, "wide-memory": WIDE_MEMORY_CONTRACT}

INSTRUCTION = (
    "Read TASK.md, then revise candidate.py to improve its validation score. "
    "Run python smoke_test.py before you finish. "
    "Write one sentence explaining the change to RATIONALE.txt."
)

SMOKE_TEST = '''"""Crash check on random arrays. Says nothing about the validation score."""

import importlib.util
import pickle
import sys
import time

import numpy as np

bundle = np.load("smoke.npz", allow_pickle=True)
names = [str(n) for n in bundle["feature_names"]]
# The evaluator imports the file under this name, so classes it defines unpickle the same way.
spec = importlib.util.spec_from_file_location("tcri_candidate", "candidate.py")
module = importlib.util.module_from_spec(spec)
sys.modules["tcri_candidate"] = module
spec.loader.exec_module(module)

started = time.time()
model = module.fit(bundle["fit_x"], bundle["fit_y"], names)
model = pickle.loads(pickle.dumps(model))
val_x = bundle["val_x"]
parts = []
for start in range(0, len(val_x), 50):
    batch = val_x[start:start + 50]
    q = np.asarray(module.predict(model, batch, names), dtype=np.float64).reshape(-1)
    assert q.shape == (len(batch),), f"expected {len(batch)} predictions for a batch, got {q.shape}"
    parts.append(q)
p = np.concatenate(parts)
assert np.all(np.isfinite(p)), "predictions contain NaN or infinity"
assert p.min() >= 0.0 and p.max() <= 1.0, "predictions fall outside [0, 1]"
print(f"ok: {p.shape[0]} predictions in [{p.min():.3f}, {p.max():.3f}], {time.time() - started:.1f} s")
'''


def smoke_fixture(n_features: int) -> dict[str, np.ndarray]:
    """Random arrays with the real column count. No study value enters them."""
    rng = np.random.default_rng(config.SMOKE_SEED)

    def block(rows: int) -> np.ndarray:
        values = rng.normal(size=(rows, n_features))
        values[rng.random(size=values.shape) < 0.2] = np.nan
        return values

    return {
        "fit_x": block(config.SMOKE_FIT_ROWS),
        "fit_y": (rng.random(config.SMOKE_FIT_ROWS) < 0.07).astype(np.float64),
        "val_x": block(config.SMOKE_VAL_ROWS),
    }


# Columns of the per-field table given to the agent, renamed; provenance and real-time
# columns stay with the investigators.
AGENT_FEATURE_COLUMNS = {"field": "name", "historical_definition": "definition",
                         "units_scaling": "units", "valid_time": "valid_time"}


def feature_dictionary(feature_names: list[str]) -> str:
    """The agent's `features.csv`: one row per feature, in column order, definitions only."""
    with (config.DATA_ROOT / "dictionaries" / "predictor-table.csv").open() as handle:
        table = {row["field"]: row for row in csv.DictReader(handle)}
    missing = [name for name in feature_names if name not in table]
    if missing:
        raise RuntimeError(f"predictor-table.csv has no row for {missing[:5]}; update it with the feature list")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(AGENT_FEATURE_COLUMNS.values())
    for name in feature_names:
        writer.writerow(table[name][column] for column in AGENT_FEATURE_COLUMNS)
    return out.getvalue()


class HeadlessBackend:
    name = "headless"
    contract = CONTRACT

    def __init__(self, model: str | None = None, run_dir: Path | None = None, feature_names: list[str] | None = None,
                 arm: str = "primary"):
        self.contract = CONTRACTS[arm]
        self.agent_image = config.ARM_SANDBOX_IMAGES[arm]["agent"]
        self.model = model or config.AGENT_MODEL
        self.run_dir = Path(run_dir or config.RUNS_DIR / "agent")
        self.token = sandbox.load_token()
        self.feature_names = feature_names
        sandbox.ensure_egress()

    def bind_features(self, feature_names: list[str]) -> None:
        self.feature_names = list(feature_names)

    def _populate(self, scratch: Path, prompt: str, start_code: str) -> None:
        if self.feature_names is None:
            raise RuntimeError("feature names not bound; call bind_features before propose")
        (scratch / "candidate.py").write_text(start_code)
        (scratch / "TASK.md").write_text(prompt)
        (scratch / "features.csv").write_text(feature_dictionary(self.feature_names))
        (scratch / "smoke_test.py").write_text(SMOKE_TEST)
        fixture = smoke_fixture(len(self.feature_names))
        np.savez(scratch / "smoke.npz", feature_names=np.array(self.feature_names, dtype=object), **fixture)

    def propose(self, prompt: str, index: int, start_code: str) -> tuple[str, str, dict, dict]:
        scratch = sandbox.new_scratch(f"agent-{index:04d}")
        try:
            self._populate(scratch, prompt, start_code)
            # A primary session is started exactly as before arms existed.
            image = getattr(self, "agent_image", config.SANDBOX_IMAGES["agent"])
            extra = {} if image == config.SANDBOX_IMAGES["agent"] else {"image": image}
            session = sandbox.run_agent_session(
                scratch, INSTRUCTION, self.model, self.token, config.AGENT_TIMEOUT_SECONDS, **extra
            )

            transcripts = self.run_dir / "transcripts"
            transcripts.mkdir(parents=True, exist_ok=True)
            # A session interrupted before its record leaves a transcript at this index,
            # and the resumed run repeats the index. That transcript is the only record
            # of what the first session did, so the repeat's files take a suffix instead.
            suffix = ""
            if (transcripts / f"transcript_{index:04d}.jsonl").exists() or (transcripts / f"stderr_{index:04d}.txt").exists():
                suffix = "-resumed-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            transcript_path = transcripts / f"transcript_{index:04d}{suffix}.jsonl"
            with transcript_path.open("x") as handle:
                handle.write(session.stdout)
            if session.stderr:
                with (transcripts / f"stderr_{index:04d}{suffix}.txt").open("x") as handle:
                    handle.write(session.stderr)

            events = transcript_audit.parse_events(session.stdout)
            audit = transcript_audit.audit(events)
            meta = transcript_audit.session_metadata(events)
            if meta.get("api_key_source") not in (None, "none"):
                audit.violations.append(f"session authenticated with an API key ({meta['api_key_source']})")
                audit.passed = False
            if session.timed_out:
                audit.violations.append(f"session exceeded {config.AGENT_TIMEOUT_SECONDS} s and was killed")
                audit.passed = False

            meta.update(
                {
                    "backend": self.name,
                    "pinned_model": self.model,
                    "container": session.container,
                    "container_returncode": session.returncode,
                    "session_wall_seconds": round(session.wall_seconds, 2),
                    "transcript": transcript_path.name,
                    "transcript_sha256": sha256_file(transcript_path),
                    "audit": audit.as_dict(),
                }
            )

            # The agent controls /work, so both files are read without following links.
            raw_code = sandbox.read_returned_file(scratch / "candidate.py", max_bytes=256 * 1024)
            raw_rationale = sandbox.read_returned_file(scratch / "RATIONALE.txt", max_bytes=16 * 1024)
            if raw_code is None:
                # Logged as an audit failure so the session's transcript and metadata
                # are kept, rather than lost to an exception.
                audit.violations.append("session left no regular candidate.py under 256 KiB")
                audit.passed = False
                meta["audit"] = audit.as_dict()
                code = ""
            else:
                code = raw_code.decode("utf-8", errors="replace")
            meta["unchanged"] = code == start_code
            # A session that never reached the model, or ended in error, produced no
            # attempt. Scoring the untouched starting file would log a result the agent
            # did not make.
            reached_model = any(m != "<synthetic>" for m in meta.get("resolved_models") or [])
            if meta.get("is_error") or not reached_model or session.returncode != 0:
                meta["session_failed"] = True
            rationale = raw_rationale.decode("utf-8", errors="replace").strip() if raw_rationale else ""
            rationale = (rationale.splitlines() or [""])[0][:400]
            usage = meta.pop("usage", None) or {}
            return code, rationale, usage, meta
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
