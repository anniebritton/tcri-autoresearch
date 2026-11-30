"""Descriptive measures of the candidate files one agent run produced.

The protocol ("Run-To-Run Variation") reports, for every kept candidate of a run,
its model family, its lines of code, and its count of numeric literals, and for the
selected candidate the iteration that released it and the number of predictors its
predictions depend on. The static measures read source only and never run it. The
predictor count fits the candidate in the runner container and predicts on a fixed
sample of fitting-partition rows, so it reads no validation or locked data.
"""

from __future__ import annotations

import ast
import io
import json
import tokenize
from pathlib import Path

import numpy as np

from tcri import config
from tcri.agent_loop import Attempt, check_kept_candidates, ladder_best
from tcri.provenance import read_jsonl

# A testable column with fewer observed values than this in the sample is reported as sparse.
SPARSE_ROWS = 5

# scikit-learn subpackages whose classes are predictive models rather than
# preprocessing, selection, or utilities.
ESTIMATOR_MODULES = frozenset({
    "calibration", "discriminant_analysis", "dummy", "ensemble", "gaussian_process", "isotonic",
    "kernel_ridge", "linear_model", "naive_bayes", "neighbors", "neural_network", "semi_supervised", "svm", "tree",
})

# Model libraries importable only in the wide-memory arm's images.
WIDE_MEMORY_LIBRARIES = ("catboost", "lightgbm", "statsmodels", "xgboost")


def _imports(tree: ast.Module) -> dict[str, str]:
    """Map each name an import binds to the dotted path it stands for."""
    bound = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    bound[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    bound[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                bound[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return bound


def _dotted(node: ast.AST) -> list[str] | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return [node.id, *reversed(parts)]


def library_references(tree: ast.Module, root: str) -> list[str]:
    """Sorted dotted paths under `root` that the source refers to, resolved through imports."""
    bound = _imports(tree)
    found = set()
    for node in ast.walk(tree):
        # The outermost attribute chain only; `a.b.C` is one reference, not three.
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(getattr(node, "ctx", None), ast.Load):
            parts = _dotted(node)
            if parts and parts[0] in bound:
                path = ".".join([bound[parts[0]], *parts[1:]])
                if path.split(".")[0] == root:
                    found.add(path)
    # Drop prefixes of longer references, which are the same chain seen part-way.
    return sorted(p for p in found if not any(q.startswith(p + ".") for q in found))


# The models the wide-memory arm's added libraries offer: a class by its name, and a
# training function as `library.function`. Data containers (`lightgbm.Dataset`,
# `xgboost.DMatrix`, `catboost.Pool`), callbacks, and loaded `Booster` objects are not models.
ADDED_LIBRARY_MODELS = {
    "lightgbm": ("LGBMClassifier", "LGBMRegressor", "LGBMRanker", "train"),
    "xgboost": ("XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor", "train"),
    "catboost": ("CatBoostClassifier", "CatBoostRegressor", "CatBoost", "train"),
    "statsmodels": ("Logit", "Probit", "MNLogit", "GLM", "GEE", "OLS", "WLS", "Poisson", "NegativeBinomial",
                    "BinomialBayesMixedGLM", "logit", "probit", "mnlogit", "glm", "gee", "ols", "wls", "poisson"),
}
# statsmodels reuses model names for link functions (`families.links.Logit`), so its models
# count only when reached through a module that defines models.
STATSMODELS_MODEL_MODULES = ("statsmodels.api", "statsmodels.formula.api", "statsmodels.discrete",
                             "statsmodels.genmod.generalized_linear_model", "statsmodels.genmod.generalized_estimating_equations",
                             "statsmodels.genmod.bayes_mixed_glm", "statsmodels.regression")


def model_classes(tree: ast.Module) -> list[str]:
    """Model classes the source refers to, such as `LogisticRegression` or `LGBMClassifier`.

    scikit-learn estimators by class name, and the models of the wide-memory arm's added
    libraries (`ADDED_LIBRARY_MODELS`), a training function named with its library.
    """
    out = set()
    for path in library_references(tree, "sklearn"):
        parts = path.split(".")
        if len(parts) >= 3 and parts[1] in ESTIMATOR_MODULES and parts[-1][:1].isupper():
            out.add(parts[-1])
    for root, names in ADDED_LIBRARY_MODELS.items():
        for path in library_references(tree, root):
            name = path.split(".")[-1]
            if root == "statsmodels" and (".links." in path or not path.startswith(STATSMODELS_MODEL_MODULES)):
                continue
            if name in names:
                out.add(name if name[:1].isupper() else f"{root}.{name}")
    return sorted(out)


def _docstring_lines(tree: ast.Module) -> set[int]:
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            first_value = getattr(first, "value", None)
            if isinstance(first, ast.Expr) and isinstance(first_value, ast.Constant) and isinstance(first_value.value, str):
                lines.update(range(first.lineno, first.end_lineno + 1))
    return lines


def lines_of_code(source: str, tree: ast.Module) -> int:
    """Lines holding code: not blank, not only a comment, and not part of a docstring."""
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING, tokenize.ENDMARKER}
    lines = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in skip:
            lines.update(range(token.start[0], token.end[0] + 1))
    return len(lines - _docstring_lines(tree))


def numeric_literals(tree: ast.Module) -> list[float]:
    """Every int, float, or complex literal other than 0 and 1; booleans are not numbers here."""
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, complex) and node.value not in (0, 1):
            values.append(node.value)
    return values


def static_measures(source: str) -> dict:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"parsed": False, "error": f"SyntaxError: {exc.msg} (line {exc.lineno})"}
    literals = numeric_literals(tree)
    classes = model_classes(tree)
    return {
        "parsed": True,
        "model_classes": classes,
        "model_family": "+".join(classes) if classes else "no model class",
        "uses_scipy_optimize": any(p.startswith("scipy.optimize") for p in library_references(tree, "scipy")),
        # The wide-memory arm's added libraries the source refers to, models or not.
        "wide_memory_libraries": [root for root in WIDE_MEMORY_LIBRARIES if library_references(tree, root)],
        "lines_of_code": lines_of_code(source, tree),
        "numeric_literals": len(literals),
        "distinct_numeric_literals": len({repr(v) for v in literals}),
    }


def predictors_used(evaluator, candidate_path: Path, isolation: str = "docker",
                    n_rows: int = config.ARTIFACT_SAMPLE_ROWS, seed: int = config.ARTIFACT_SEED,
                    runner_image: str | None = None) -> dict:
    """How many predictors the fitted candidate's predictions depend on.

    The candidate is fitted on the full fitting partition, as in scoring. A fixed
    sample of fitting rows is then predicted twice unchanged and once with each column
    permuted within the sample. A column is used when permuting it changes any
    prediction of the sample. A column with fewer than two distinct values in the
    sample, a missing value counting as one value, is untestable rather than unused,
    and a column with fewer than `SPARSE_ROWS` observed values in the sample is counted
    as sparse, since a dependence that shows only on its few rows is easily missed.

    Each prediction batch holds one version of every sample row, so batches are the
    size of the sample, about the size of a scoring batch. If the two unchanged copies
    differ, the candidate's predictions are not a function of the row alone (random,
    or dependent on the rest of the batch), no count is defined, and the status says so.
    The sample rows are rows the model was fitted on; a model that memorizes its
    training rows may depend on predictors differently out of sample.
    """
    fit_x, fit_y, _ = evaluator.matrices("fit")
    rng = np.random.default_rng(seed)
    sample = fit_x[np.sort(rng.choice(len(fit_x), size=min(n_rows, len(fit_x)), replace=False))]
    n, p = sample.shape
    blocks, untestable, sparse = [sample, sample], [], []
    for j in range(p):
        column = sample[:, j]
        observed = column[~np.isnan(column)]
        if len(np.unique(observed)) + int(len(observed) < n) < 2:
            untestable.append(j)
        elif len(observed) < SPARSE_ROWS:
            sparse.append(j)
        shuffled = sample.copy()
        for _ in range(20):  # a permutation that happens to leave the column unchanged tests nothing
            shuffled[:, j] = column[rng.permutation(n)]
            if j in untestable or not np.array_equal(shuffled[:, j], column, equal_nan=True):
                break
        blocks.append(shuffled)
    target = np.vstack(blocks)
    # Group = sample row: `cyclone_batches` then puts one version of each row in each batch.
    groups = np.tile(np.arange(n), p + 2)
    predictions, failure = evaluator.predict(candidate_path, fit_x, fit_y, target, groups, isolation=isolation,
                                             runner_image=runner_image)
    if failure is not None:
        return {"status": failure.status, "detail": failure.detail}
    copies = predictions.reshape(p + 2, n)
    out = {"n_predictors_offered": p, "n_untestable": len(untestable), "n_sparse": len(sparse), "sample_rows": n}
    if not np.array_equal(copies[0], copies[1]):
        return {"status": "nondeterministic", "n_predictors_used": None, **out}
    changed = np.any(copies[2:] != copies[0], axis=1)
    used = [j for j in range(p) if changed[j] and j not in untestable]
    names = evaluator.features
    return {"status": "ok", "n_predictors_used": len(used), **out, "used": [names[j] for j in used]}


def version_groups(n_rows: int, n_versions: int, versions_per_batch: int) -> np.ndarray:
    """Group labels for `cyclone_batches` over `n_versions` stacked copies of `n_rows` rows.

    `cyclone_batches` puts the members of a group in different batches. Version b of
    row i joins group i + n_rows * (b % k), except the two unchanged copies (b = 0, 1),
    which share group i with every version b where b % k = 0, so that they never meet in
    one batch; a batch then holds up to k versions of each row.
    """
    k = max(1, int(versions_per_batch))
    version = np.repeat(np.arange(n_versions), n_rows)
    slot = np.where(version < 2, 0, version % k)
    return np.tile(np.arange(n_rows), n_versions) + n_rows * slot


def permutation_importance(evaluator, candidate_path: Path, isolation: str = "docker",
                           runner_image: str | None = None, seed: int = config.ARTIFACT_SEED,
                           last_fit_season: int = config.IMPORTANCE_LAST_FIT_SEASON,
                           n_permutations: int = config.IMPORTANCE_PERMUTATIONS,
                           versions_per_batch: int = config.IMPORTANCE_VERSIONS_PER_BATCH,
                           timeout_seconds: int = config.IMPORTANCE_TIMEOUT_SECONDS) -> dict:
    """Permutation importance of every candidate-visible predictor, within the fitting partition.

    The candidate is fitted on the fitting-partition seasons through `last_fit_season`
    and predicts the later fitting-partition seasons (the split is by season, so each
    physical cyclone is on one side). For each predictor, its column is permuted across
    those target cases `n_permutations` times, and the predictor's importance is the
    mean, over the permutations, of the increase in mean Brier score on the 30 kt labels
    over the unpermuted predictions. No validation or locked case is read.

    Every version of the target cases (two unchanged copies and one per predictor and
    permutation) is predicted in one call, in batches of up to `versions_per_batch`
    versions of each case rather than in batches of one case per cyclone (decision of
    2026-11-19). The two unchanged copies of each case fall in different batches with
    different companions; if they differ by more than `config.IMPORTANCE_COPY_TOLERANCE`
    (the largest difference is recorded), the candidate's predictions depend on more
    than the row (randomness, or the rest of the batch, which reading another case of the
    same cyclone would require), no importance is defined, and the status is
    `batch_dependent`. A predictor whose target column has fewer than two distinct values,
    a missing value counting as one, is untestable and has importance 0 by construction.
    """
    fit_x, fit_y, meta = evaluator.matrices("fit")
    seasons = meta["season"].to_numpy()
    if (meta.groupby("physical_id")["season"].nunique() > 1).any():
        raise ValueError("a physical cyclone spans two seasons; the season split would divide it")
    inner, target = seasons <= last_fit_season, seasons > last_fit_season
    if not inner.any() or not target.any():
        raise ValueError(f"no fitting-partition seasons on one side of {last_fit_season}")
    x, y = fit_x[target], fit_y[target]
    n, p = x.shape
    rng = np.random.default_rng(seed)
    n_versions = 2 + p * n_permutations
    stacked = np.tile(x, (n_versions, 1))  # one preallocated array; each version then permutes one column
    untestable = []
    for j in range(p):
        column = x[:, j]
        observed = column[~np.isnan(column)]
        if len(np.unique(observed)) + int(len(observed) < n) < 2:
            untestable.append(j)
        for r in range(n_permutations):
            version = 2 + j * n_permutations + r
            stacked[version * n:(version + 1) * n, j] = column[rng.permutation(n)]
    groups = version_groups(n, n_versions, versions_per_batch)
    predictions, failure = evaluator.predict(candidate_path, fit_x[inner], fit_y[inner], stacked, groups,
                                             timeout_seconds=timeout_seconds, isolation=isolation,
                                             runner_image=runner_image)
    out = {"fit_seasons": [int(seasons[inner].min()), int(seasons[inner].max())],
           "target_seasons": [int(seasons[target].min()), int(seasons[target].max())],
           "target_cases": n, "target_cyclones": int(meta["physical_id"][target].nunique()),
           "n_predictors": p, "n_permutations": n_permutations, "seed": seed}
    if failure is not None:
        return {"status": failure.status, "detail": failure.detail, **out}
    copies = predictions.reshape(n_versions, n)
    out["max_copy_difference"] = float(np.max(np.abs(copies[0] - copies[1])))
    if out["max_copy_difference"] > config.IMPORTANCE_COPY_TOLERANCE:
        return {"status": "batch_dependent", **out}
    brier = float(np.mean((copies[0] - y) ** 2))
    increases = (np.mean((copies[2:] - y) ** 2, axis=1) - brier).reshape(p, n_permutations)
    names = evaluator.features
    return {"status": "ok", **out, "brier_unpermuted": brier,
            "untestable": [names[j] for j in untestable],
            "importance": {names[j]: {"mean": float(increases[j].mean()), "sd": float(increases[j].std(ddof=1))
                                      if n_permutations > 1 else 0.0} for j in range(p)}}


def release_importance(workdir: Path, evaluator, isolation: str = "docker",
                       runner_image: str | None = None, out: Path | None = None) -> dict:
    """Permutation importance for every Ladder release of one agent run, in release order.

    Restricted to the releases (attempts whose score was a Ladder improvement) by the
    decision of 2026-11-19; the other scored candidates are not described. Every
    release's file is checked before any fit, and with `out` the result is rewritten
    after each release, so a later failure keeps the releases already described.
    """
    workdir = Path(workdir)
    attempts = read_attempts(workdir)
    codes = check_kept_candidates(workdir, attempts)
    releases = [a.index for a in attempts if a.ladder_improved]
    missing = [i for i in releases if i not in codes]
    if missing:
        raise ValueError(f"Ladder releases without a kept candidate file: {missing}")
    selected = ladder_best(attempts)
    result = {"workdir": str(workdir), "selected_index": selected.index if selected else None,
              "release_indices": releases, "releases": []}
    for index in releases:
        result["releases"].append({"index": index, **static_measures(codes[index]),
                                   "importance": permutation_importance(
                                       evaluator, workdir / f"candidate_{index:04d}.py", isolation, runner_image)})
        if out is not None:
            write(result, out)
    return result


def read_attempts(workdir: Path) -> list[Attempt]:
    """The run's attempt records, refusing a log too old to identify its candidates."""
    records = read_jsonl(Path(workdir) / "attempts.jsonl")
    if not records:
        raise ValueError(f"{workdir} holds no attempts.jsonl records")
    if any("ladder_improved" not in r for r in records):
        raise ValueError("the log predates Ladder records; its selected candidate cannot be identified")
    known = set(Attempt.__dataclass_fields__)
    return [Attempt(**{k: v for k, v in r.items() if k in known}) for r in records]


def null_replicate_of(workdir: Path) -> int | None:
    """The run's null-label replicate, from every attempt record and the manifest, which must agree."""
    values = {a.null_replicate for a in read_attempts(workdir)}
    values |= {m.get("null_replicate") for m in read_jsonl(Path(workdir) / "manifests.jsonl")}
    if len(values) != 1:
        raise ValueError(f"attempt records and manifests disagree on the null replicate: {sorted(values, key=str)}")
    return values.pop()


def arm_of(workdir: Path) -> str:
    """The run's arm, from every attempt record and the manifest, which must agree."""
    values = {a.arm or "primary" for a in read_attempts(workdir)}
    values |= {m.get("arm") or "primary" for m in read_jsonl(Path(workdir) / "manifests.jsonl")}
    if len(values) != 1:
        raise ValueError(f"attempt records and manifests disagree on the arm: {sorted(values)}")
    return values.pop()


def run_measures(workdir: Path, evaluator=None, every_iteration: bool = False, isolation: str = "docker",
                 runner_image: str | None = None) -> dict:
    """Static measures for every kept candidate of one agent run; the predictor count
    for the selected candidate, or for every scored candidate with `every_iteration`.

    `evaluator` is needed only for the predictor count; without one it is skipped.
    Attempt indices start at 0.
    """
    workdir = Path(workdir)
    attempts = read_attempts(workdir)
    codes = check_kept_candidates(workdir, attempts)  # refuses a kept file whose hash is missing or wrong
    selected = ladder_best(attempts)
    rows = []
    for attempt in attempts:
        if attempt.index not in codes:
            continue  # a session that failed before returning code kept no file
        row = {"index": attempt.index, "status": attempt.status, "ladder_improved": attempt.ladder_improved,
               **static_measures(codes[attempt.index])}
        wanted = attempt.status == "ok" and (every_iteration or (selected and attempt.index == selected.index))
        if evaluator is not None and wanted:
            row["predictors"] = predictors_used(evaluator, workdir / f"candidate_{attempt.index:04d}.py", isolation,
                                                runner_image=runner_image)
        rows.append(row)
    return {
        "workdir": str(workdir),
        "selected_index": selected.index if selected else None,
        "iterations_logged": len(attempts),
        "candidates": rows,
    }


def write(result: dict, out: Path | None) -> None:
    text = json.dumps(result, indent=2) + "\n"
    if out is None:
        print(text, end="")
    else:
        Path(out).write_text(text)
