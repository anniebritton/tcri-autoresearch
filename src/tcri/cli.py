"""Command-line entry points.

Run with `uv run python -m tcri.cli <command>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tcri import artifacts, capture, config, dataset, identity, nulls, provenance, realtime, sandbox, scripted_search
from tcri import shipsrii
from tcri import agent_loop as loop_module
from tcri.evaluator import Evaluator


def cmd_build_dataset(args: argparse.Namespace) -> None:
    frame = dataset.build(limit=args.limit)
    print(f"cases: {len(frame):,}  columns: {len(frame.columns):,}")
    print(f"written: {dataset.CASE_TABLE}")


def cmd_resolve_identity(args: argparse.Namespace) -> None:
    best_track = pd.read_parquet(dataset.BEST_TRACK_TABLE)
    best_track = best_track[best_track["atcf_id"].str[-4:].astype(int) >= args.since]
    result = identity.resolve(best_track)
    result.mapping.to_parquet(config.DERIVED_DIR / "identity_mapping.parquet", index=False)
    result.confident_pairs.to_csv(config.DERIVED_DIR / "identity_confident_pairs.csv", index=False)
    result.ambiguous_pairs.to_csv(config.DERIVED_DIR / "identity_ambiguous_pairs.csv", index=False)
    print(json.dumps(result.notes, indent=2))
    print(json.dumps(identity.audit_case_table(dataset.load(), result.mapping), indent=2))


def cmd_check_identity(args: argparse.Namespace) -> None:
    mapping = pd.read_parquet(config.DERIVED_DIR / "identity_mapping.parquet")
    paths = [config.IBTRACS_DIR / name for name in config.IBTRACS_FILES]
    print(json.dumps(identity.check_against_ibtracs(mapping, paths), indent=2))


def cmd_prepare(args: argparse.Namespace) -> None:
    evaluator = Evaluator()
    evaluator.prepare()
    print(json.dumps(evaluator.build_report, indent=2, default=str))
    print("base-rate reference:", json.dumps(evaluator.base_rate_reference()))
    print("reference Brier on validation:", evaluator.reference_score("validation"))
    if args.report:
        evaluator.save_report(Path(args.report))


def cmd_score(args: argparse.Namespace) -> None:
    if args.isolation == "process":
        print("warning: process isolation is a development tool, not a boundary; "
              "every reported result is scored with --isolation docker")
    else:
        sandbox.require_current_runner()
    evaluator = Evaluator(null_replicate=args.null_replicate)
    evaluator.prepare()
    result = evaluator.score_candidate(Path(args.candidate), isolation=args.isolation)
    print(json.dumps({
        "status": result.status,
        "score": result.score,
        "wall_seconds": round(result.wall_seconds, 2),
        "n_validation": result.n_validation,
    }, indent=2))
    if result.stderr_tail:
        print(result.stderr_tail)


def _workdir(args: argparse.Namespace, arm: str) -> Path:
    """Explicit workdir, else runs/<arm> for real labels or runs/null-<k>/<arm> for a null replicate."""
    if args.workdir:
        return Path(args.workdir)
    if args.null_replicate is not None:
        return config.RUNS_DIR / f"null-{args.null_replicate}" / arm
    return config.RUNS_DIR / arm


def cmd_scripted_search(args: argparse.Namespace) -> None:
    workdir = _workdir(args, "scripted")
    # Before the manifest, so a refused restart leaves the workdir untouched.
    scripted_search.refuse_unless_resuming(workdir / "scripted_search.jsonl", args.resume)
    workdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "null_replicate": args.null_replicate, "budget": args.budget, "resume": args.resume,
        **provenance.code_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with (workdir / "manifests.jsonl").open("a") as handle:
        handle.write(json.dumps(manifest, sort_keys=True) + "\n")
    results = scripted_search.run(
        budget=args.budget, workdir=workdir, patience=args.patience,
        evaluator=Evaluator(null_replicate=args.null_replicate), isolation="docker", resume=args.resume,
    )
    scored = [item for item in results if item.score is not None]
    print(f"queries: {len(results)}  scored: {len(scored)}")
    if scored:
        best = min(scored, key=lambda item: item.score)
        print(f"best score: {best.score}  params: {best.params}")


def agent_loop_settings(args: argparse.Namespace) -> tuple[int, int]:
    """The run's attempt budget and patience, after the arm's defaults and refusals.

    The wide-memory arm defaults to its declared rule (at most 50 attempts, patience
    10) and refuses a larger budget or another patience; its null replicates are
    100-104 and the primary arm's are 0-19, so a null run of one arm cannot reuse the
    other's labels.
    """
    wide = args.arm == "wide-memory"
    iterations = args.iterations if args.iterations is not None else (config.WIDE_MEMORY_MAX_ROUNDS if wide else 10)
    patience = args.patience if args.patience is not None else (
        config.WIDE_MEMORY_PATIENCE_ROUNDS if wide else config.PATIENCE_ROUNDS)
    if wide and iterations > config.WIDE_MEMORY_MAX_ROUNDS:
        raise SystemExit(f"the wide-memory arm runs at most {config.WIDE_MEMORY_MAX_ROUNDS} attempts")
    if wide and patience != config.WIDE_MEMORY_PATIENCE_ROUNDS:
        raise SystemExit(f"the wide-memory arm's patience is {config.WIDE_MEMORY_PATIENCE_ROUNDS}")
    check_null_replicate(args.arm, args.null_replicate)
    return iterations, patience


def check_null_replicate(arm: str, null_replicate: int | None) -> None:
    """Refuse a null replicate that belongs to the other arm."""
    wide = arm == "wide-memory"
    if null_replicate is not None and wide != (null_replicate in nulls.WIDE_MEMORY_NULL_REPLICATES):
        allowed = nulls.WIDE_MEMORY_NULL_REPLICATES if wide else range(nulls.NULL_REPLICATES)
        raise SystemExit(f"the {arm} arm's null replicates are {allowed.start}-{allowed.stop - 1}")


def cmd_agent_loop(args: argparse.Namespace) -> None:
    iterations, patience = agent_loop_settings(args)
    workdir = _workdir(args, "agent" if args.arm == "primary" else f"agent-{args.arm}")
    # Before the manifest, so a refused restart leaves the workdir untouched.
    loop_module.refuse_unless_resuming(workdir / "attempts.jsonl", args.resume)
    backend = loop_module.make_backend(args.backend, model=args.model, workdir=workdir, arm=args.arm)
    workdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "arm": args.arm,
        "null_replicate": args.null_replicate,
        "backend": backend.name,
        "model": getattr(backend, "model", None),
        "isolation": "docker",
        "iterations_requested": iterations,
        "patience": patience,
        "max_consecutive_failures": args.max_consecutive_failures,
        "resume": args.resume,
        "sandbox": sandbox.describe(args.arm),
        "contract_sha256": hashlib.sha256(backend.contract.encode()).hexdigest(),
        **provenance.code_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifests = loop_module.read_log(workdir / "manifests.jsonl")
    if args.resume and manifests:
        loop_module.check_resume_manifest(manifests[0], manifest)
    with (workdir / "manifests.jsonl").open("a") as handle:
        handle.write(json.dumps(manifest, sort_keys=True) + "\n")
    attempts = loop_module.run(
        iterations=iterations,
        workdir=workdir,
        backend=backend,
        evaluator=Evaluator(null_replicate=args.null_replicate),
        isolation="docker",
        max_consecutive_failures=args.max_consecutive_failures,
        patience=patience,
        resume=args.resume,
        arm=args.arm,
    )
    scored = [item for item in attempts if item.score is not None]
    print(f"iterations: {len(attempts)}  scored: {len(scored)}  backend: {backend.name}")
    if scored:
        best = min(scored, key=lambda item: item.score)
        print(f"best score: {best.score} at attempt {best.index}")


def cmd_artifacts(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    arm = artifacts.arm_of(workdir)
    evaluator = None
    if not args.static_only:
        sandbox.require_current_runner(arm)
        evaluator = Evaluator(null_replicate=artifacts.null_replicate_of(workdir))
        evaluator.prepare()
    runner = config.ARM_SANDBOX_IMAGES[arm]["runner"]
    if args.importance:
        if evaluator is None:
            raise SystemExit("--importance fits candidates in the runner container; drop --static-only")
        if evaluator.null_replicate is not None or arm != "primary":
            raise SystemExit("--importance describes the primary arm's real-label runs only")
        out = Path(args.out) if args.out else None
        result = artifacts.release_importance(workdir, evaluator, runner_image=runner, out=out)
    else:
        result = artifacts.run_measures(workdir, evaluator, every_iteration=args.every_iteration, runner_image=runner)
    artifacts.write(result, Path(args.out) if args.out else None)


def cmd_rii_coverage(args: argparse.Namespace) -> None:
    # Identifiers only leave the evaluator frame; no label column reaches the audit.
    cases_keys = shipsrii.case_keys(Evaluator().prepare())
    mapping = pd.read_parquet(config.DERIVED_DIR / "identity_mapping.parquet")
    records, duplicates = shipsrii.parse_archive()
    result = shipsrii.match(records, cases_keys, mapping)
    result.matched.to_parquet(config.DERIVED_DIR / "shipsrii_matched.parquet", index=False)
    files = result.files
    print("files by season and status:")
    print(files.pivot_table(index="season", columns="status", values="stem", aggfunc="size", fill_value=0).to_string())
    print("files by layout:", files["layout"].value_counts(dropna=False).to_dict())
    print("byte-identical duplicate stems dropped:", duplicates)
    print("usable files with SHIPS-RII 30/24 = 0.0%:", int((files["rii_30_24"] == 0.0).sum()), "of", int((files["status"] == "ok").sum()))
    matched = result.matched
    print("matched cases by status:", matched["status"].value_counts().to_dict())
    print("cases whose file basin differs from case basin:",
          matched[matched["file_basin"].notna() & (matched["file_basin"] != matched["basin"])].groupby(["atcf_id", "file_basin"]).size().to_dict())
    print("failed files:", files.loc[files["status"] == "failed", ["filename", "reason"]].to_dict("records"))
    print("missing-probability reasons:", files.loc[files["status"] == "missing_probability", "reason"].value_counts().to_dict())
    print("unmatched files by reason:")
    print(files["unmatched_reason"].value_counts().to_string())
    print("coverage of eligible cases:")
    print(shipsrii.coverage_table(result).to_string(index=False))


def cmd_split_demo(args: argparse.Namespace) -> None:
    from tcri import split_demo

    print(json.dumps(split_demo.run(), indent=2))


def cmd_capture(args: argparse.Namespace) -> None:
    root = Path(args.root) if args.root else None
    if args.verify:
        result = capture.verify(root, Path(args.log) if args.log else None)
    else:
        result = capture.run(root)
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


def cmd_build_realtime(args: argparse.Namespace) -> None:
    # The summary carries counts of files, records, cases, and cyclones only. No
    # 2026 label, event count, or rate is computed for display.
    print(json.dumps(realtime.build(as_of=args.as_of), indent=2))


def cmd_score_final(args: argparse.Namespace) -> None:
    from tcri import final_scoring

    candidates = {"baseline": Path(args.baseline)}
    for item in args.candidate:
        name, _, path = item.partition("=")
        if not path or name == "baseline":
            raise SystemExit("--candidate takes NAME=PATH, and NAME may not be 'baseline'")
        candidates[name] = Path(path)
    out_dir = Path(args.out_dir) if args.out_dir else final_scoring.default_out_dir()
    locked = args.partition in config.LOCKED_PARTITIONS
    null = args.null_replicate
    label_set = "real" if null is None else f"null-{null}"
    arm = getattr(args, "arm", "primary")

    def run() -> dict:
        # Before the unlock, so a session that could not complete, or a refused
        # repeat, leaves no unlock record.
        final_scoring.check_arm(candidates, arm, null)
        final_scoring.check_ready(Evaluator, args.partition, null, arm=arm)
        if locked:
            final_scoring.check_locked(candidates, args.partition, args.fit_variant, label_set, out_dir)
        evaluator = Evaluator(allow_locked=locked, unlock_reason=args.unlock_reason if locked else None,
                              null_replicate=null)
        # `score_final` prepares the case table inside its refusal handler, so a failed
        # preparation after the unlock is recorded as a refusal, not left unaccounted.
        return final_scoring.score_final(
            evaluator, candidates, args.partition, fit_variant=args.fit_variant, out_dir=out_dir, arm=arm,
        )

    if locked:
        # The lock is taken before the check and held through the unlock and the
        # scoring, so concurrent sessions serialize; otherwise each would unlock
        # first and then find the others' unlocks unaccounted for.
        with final_scoring.ledger_lock():
            record = run()
    else:
        record = run()
    print(f"written: {record['output']}.json and .npz")
    if record["failures"]:
        print("failures:", json.dumps(record["failures"], indent=2))


def cmd_reconcile_audit(args: argparse.Namespace) -> None:
    from tcri import final_scoring

    event = final_scoring.reconcile_audit(args.entry_utc, args.reason)
    print(json.dumps(event, indent=2))


def cmd_acknowledge_interrupted(args: argparse.Namespace) -> None:
    from tcri import final_scoring

    events = final_scoring.acknowledge_interrupted(args.unlock_utc, args.reason)
    print(json.dumps(events, indent=2))


def cmd_estimand(args: argparse.Namespace) -> None:
    from tcri import final_scoring

    result = final_scoring.primary_estimand(Path(args.validation), Path(args.locked), args.threshold)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


def cmd_floor_simulation(args: argparse.Namespace) -> None:
    from tcri import floor_simulation

    evaluator = Evaluator()
    evaluator.prepare()
    oos = floor_simulation.out_of_sample(evaluator, Path(args.candidate), workers=args.workers)
    runs = [
        floor_simulation.simulate(
            oos["candidate"], oos["reference"], oos["y"], oos["clusters"], oos["seasons"], oos["init_iso"],
            replicates=args.replicates, n_resamples=args.resamples, seed=seed,
        )
        for seed in floor_simulation.SIMULATION_SEEDS
    ]
    result = {
        "candidate": args.candidate,
        "fold_scheme": "leave-one-season-out over fitting seasons",
        "min_events": floor_simulation.floor([run["by_events"] for run in runs]),
        "min_cyclones": floor_simulation.floor([run["by_cyclones"] for run in runs]),
        "runs": runs,
    }
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(json.dumps({key: result[key] for key in ("min_events", "min_cyclones")}))


def cmd_sandbox_build(args: argparse.Namespace) -> None:
    print(json.dumps(sandbox.build_images(args.arm), indent=2))
    sandbox.ensure_egress()
    print(sandbox.dumps(sandbox.describe(args.arm)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tcri", description=__doc__)
    subparsers = parser.add_subparsers(required=True)

    build = subparsers.add_parser("build-dataset", help="parse and join the source records")
    build.add_argument("--limit", type=int, default=None, help="cases per basin, for smoke tests")
    build.set_defaults(func=cmd_build_dataset)

    resolve = subparsers.add_parser("resolve-identity", help="build the physical-cyclone mapping")
    resolve.add_argument("--since", type=int, default=1982)
    resolve.set_defaults(func=cmd_resolve_identity)

    check = subparsers.add_parser("check-identity", help="compare the cyclone mapping with IBTrACS")
    check.set_defaults(func=cmd_check_identity)

    prepare = subparsers.add_parser("prepare", help="report the eligible population and partitions")
    prepare.add_argument("--report", default=None, help="write the build report as JSON")
    prepare.set_defaults(func=cmd_prepare)

    score = subparsers.add_parser("score", help="score one candidate file")
    score.add_argument("candidate")
    score.add_argument("--isolation", default="process", choices=["process", "docker"],
                       help="process is a development tool; reported results use docker")
    score.set_defaults(func=cmd_score)

    resume_help = "continue the run logged in the workdir instead of refusing to start there"
    scripted = subparsers.add_parser("scripted-search", help="run the non-agent comparator arm (runner container)")
    scripted.add_argument("--budget", type=int, default=config.MAX_ROUNDS)
    scripted.add_argument("--patience", type=int, default=config.PATIENCE_ROUNDS,
                          help="stop after this many queries without a Ladder improvement (0 disables)")
    scripted.add_argument("--workdir", default=None, help="default runs/scripted, or runs/null-<k>/scripted")
    scripted.add_argument("--resume", action="store_true", help=resume_help)
    scripted.set_defaults(func=cmd_scripted_search)

    arm_help = ("primary is the preregistered agent arm; wide-memory is the exploratory post-freeze arm "
                "(docs/decision-log.md, 2026-11-18)")
    agent = subparsers.add_parser("agent-loop", help="run the autoresearch loop (runner container)")
    agent.add_argument("--arm", default="primary", choices=config.ARMS, help=arm_help)
    agent.add_argument("--iterations", type=int, default=None,
                       help="total attempts in the run, resumed ones included (default 10; wide-memory 50, at most 50)")
    agent.add_argument("--backend", default="stub", choices=["stub", "headless"])
    agent.add_argument("--resume", action="store_true", help=resume_help)
    agent.add_argument("--patience", type=int, default=None,
                       help=f"stop after this many rounds without a Ladder improvement (0 disables; default "
                            f"{config.PATIENCE_ROUNDS}, wide-memory {config.WIDE_MEMORY_PATIENCE_ROUNDS})")
    agent.add_argument("--max-consecutive-failures", type=int, default=3,
                       help="stop the run after this many agent_error sessions in a row")
    agent.add_argument("--model", default=None)
    agent.add_argument("--workdir", default=None,
                       help="default runs/agent, or runs/null-<k>/agent; runs/agent-wide-memory for the wide-memory arm")
    agent.set_defaults(func=cmd_agent_loop)

    rii = subparsers.add_parser("rii-coverage", help="match SHIPS-RII stext probabilities to eligible cases, 2016-2023")
    rii.set_defaults(func=cmd_rii_coverage)

    null_help = ("score against null-label replicate N instead of the real labels "
                 "(0-19; 100-104 for the wide-memory arm)")
    for sub in (score, scripted, agent):
        sub.add_argument("--null-replicate", type=int, default=None, metavar="N", help=null_help)

    demo = subparsers.add_parser("split-demo", help="fixed baseline under three splits of the fitting period (in process)")
    demo.set_defaults(func=cmd_split_demo)

    capture_parser = subparsers.add_parser("capture", help="versioned capture of the NHC real-time sources")
    capture_parser.add_argument("--verify", action="store_true",
                                help="re-hash every retained version against the manifest instead of fetching")
    capture_parser.add_argument("--root", default=None, help="capture root; defaults to data/capture2026")
    capture_parser.add_argument("--log", default=None,
                                help="where --verify appends its result; defaults to the primary collection")
    capture_parser.set_defaults(func=cmd_capture)

    realtime_parser = subparsers.add_parser("build-realtime", help="build the locked 2026 case table")
    realtime_parser.add_argument("--as-of", default=None,
                                 help="use the capture as it stood at this ISO UTC time")
    realtime_parser.set_defaults(func=cmd_build_realtime)

    final = subparsers.add_parser("score-final", help="score frozen final candidates on one partition")
    final.add_argument("--partition", required=True, choices=sorted({*config.PARTITIONS, *config.REALTIME_PARTITIONS}),
                       help="prospective is refused until PROSPECTIVE_FREEZE_UTC is set; always scored in the runner container")
    final.add_argument("--candidate", action="append", default=[], help="NAME=PATH of a selected candidate")
    final.add_argument("--baseline", default=str(config.REPO_ROOT / "candidates" / "baseline.py"))
    final.add_argument("--fit-variant", default="full", choices=["full", "modern"])
    final.add_argument("--null-replicate", type=int, default=None, metavar="N",
                       help="score a null run's selected candidate on null-label replicate N (historical partitions)")
    final.add_argument("--unlock-reason", default=None, help="required for a locked partition")
    final.add_argument("--arm", default="primary", choices=config.ARMS,
                       help="the arm whose runner image fits every candidate but the baseline; " + arm_help)
    final.add_argument("--out-dir", default=None, help="default: final-scoring/ beside the unlock audit")
    final.set_defaults(func=cmd_score_final)

    reconcile = subparsers.add_parser(
        "reconcile-audit", help="acknowledge one prior unlock-audit entry in the final-scoring ledger"
    )
    reconcile.add_argument("--entry-utc", required=True, help="the audit entry's utc value, exactly as recorded")
    reconcile.add_argument("--reason", required=True, help="why this unlock scored nothing")
    reconcile.set_defaults(func=cmd_reconcile_audit)

    interrupted = subparsers.add_parser(
        "acknowledge-interrupted",
        help="record that a locked scoring session was killed before writing any output, so its open candidate "
             "may be scored once more",
    )
    interrupted.add_argument("--unlock-utc", required=True, help="the session's unlock_utc, exactly as recorded")
    interrupted.add_argument("--reason", required=True, help="how the session was killed and that no result was seen")
    interrupted.set_defaults(func=cmd_acknowledge_interrupted)

    estimand = subparsers.add_parser("estimand", help="primary difference of differences from two score-final runs")
    estimand.add_argument("--validation", required=True, help="validation .npz from score-final")
    estimand.add_argument("--locked", required=True, help="locked-test .npz from score-final")
    estimand.add_argument("--threshold", type=int, default=config.RI_THRESHOLD_KT)
    estimand.add_argument("--out", default=None)
    estimand.set_defaults(func=cmd_estimand)

    floor = subparsers.add_parser("floor-simulation", help="set the prospective floors from fitting data only (frozen baseline, process isolation)")
    floor.add_argument("--candidate", default=str(config.REPO_ROOT / "candidates" / "baseline.py"))
    floor.add_argument("--workers", type=int, default=4)
    floor.add_argument("--replicates", type=int, default=1000)
    floor.add_argument("--resamples", type=int, default=2000)
    floor.add_argument("--out", default=None)
    floor.set_defaults(func=cmd_floor_simulation)

    measures = subparsers.add_parser(
        "artifacts", help="model family, size, numeric literals, and predictors used, for one agent run's candidates")
    measures.add_argument("--workdir", required=True, help="an agent-loop run directory")
    measures.add_argument("--every-iteration", action="store_true",
                          help="count predictors used for every scored candidate, not only the selected one")
    measures.add_argument("--static-only", action="store_true", help="skip the predictor count; no container runs")
    measures.add_argument("--importance", action="store_true",
                          help="permutation importance within the fitting partition for every Ladder release")
    measures.add_argument("--out", default=None)
    measures.set_defaults(func=cmd_artifacts)

    build_sandbox = subparsers.add_parser("sandbox-build", help="build the sandbox images and start the egress proxy")
    build_sandbox.add_argument(
        "--arm", default="primary", choices=config.ARMS,
        help="primary builds the three primary images; wide-memory builds only its runner and agent images, "
             "on top of the primary images as currently tagged")
    build_sandbox.set_defaults(func=cmd_sandbox_build)

    return parser


def main() -> None:
    warnings.filterwarnings("ignore")
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
