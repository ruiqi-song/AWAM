"""Freeze cases, run RPent decisions, and review RoboDojo Memory offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument(
        "--dataset", type=Path, default=Path("data/datasets/robodojo_primitive_9")
    )
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument(
        "--selection",
        type=Path,
        help="Freeze only the episodes/cases in an existing panel",
    )
    prepare28 = sub.add_parser(
        "prepare-28", help="Freeze one episode per task on an exact 28-row grid"
    )
    prepare28.add_argument(
        "--dataset", type=Path, default=Path("data/datasets/robodojo_primitive_9")
    )
    prepare28.add_argument("--output", type=Path, required=True)
    prepare28.add_argument(
        "--episode-panel",
        type=Path,
        help="Prepare only locked episodes; uses published panel when present",
    )
    prepare28.add_argument(
        "--task",
        action="append",
        help="Optional smoke-test task; omitted selects all 35",
    )
    run = sub.add_parser("run")
    run.add_argument("--cases", type=Path, required=True)
    run.add_argument(
        "--memory", type=Path, default=Path("train_awam/data/prior_memory_robodojo")
    )
    run.add_argument(
        "--planner-config",
        type=Path,
        default=Path("train_awam/configs/planner/deepseek.example.yaml"),
    )
    run.add_argument(
        "--planner-model",
        help="Explicit provider-prefixed model override, recorded in run identity",
    )
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--limit", type=int)
    run.add_argument(
        "--case-selection",
        type=Path,
        help="Source-bound explicit offline case panel JSON",
    )
    run.add_argument("--max-requests", type=int, default=12)
    run.add_argument("--timeout", type=float, default=180)
    run.add_argument("--resume", action="store_true")
    continuous = sub.add_parser(
        "run-episode",
        help="One persistent recorded conversation; stop at first GT mismatch",
    )
    continuous.add_argument("--cases", type=Path, required=True)
    continuous.add_argument(
        "--task",
        action="append",
        help="Run selected tasks from existing frozen inputs without exporting them again",
    )
    continuous.add_argument(
        "--memory", type=Path, default=Path("train_awam/data/prior_memory_robodojo")
    )
    continuous.add_argument(
        "--planner-config",
        type=Path,
        default=Path("train_awam/configs/planner/deepseek.example.yaml"),
    )
    continuous.add_argument("--planner-model")
    continuous.add_argument(
        "--matching",
        choices=("strict", "boundary", "sequence"),
        help="strict checks recorded alignment; sequence checks order without timestamps",
    )
    continuous.add_argument(
        "--episode-panel",
        type=Path,
        help="Locked task episodes; defaults to the published panel when present",
    )
    continuous.add_argument(
        "--observation-policy", choices=("aligned", "free"), default="aligned"
    )
    continuous.add_argument(
        "--semantic",
        action="store_true",
        help="Evaluator-private semantic equivalence fallback; uncertain stops",
    )
    continuous.add_argument("--output", type=Path, required=True)
    continuous.add_argument("--workers", type=int, default=4)
    continuous.add_argument("--max-requests", type=int, default=100)
    continuous.add_argument("--timeout", type=float, default=600)
    review = sub.add_parser("report")
    review.add_argument("--cases", type=Path, required=True)
    review.add_argument("--run", type=Path, required=True)
    paired = sub.add_parser("compare")
    paired.add_argument("--current-run", type=Path, required=True)
    paired.add_argument("--control-run", type=Path, required=True)
    paired.add_argument("--output", type=Path, required=True)
    gt = sub.add_parser("review-gt")
    gt.add_argument("--run", type=Path, required=True)
    gt.add_argument(
        "--baseline",
        type=Path,
        help="Previous Memory run using identical frozen inputs",
    )
    gt.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for attribute, manifest_name in [
        ("dataset", "dataset_manifest.json"),
        ("cases", "manifest.json"),
        ("run", "run_manifest.json"),
    ]:
        location = getattr(args, attribute, None)
        identity = location / manifest_name if location else None
        if (
            identity
            and identity.is_file()
            and json.loads(identity.read_text()).get("benchmark") == "real_robot"
        ):
            parser.error("Real RPent is owned by deploy/AWAM: python -m AWAM.offline")
    root = Path(__file__).resolve().parents[3]
    output = getattr(args, "output", getattr(args, "run", None))
    if output is not None:
        outputs = root / "outputs"
        if (
            outputs.is_symlink()
            or output.resolve() == outputs
            or not output.resolve().is_relative_to(outputs)
        ):
            parser.error("output must be under real project-local outputs/")
    if args.command == "prepare-28":
        from train_awam.memory.offline_cases import freeze_28

        dataset_manifest = json.loads(
            (args.dataset / "dataset_manifest.json").read_text()
        )
        if dataset_manifest.get("benchmark") == "real_robot":
            parser.error(
                "Real RPent moved to deploy/AWAM: python -m AWAM.offline prepare"
            )
        panel = args.episode_panel
        default_panel = Path("train_awam/configs/robodojo/evaluation_episodes.json")
        if panel is None and default_panel.exists():
            panel = default_panel
        result = freeze_28(
            args.dataset, args.output, tasks=args.task, episode_panel=panel
        )
        result = {
            key: value for key, value in result.items() if key != "artifacts_sha256"
        }
    elif args.command == "prepare":
        from train_awam.memory.offline_cases import freeze

        result = freeze(args.dataset, args.output, selection=args.selection)
        result = {
            key: value for key, value in result.items() if key != "artifacts_sha256"
        }
    elif args.command == "run-episode":
        from awam.evaluation.offline_episode import run

        panel = args.episode_panel
        default_panel = Path("train_awam/configs/robodojo/evaluation_episodes.json")
        benchmark = json.loads((args.cases / "manifest.json").read_text()).get(
            "benchmark", "robodojo"
        )
        if benchmark == "real_robot":
            parser.error("Real RPent moved to deploy/AWAM: python -m AWAM.offline run")
        if panel is None and benchmark == "robodojo" and default_panel.exists():
            panel = default_panel
        result = run(
            args.cases,
            args.memory,
            args.planner_config,
            args.output,
            workers=args.workers,
            max_requests=args.max_requests,
            timeout=args.timeout,
            planner_model=args.planner_model,
            matching=args.matching or "sequence",
            semantic=args.semantic,
            observation_policy=args.observation_policy,
            episode_panel=panel,
            live_review=True,
            tasks=args.task,
        )
    elif args.command == "run":
        from awam.evaluation.offline_decision import run

        result = run(
            args.cases,
            args.memory,
            args.planner_config,
            args.output,
            workers=args.workers,
            limit=args.limit,
            max_requests=args.max_requests,
            timeout=args.timeout,
            resume=args.resume,
            planner_model=args.planner_model,
            case_selection=args.case_selection,
        )
    elif args.command == "review-gt":
        from awam.review.memory import review_gt

        result = review_gt(args.run, args.output, baseline=args.baseline)
    elif args.command == "compare":
        from awam.review.memory import compare

        result = compare(args.current_run, args.control_run, args.output)
    else:
        from awam.evaluation.offline_decision import load_frozen
        from awam.review.memory import report

        load_frozen(args.cases)
        result = report(args.cases, args.run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result.get("status") == "INCOMPLETE")


if __name__ == "__main__":
    raise SystemExit(main())
