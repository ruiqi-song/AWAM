"""BiCoord Stage1: frozen Agentic Reasoning and WAM execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from awam.cli.evaluate_stage1 import add_common_arguments


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_common_arguments(parser)
    for name in ("stats", "condition-catalog", "assets-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-base", type=Path, default=Path("ckpts"))
    parser.add_argument(
        "--planner-memory", type=Path,
        default=Path("train_awam/data/prior_memory_bicoord"),
    )
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--qwen-device", default="cuda:0")
    parser.add_argument("--qwen", default="data/models/Qwen3.5-27B")
    parser.add_argument("--planner-provider", choices=("qwen-local", "api"), default="api")
    parser.add_argument("--planner-config", type=Path, help="API configuration (default: api.yaml)")
    parser.add_argument("--official-test-case", type=Path, required=True)
    return parser


def runtime_arguments(args):
    result = ["--benchmark", "bicoord", "--memory-mode", "enabled",
              "--agent-mode", "harnessvla", "--text-encoding", "online",
              "--no-record-prediction-video"]
    from awam.evaluation.bicoord_screening import validate_test_case

    case = json.loads(args.official_test_case.read_text())
    task, seed = case.get("task"), case.get("reset_seed")
    if not isinstance(task, str) or not task.strip() or type(seed) is not int:
        raise ValueError("BiCoord test case requires a task and integer reset seed")
    validate_test_case(case, task, seed)
    result.extend(["--task", task, "--reset-seed", str(seed)])
    if args.planner_provider == "api" and args.planner_config is None:
        result.extend(["--planner-config", "api.yaml"])
    for key, value in vars(args).items():
        if value is not None:
            result.extend(["--" + key.replace("_", "-"), str(value)])
    return result


def main(argv=None):
    args = build_parser().parse_args(argv)
    # Keep --help usable before installing Torch, SAPIEN and RPent.
    from awam.evaluation.online import main as evaluate
    return evaluate(runtime_arguments(args), release_stage="stage1")


if __name__ == "__main__":
    raise SystemExit(main())
