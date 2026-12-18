"""Collect complete RPent source Records and certify native reconstruction."""

import argparse
from pathlib import Path
import sys


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    selection = parser.add_mutually_exclusive_group(required=True)

    selection.add_argument("--plan", type=Path)

    selection.add_argument("--all-tasks", action="store_true")

    parser.add_argument("--shard-index", type=int, default=0)

    parser.add_argument("--shard-count", type=int, default=1)

    parser.add_argument("--planner-config", type=Path, default=Path("api.yaml"))

    parser.add_argument("--max-turns", type=int, default=128)

    parser.add_argument(
        "--max-records",
        type=int,
        default=4,
        help="Stop after this many actual WAM blocks, independent of episode success",
    )

    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("ckpts/primitive9_balance_ab_20261120/last.pt"),
    )

    parser.add_argument(
        "--deployment-config",
        type=Path,
        default=Path("train_awam/configs/robodojo/deployment.json"),
    )

    parser.add_argument(
        "--policy-checkpoint",
        type=Path,
        help="Optional complete paired RL checkpoint for source WAM",
    )

    parser.add_argument("--device", default="cuda:0")

    parser.add_argument("--sim-device", type=int, default=0)

    parser.add_argument("--max-rows", type=int, default=112)

    parser.add_argument("--max-prefix-rows", type=int, default=448)

    parser.add_argument("--records-per-source", type=int, default=2)

    parser.add_argument("--certification-workers", type=int, default=2)

    parser.add_argument("--capture-interval", type=float, default=1.0)

    parser.add_argument("--collect-only", action="store_true")

    parser.add_argument("--split", choices=("train", "development"), default="train")

    args = parser.parse_args(argv)

    if not 0 <= args.shard_index < args.shard_count:
        parser.error("Require 0 <= shard-index < shard-count")

    if (
        min(
            args.max_turns,
            args.max_rows,
            args.max_records,
            args.records_per_source,
            args.certification_workers,
        )
        < 1
        or args.max_prefix_rows < 0
        or not 0 <= args.capture_interval <= 10
    ):
        parser.error(
            "Positive preparation budgets and capture interval in [0,10] required"
        )

    if args.split != "train" and not args.collect_only:
        parser.error("Heldout sources cannot produce actor-training certificates")

    root = Path(__file__).resolve().parents[3]

    out = args.output.resolve()

    out.relative_to(root / "outputs")

    return args


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "third_party/RPent"))
    from train_awam.post_training.robodojo.collection import RecordPreparation

    RecordPreparation(args).run()


if __name__ == "__main__":
    main()
