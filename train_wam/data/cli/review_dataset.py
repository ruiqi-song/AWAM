"""Render native source annotations and released datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from train_wam.data.review.robodojo import (
    DEFAULT_LABELS,
    DEFAULT_OUTPUT,
    ROOT,
    DEFAULT_RULES,
)
from train_wam.data.review.real_dataset import render as render_real
from awam.cli import dispatch
from train_wam.data.review.robodojo import render_robodojo

# robodojo


def _robodojo_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "data/datasets/robodojo_source"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT / "primitive_dataset_review"
    )
    parser.add_argument(
        "--agent-review", type=Path, default=DEFAULT_OUTPUT / "primitive_task_review_ds"
    )
    parser.add_argument(
        "--all-episodes",
        action="store_true",
        help="Render every annotation instead of one episode per task",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2,
        help="Randomly sample this many episodes per task (default: 2)",
    )
    parser.add_argument(
        "--seed", type=int, help="Seed for reproducible random sampling"
    )
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument(
        "--release",
        type=Path,
        help="Display published composition instructions and inclusion status",
    )
    args = parser.parse_args(argv)
    result = render_robodojo(
        args.labels,
        args.source,
        args.output,
        args.agent_review,
        args.all_episodes,
        None if args.all_episodes else args.sample_size,
        args.seed,
        args.rules,
        args.release,
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in {"assets", "selection", "episodes"}
            },
            ensure_ascii=False,
        )
    )


# real
def _real_cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path("data/datasets/real_primitive_6_all_data")
    )
    p.add_argument(
        "--output", type=Path, default=Path("outputs/real_primitive_6_all_data/review")
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--episodes-per-task", type=int, default=3)
    a = p.parse_args(argv)
    render_real(a.root, a.output, a.workers, a.episodes_per_task)


def main(argv=None):
    return dispatch(
        __doc__,
        {
            "robodojo": _robodojo_cli,
            "real": _real_cli,
        },
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
