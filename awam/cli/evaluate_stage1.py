"""Run Stage 1 RPent evaluation on BiCoord or RoboDojo."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Use the same checkpoint, deployment and output contract on both benchmarks."""
    parser.add_argument("--checkpoint", type=Path, required=True, help="WAM weights")
    parser.add_argument(
        "--deployment-config", type=Path, required=True,
        help="Deployment descriptor matching the weights and normalization",
    )
    parser.add_argument("--output", type=Path, required=True, help="Evaluation output directory")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("bicoord", "robodojo"))
    args = list(sys.argv[1:] if argv is None else argv)
    benchmark = parser.parse_args(args[:1]).benchmark
    if benchmark == "bicoord":
        from awam.cli.evaluate_bicoord_stage1 import main as evaluate
    else:
        from awam.evaluation.robodojo_official import main as evaluate
    evaluate(args[1:])


if __name__ == "__main__":
    main()
