"""Build source-bound sampling weights for the current dataset order."""

from __future__ import annotations

import argparse
from pathlib import Path
from awam.cli import dispatch
from train_wam.data.sampling_weights import (
    build_bicoord_sampling,
    build_robodojo_sampling,
    build_primitive_balance,
)

# bicoord


def _bicoord_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    build_bicoord_sampling(args.root, args.output)


# robodojo


def _robodojo_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    build_robodojo_sampling(args.root, args.evaluation, args.output)


# primitive-balance


def _primitive_balance_cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--evaluation-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--gp-stride", type=int, default=1)
    p.add_argument("--uniform-mixture", type=float, default=0.5)
    p.add_argument("--factor-cap", type=float, default=2.0)
    a = p.parse_args(argv)
    build_primitive_balance(
        a.root, a.evaluation_dir, a.output, a.gp_stride, a.uniform_mixture, a.factor_cap
    )


def main(argv=None):
    return dispatch(
        __doc__,
        {
            "bicoord": _bicoord_cli,
            "robodojo": _robodojo_cli,
            "primitive-balance": _primitive_balance_cli,
        },
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
