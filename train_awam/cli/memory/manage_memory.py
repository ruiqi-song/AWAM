"""Manage memory with explicit workflow subcommands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from train_awam.memory.bicoord_memory_builder import (
    DEFAULT_TASK_SOURCE,
    DEFAULT_PRIMITIVE_SOURCE,
    DEFAULT_CATALOG,
    DEFAULT_INSTRUCTION_ROOT,
    DEFAULT_ANNOTATIONS,
    DEFAULT_OUTPUT,
    build,
)
from train_awam.memory.release import publish, status, verify
from awam.memory.bindings import default_memory_root
from awam.cli import dispatch


# build
def _build_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("bicoord", "robodojo"), default="bicoord")
    parser.add_argument("--dataset", type=Path,
                        help="Released RoboDojo Primitive dataset for train-only Memory")
    parser.add_argument("--official-goals", type=Path,
                        help="Source-bound RoboDojo official task goal summaries")
    parser.add_argument("--task-source", type=Path, default=DEFAULT_TASK_SOURCE)
    parser.add_argument("--primitive-source", type=Path, default=DEFAULT_PRIMITIVE_SOURCE)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--instruction-root", type=Path, default=DEFAULT_INSTRUCTION_ROOT)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--runtime-bindings", type=Path,
                        help="Memory v5 release owning hash-bound runtime sidecars; defaults to --task-source")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--global-source", type=Path, help="Optional authored Global directory; defaults to formal Memory/global")
    args = parser.parse_args(argv)
    if args.benchmark == "robodojo":
        from train_awam.memory.robodojo_memory_builder import build as build_robodojo, DEFAULT_DATASET, DEFAULT_GOALS
        from awam.memory.bindings import DEFAULT_ROBODOJO_MEMORY
        result = build_robodojo(dataset=args.dataset or DEFAULT_DATASET,
                               goals=args.official_goals or DEFAULT_GOALS,
                               output=args.output or DEFAULT_ROBODOJO_MEMORY,
                               global_source=args.global_source)
        output = args.output or DEFAULT_ROBODOJO_MEMORY
        if json.loads((output / 'release_manifest.json').read_text()).get('family_construction_stage') == 'solutions':
            from train_awam.memory.robodojo_capability_summary import publish_summary
            result['capability_summary'] = publish_summary(output)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.dataset or args.official_goals or args.global_source:
        parser.error("RoboDojo source/stage options require --benchmark robodojo")
    print(json.dumps(build(task_source=args.task_source,
                           primitive_source=args.primitive_source,
                           catalog=args.catalog,
                           instruction_root=args.instruction_root,
                           annotations=args.annotations,
                           runtime_bindings=args.runtime_bindings,
                           output=args.output or DEFAULT_OUTPUT),
                     indent=2, ensure_ascii=False))


# release
def _release_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("publish", "verify", "status", "prepare"))
    parser.add_argument("--benchmark", choices=("bicoord", "robodojo"), default="bicoord")
    parser.add_argument("--base-release", type=Path)
    parser.add_argument("--candidate-corpus", type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.candidate_corpus is None:
            parser.error("prepare requires --candidate-corpus")
        from train_awam.memory.release import prepare_candidate_corpus
        result = {"candidate_corpus": str(prepare_candidate_corpus(
            args.base_release or default_memory_root(args.benchmark), args.candidate_corpus))}
    else:
        if args.base_release is not None or args.candidate_corpus is not None:
            parser.error("candidate options require prepare")
        result = (publish(benchmark=args.benchmark) if args.command == "publish" else
              status(benchmark=args.benchmark) if args.command == "status" else
              verify(default_memory_root(args.benchmark)))
    print(json.dumps(result, indent=2))


def main(argv=None):
    return dispatch(__doc__, {
        'build': _build_cli,
        'publish': lambda args: _release_cli(['publish', *args]),
        'verify': lambda args: _release_cli(['verify', *args]),
        'status': lambda args: _release_cli(['status', *args]),
        'prepare': lambda args: _release_cli(['prepare', *args]),
    }, argv)


if __name__ == '__main__':
    raise SystemExit(main())
