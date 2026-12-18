"""Evaluate and optionally learn Memory through the canonical AWAM runtime."""

import argparse
import sys
from pathlib import Path

from awam.evaluation.online import main
from train_awam.memory.release import prepare_candidate_corpus
from train_awam.memory.observation_learning import produce_primitive_observation_memory
from train_awam.memory.agent_learning import _frontmatter
from awam.contracts.common import project_path
from awam.memory.layered import LayeredPlannerMemory
import json


def _learning_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--learn-memory", action="store_true")
    parser.add_argument("--learning-base-memory", type=Path)
    parser.add_argument("--learning-candidate-memory", type=Path)
    parser.add_argument("--learning-cell-tag")
    parser.add_argument("--learning-task-language")
    return parser.parse_known_args(argv)


def run(argv: list[str]) -> int:
    learning, remaining = _learning_args(argv)
    if not learning.learn_memory:
        return main(remaining)
    required = {
        "--learning-base-memory": learning.learning_base_memory,
        "--learning-candidate-memory": learning.learning_candidate_memory,
        "--learning-cell-tag": learning.learning_cell_tag,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise SystemExit("--learn-memory requires " + ", ".join(missing))
    candidate = learning.learning_candidate_memory.resolve()
    if not candidate.exists():
        prepare_candidate_corpus(learning.learning_base_memory, candidate)
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--benchmark", default="bicoord")
    selector.add_argument("--task")
    selected, _ = selector.parse_known_args(remaining)
    benchmark = selected.benchmark
    if benchmark == "robodojo" and not selected.task:
        raise SystemExit("RoboDojo observation learning requires one explicit --task")
    task = selected.task or "move_stapler_pad"
    memory = LayeredPlannerMemory(candidate, benchmark=benchmark)
    memory.require_task(task)
    memory.verify_integrity()
    if learning.learning_task_language:
        language = learning.learning_task_language
    else:
        metadata, _ = _frontmatter(candidate /
            memory.manifest["tasks"][task]["task_family"])
        language = metadata["task_language"]

    def produce(loop, model, run_dir, _summary):
        try:
            produce_primitive_observation_memory(
                inference_loop=loop, model=model, run_dir=run_dir,
                candidate_corpus=candidate, cell_tag=learning.learning_cell_tag,
                task=task, task_language=language, suite=benchmark)
        except Exception as exc:
            # Preserve the physical result even when post-episode analysis fails.
            # A separate production manifest makes the failed denominator visible.
            (Path(run_dir) / "memory_production_manifest.json").write_text(json.dumps({
                "schema": "awam-primitive-observation-learning-v1",
                "status": "PRODUCTION_ERROR", "task": task,
                "cell_tag": learning.learning_cell_tag,
                "environment_solved": _summary.success,
                "error": f"{type(exc).__name__}: {exc}",
                "conversation": project_path(Path(run_dir) / "memory_production_conversation.json"),
                "effectiveness_validated": False, "published_changes": [],
            }, indent=2) + "\n")

    # The episode reads the same copy-on-write corpus that its continuation
    # updates after termination; the immutable base release is never mutated.
    if "--planner-memory" in remaining:
        index = remaining.index("--planner-memory")
        remaining[index + 1] = str(candidate)
    else:
        remaining.extend(["--planner-memory", str(candidate)])
    return main(remaining, post_episode_memory=produce)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--memory-mode" not in argv:
        argv.extend(["--memory-mode", "enabled"])
    raise SystemExit(run(argv))
