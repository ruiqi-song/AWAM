"""Stage1 release boundary, independent of GPU dependencies.

Release stages are project milestones, not the paper's two training stages.
"""
from __future__ import annotations


def validate_stage1_runtime(args, *, post_episode_memory=None, release_stage="stage1"):
    if release_stage != "stage1":
        raise ValueError("Only the Stage1 release is available")
    if (args.benchmark != "bicoord" or args.memory_mode != "enabled"
            or args.agent_mode != "harnessvla" or post_episode_memory is not None
            or args.action_checkpoint is not None or args.record_primitives
            or getattr(args, "gt_metadata", None) is not None
            or getattr(args, "diagnostic_chunks", None) is not None):
        raise ValueError("Stage1 requires BiCoord RPent with read-only Memory and frozen WAM; "
                         "physical feedback, RL and online Memory learning are deferred")
    if args.official_test_case is None:
        raise ValueError("Stage1 requires an official screened BiCoord test case")
    if (args.condition_catalog is None or args.deployment_config is None
            or args.planner_memory is None):
        raise ValueError("Stage1 requires explicit Memory, condition catalog and deployment config")
