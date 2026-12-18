"""Validate frozen WAM using simulation, RoboDojo RPC or recorded real observations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import traceback

import yaml
import time

import numpy as np
from PIL import Image

from awam.execution.observation import (
    THREE_CAMERA_LAYOUT_ID, build_three_camera_mosaic, validate_native_observation,
)
from awam.evaluation.collision_audit import ForbiddenContactRecorder
from awam.evaluation.primitive_completion import PrimitiveCompletionEvaluator
from awam.simulation.physics import capture_primitive_facts
from awam.contracts.common import canonical_hash
from awam.execution.executor import PrimitiveWAMDeployment, load_native_policy


from awam.adapters.record_grounding import ground_record, _object_bindings, _target_binding
from awam.adapters.robotwin.actor_bindings import bind_task_actors, prepare_native_task_evaluator
from awam.memory.bindings import list_tasks, load_task_instruction, load_task_records
from awam.contracts.common import file_sha256 as _file_sha256
from awam.cli import dispatch


def _save_inputs(observation, root, stem):
    images, arrays = {}, {}
    for name in ("head_camera", "left_camera", "right_camera"):
        rgb = np.asarray(observation["observation"][name]["rgb"], dtype=np.uint8)
        # Keep model-visible observations lossless so review can reproduce the
        # same candidate without simulator replay or JPEG-induced input drift.
        path = root / f"{stem}_{name}.png"
        Image.fromarray(rgb).save(path, compress_level=1)
        images[name] = path.name
        arrays[name] = rgb
    mosaic = Image.fromarray(build_three_camera_mosaic(
        arrays["head_camera"], arrays["left_camera"], arrays["right_camera"]))
    path = root / f"{stem}_three_camera_mosaic.png"
    mosaic.save(path, compress_level=1)
    images["mosaic"] = path.name
    images["mosaic_layout_id"] = THREE_CAMERA_LAYOUT_ID
    return images


def _action_heatmap(action, path):
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(11, 4))
    image = axis.imshow(action.T, aspect="auto", cmap="coolwarm")
    axis.set_xlabel("horizon step")
    axis.set_ylabel("action dimension")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def use_task_condition(scope: str, task: str, primitive: str) -> bool:
    return scope == "task" or (scope == "capability" and task == "lift_pot")


def training_aligned_condition(task: str, record_index: int, spec: dict) -> str | None:
    """Return the canonical condition family emitted by the training dataset.

    The live executor uses legacy manipulation records for physical grounding,
    while PrimitiveWAM was trained on the native V4 condition serializer.  Keep
    the physical contract unchanged and bridge only that text-schema boundary.
    """
    primitive = spec["primitive"]
    args = spec["arguments"]
    if task == "handover_block":
        if primitive == "handover":
            return ("Handover the block with the left arm while Handover the "
                    "block with the right arm.")
        if primitive in {"grasp", "lift"}:
            return f"{primitive.title()} the block with the {args['arm']} arm."
    if task in {"stack_blocks_two", "stack_blocks_three", "stack_bowls_two"}:
        item_index = record_index // 4
        ordinal = ("first", "second", "third")[item_index]
        category = "bowl" if "bowls" in task else "block"
        verb = {"grasp": "Grasp", "lift": "Lift", "move": "Carry",
                "place": "Place"}[primitive]
        target = ("the bowl stack location" if item_index == 0 else
                  "the stacked bowls")
        suffix = f" toward {target}" if primitive in {"move", "place"} else ""
        return f"{verb} the {ordinal} {category} with the {args['arm']} arm{suffix}."
    return None


def _shadow_primitive_key(spec):
    """Identity whose evaluator state may span Planner-controlled chunks."""
    return canonical_hash({key: spec.get(key) for key in
                           ("primitive", "primitive_id", "interaction_mode", "arguments", "termination")})


def _run_step(policy, env, task, spec, assets, *, max_chunks, execute_steps,
              step_callback=None, completion_guard=None, prediction_callback=None,
              robot_observable_callback=None, motion_summary_callback=None,
              oracle_controls_execution=True, planner_reobserve_after_chunk=False,
              shadow_state=None, actor_binder=bind_task_actors):
    """Execute one grounded Primitive and retain simulator truth as evidence.

    ``oracle_controls_execution`` is kept for the standalone physical evaluator.
    Harness-style deployment must set it to ``False`` and provide
    Harness mode executes one fixed prefix and returns to the Planner. Simulator
    actor/contact facts are shadow labels only and cannot shorten an action
    prefix or advance the Primitive lifecycle.
    """
    action_horizon = int(getattr(policy, "action_horizon", 32))
    if not 1 <= execute_steps <= action_horizon:
        raise ValueError(f"execute_steps must be in [1, {action_horizon}]")
    if planner_reobserve_after_chunk and (oracle_controls_execution or max_chunks != 1):
        raise ValueError("Planner reobserve mode requires oracle control off and exactly one chunk")
    if not oracle_controls_execution and not planner_reobserve_after_chunk:
        raise ValueError("oracle-disabled execution requires Planner reobserve mode")
    actors = actor_binder(task, env)
    objects = _object_bindings({**spec, "task": task}, actors)
    target, target_xyz = _target_binding(task, env, spec, actors)
    mixed = spec.get("interaction_mode") == "bimanual_mixed"
    if mixed:
        lane_runtime = {}
        for side, lane_spec in spec["lane_specs"].items():
            lane_objects = _object_bindings({**lane_spec, "task": task}, actors)
            lane_target, lane_xyz = _target_binding(task, env, lane_spec, actors)
            lane_runtime[side] = (lane_spec, lane_objects, lane_target, lane_xyz)
        def capture():
            return {"mixed_lanes": {side: capture_primitive_facts(
                env, objects=lane_objects, target=lane_target, target_xyz=lane_xyz)
                for side, (_, lane_objects, lane_target, lane_xyz)
                in lane_runtime.items()}}
    else:
        def capture():
            return capture_primitive_facts(
                env, objects=objects, target=target, target_xyz=target_xyz)
    if shadow_state is None:
        initial = capture()
        if mixed:
            evaluators = {side: PrimitiveCompletionEvaluator()
                          for side in lane_runtime}
            evaluator = None
        else:
            evaluator = PrimitiveCompletionEvaluator()
            evaluators = None
    else:
        key = _shadow_primitive_key(spec)
        if shadow_state.get("key") != key:
            shadow_state.clear()
            shadow_state.update(key=key, initial=capture())
            if mixed:
                shadow_state["evaluators"] = {
                    side: PrimitiveCompletionEvaluator() for side in lane_runtime}
            else:
                shadow_state["evaluator"] = PrimitiveCompletionEvaluator()
        initial = shadow_state["initial"]
        evaluator = shadow_state.get("evaluator")
        evaluators = shadow_state.get("evaluators")
    chunks, timeline = [], []
    success, failure_reason = False, None
    # Released Primitive IDs are hierarchical identities and may contain '/'.
    # Artifact filenames must preserve identity without creating undeclared
    # subdirectories inside the assets directory.
    safe_primitive_id = str(spec["primitive_id"]).replace("/", "__")
    stem = f"{task}_{safe_primitive_id}"
    for chunk_index in range(max_chunks):
        if int(env.take_action_cnt) >= int(env.step_lim):
            failure_reason = "simulator_step_budget_exhausted"
            break
        observation = env.get_obs()
        validate_native_observation(observation)
        images = _save_inputs(observation, assets, f"{stem}_chunk{chunk_index:02d}_input")
        proprio = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        proprio_path = assets / f"{stem}_chunk{chunk_index:02d}_proprio.npy"
        np.save(proprio_path, proprio, allow_pickle=False)
        chunk_initial_facts = capture()
        contact_recorder = ForbiddenContactRecorder(env, manipulated=objects, target=target)
        contact_recorder.capture(step=0)
        chunk_initial_progress = float(
            min(value._progress for value in evaluators.values())
            if mixed else evaluator._progress)
        started = time.perf_counter()
        action = np.asarray(policy._infer_action_chunk(observation, spec["condition"]), dtype=np.float32)
        latency = time.perf_counter() - started
        if action.shape != (action_horizon, 14) or not np.isfinite(action).all():
            raise ValueError(f"invalid robot-policy output: {action.shape}")
        action_path = assets / f"{stem}_chunk{chunk_index:02d}_action.npy"
        executed_path = assets / f"{stem}_chunk{chunk_index:02d}_executed.npy"
        heatmap = assets / f"{stem}_chunk{chunk_index:02d}_action.png"
        np.save(action_path, action, allow_pickle=False)
        np.save(executed_path, action[:execute_steps], allow_pickle=False)
        _action_heatmap(action, heatmap)
        chunks.append({
            "chunk": chunk_index, "condition": spec["condition"], "images": images,
            "candidate_id": f"{stem}_chunk{chunk_index:02d}",
            "initial_facts": chunk_initial_facts,
            "initial_progress": chunk_initial_progress,
            "proprio": proprio_path.name, "proprio_shape": list(proprio.shape),
            "proprio_sha256": _file_sha256(proprio_path),
            "action": action_path.name, "action_heatmap": heatmap.name,
            "action_shape": list(action.shape), "action_dtype": str(action.dtype),
            "generated_sha256": _file_sha256(action_path),
            "executed_action": executed_path.name,
            "executed_sha256": _file_sha256(executed_path),
            "executed_rows": min(execute_steps, len(action)),
            "action_min": float(action.min()), "action_max": float(action.max()),
            "latency_s": latency,
        })
        if prediction_callback is not None:
            prediction_callback(chunks[-1], action, assets)
        actual_rows = []
        robot_trajectory = ([robot_observable_callback()]
                            if robot_observable_callback is not None else [])
        simulator_exhausted = False
        for row in action[:execute_steps]:
            before_count = int(env.take_action_cnt)
            if before_count >= int(env.step_lim):
                failure_reason = "simulator_step_budget_exhausted"
                simulator_exhausted = True
                break
            env.take_action(row)
            if hasattr(policy, "record_observation"):
                policy.record_observation(env.get_obs())
            contact_recorder.capture(step=len(timeline) + 1)
            if step_callback is not None:
                step_callback(len(timeline) + 1)
            if int(env.take_action_cnt) != before_count + 1:
                if int(env.take_action_cnt) >= int(env.step_lim):
                    failure_reason = "simulator_step_budget_exhausted"
                    simulator_exhausted = True
                    break
                raise RuntimeError("official RoboTwin did not execute one [14] action")
            actual_rows.append(row.copy())
            if robot_observable_callback is not None:
                robot_trajectory.append(robot_observable_callback())
            after = capture()
            if mixed:
                lane_results = {side: evaluators[side].evaluate(
                    lane_spec["termination"], initial["mixed_lanes"][side],
                    after["mixed_lanes"][side])
                    for side, (lane_spec, _, _, _) in lane_runtime.items()}
                result = {
                    "verified": True, "source": "robotwin_mixed_lane_evaluators",
                    "predicate": "all_lane_predicates",
                    "predicate_satisfied": all(value["predicate_satisfied"]
                                               for value in lane_results.values()),
                    "stable_action_count": min(value["stable_action_count"]
                                               for value in lane_results.values()),
                    "progress": min(value["progress"] for value in lane_results.values()),
                    "evidence": {"lanes": lane_results},
                }
            else:
                result = evaluator.evaluate(spec["termination"], initial, after)
            if completion_guard is not None:
                guard = completion_guard(spec, after)
                if not isinstance(guard, dict) or "satisfied" not in guard:
                    raise ValueError("completion_guard must return a mapping with satisfied")
                result = {**result, "base_predicate_satisfied": result["predicate_satisfied"],
                          "completion_guard": guard,
                          "predicate_satisfied": bool(result["predicate_satisfied"] and
                                                      guard["satisfied"])}
            timeline.append({"step": len(timeline) + 1, "chunk": chunk_index,
                             "facts": after, "evaluation": result})
            env.eval_success = False
            if oracle_controls_execution and result["predicate_satisfied"]:
                success = True
                break
        # Persist exactly the submitted rows. Only the standalone oracle mode
        # may shorten a prefix; Harness observable mode always completes it.
        np.save(executed_path, np.asarray(actual_rows, dtype=np.float32).reshape(-1, 14), allow_pickle=False)
        chunks[-1]["executed_rows"] = len(actual_rows)
        chunks[-1]["executed_sha256"] = _file_sha256(executed_path)
        if robot_trajectory:
            if len(robot_trajectory) != len(actual_rows) + 1:
                raise RuntimeError("measured robot trajectory is not step-aligned")
            trajectory_path = assets / f"{stem}_chunk{chunk_index:02d}_robot_trajectory.json"
            trajectory_path.write_text(json.dumps(robot_trajectory, sort_keys=True) + "\n")
            chunks[-1]["robot_trajectory"] = trajectory_path.name
            chunks[-1]["robot_trajectory_sha256"] = _file_sha256(trajectory_path)
            chunks[-1]["robot_motion_summary"] = (
                motion_summary_callback(robot_trajectory)
                if motion_summary_callback is not None else None)
        final_observation = env.get_obs()
        chunks[-1]["final_images"] = _save_inputs(
            final_observation, assets, f"{stem}_chunk{chunk_index:02d}_final")
        chunks[-1]["final_progress"] = float(
            min(value._progress for value in evaluators.values())
            if mixed else evaluator._progress)
        chunks[-1]["collision_evidence"] = contact_recorder.audit()
        if success:
            break
        if simulator_exhausted:
            break
    if not success and failure_reason is None and not planner_reobserve_after_chunk:
        failure_reason = "primitive_budget_exhausted"
    final_images = _save_inputs(env.get_obs(), assets, f"{stem}_final")
    oracle_success = any(item["evaluation"]["predicate_satisfied"] for item in timeline)
    return {**spec, "success": success, "failure_reason": failure_reason,
            "control_provider": ("robotwin_oracle" if oracle_controls_execution else
                                 "planner_reobserve_after_fixed_prefix_v1"),
            "planner_reobserve_after_chunk": bool(planner_reobserve_after_chunk),
            "oracle_controls_execution": bool(oracle_controls_execution),
            "oracle_success": oracle_success,
            "initial_facts": initial,
            "executed_steps": len(timeline), "chunks": chunks, "timeline": timeline,
            "final_images": final_images}


def _run_task_tail(policy, env, task, condition, assets, *, max_chunks, execute_steps):
    """Finish the episode after the last Primitive boundary for the task Gate."""
    chunks, timeline = [], []
    success = bool(env.check_success())
    for chunk_index in range(max_chunks):
        if success or int(env.take_action_cnt) >= int(env.step_lim):
            break
        observation = env.get_obs()
        validate_native_observation(observation)
        stem = f"{task}_episode_tail_chunk{chunk_index:02d}"
        images = _save_inputs(observation, assets, f"{stem}_input")
        started = time.perf_counter()
        action = np.asarray(policy._infer_action_chunk(observation, condition), dtype=np.float32)
        latency = time.perf_counter() - started
        if action.shape != (32, 14) or not np.isfinite(action).all():
            raise ValueError(f"invalid Faster-WAM output: {action.shape}")
        action_path = assets / f"{stem}_action.npy"
        executed_path = assets / f"{stem}_executed.npy"
        heatmap = assets / f"{stem}_action.png"
        np.save(action_path, action, allow_pickle=False)
        np.save(executed_path, action[:execute_steps], allow_pickle=False)
        _action_heatmap(action, heatmap)
        chunks.append({"chunk": chunk_index, "condition": condition, "images": images,
                       "action": action_path.name, "action_heatmap": heatmap.name,
                       "generated_sha256": _file_sha256(action_path),
                       "executed_action": executed_path.name,
                       "executed_sha256": _file_sha256(executed_path),
                       "executed_rows": min(execute_steps, len(action)),
                       "action_shape": list(action.shape), "latency_s": latency})
        for row in action[:execute_steps]:
            env.eval_success = False
            env.take_action(row)
            success = bool(env.check_success())
            timeline.append({"step": len(timeline) + 1, "chunk": chunk_index,
                             "robotwin_task_success": success})
            if success:
                break
    final_images = _save_inputs(env.get_obs(), assets, f"{task}_episode_final")
    return {"condition": condition, "success": success, "executed_steps": len(timeline),
            "chunks": chunks, "timeline": timeline, "final_images": final_images,
            "failure_reason": None if success else "episode_budget_exhausted"}


def _write_payload(output, payload):
    (output / "data.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _resume_deployment_matches(payload, identity):
    """Prevent appending a different delta or changed file to an existing review."""
    for key in ("checkpoint", "checkpoint_sha256", "action_checkpoint", "action_checkpoint_sha256"):
        if payload.get(key) != identity.get(key):
            return False
    previous = payload.get("deployment_identity")
    return previous is None or previous == identity


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--action-checkpoint", type=Path,
                        help="hash-bound action-only post-training checkpoint")
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--model-base", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--benchmark", choices=("robotwin", "bicoord"), default="robotwin")
    parser.add_argument("--runtime-root", type=Path,
                        help="required official runtime root for BiCoord")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-seed", type=int,
                        help="fixed policy noise seed; defaults to --seed")
    parser.add_argument("--seed-map", type=Path,
                        help="JSON task-to-seed map; overrides --seed per task")
    parser.add_argument("--task-config", choices=("demo_clean", "demo_randomized"),
                        default="demo_clean")
    parser.add_argument("--max-chunks", type=int, default=8)
    parser.add_argument("--execute-steps", type=int, default=28)
    parser.add_argument("--tasks", nargs="+", help="tasks in the selected Memory release")
    parser.add_argument("--condition-scope", choices=("released", "capability", "task", "primitive"),
                        default="released",
                        help="capability routes only stack transport/place through task language")
    parser.add_argument("--evidence-split", choices=("train", "development", "confirmation"),
                        default="development",
                        help="immutable lineage role of this executed rollout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="append missing tasks to a compatible partial review")
    parser.add_argument("--allow-seed-override", action="store_true",
                        help="replace failed task rows with an explicitly recorded seed")
    parser.add_argument("--continue-after-primitive-failure", action="store_true",
                        help="collection-only: execute later GT steps from the failed state")
    args = parser.parse_args(argv)
    available = list_tasks()
    if args.tasks is None:
        args.tasks = list(available)
    unknown = sorted(set(args.tasks) - set(available))
    if unknown:
        parser.error(f"tasks absent from selected Memory release: {unknown}")
    return args


def _simulation_cli(argv=None):
    args = parse_args(argv)
    tasks = list_tasks()
    task_tail_policy = ("disabled_step_only" if args.condition_scope == "released"
                        else "legacy_task_language")
    seed_map = (json.loads(args.seed_map.read_text(encoding="utf-8"))
                if args.seed_map else {})
    unknown_seed_tasks = sorted(set(seed_map) - set(tasks))
    if unknown_seed_tasks:
        raise ValueError(f"unknown seed-map tasks: {unknown_seed_tasks}")
    launcher_files = {"screen.log", "run_manifest.json"}
    if (args.output.exists() and not args.resume and
            any(path.name not in launcher_files for path in args.output.iterdir())):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    assets = args.output / "assets"
    assets.mkdir(parents=True, exist_ok=args.resume)
    random.seed(args.seed)
    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    deployment = PrimitiveWAMDeployment(
        checkpoint=args.checkpoint, dataset_stats=args.dataset_stats,
        model_base=args.model_base, device=args.device,
        seed=args.seed if args.policy_seed is None else args.policy_seed,
        execute_prefix_steps=args.execute_steps, action_checkpoint=args.action_checkpoint)
    policy = load_native_policy(deployment)
    deployment_identity = policy.deployment_identity
    data_path = args.output / "data.json"
    if args.resume and data_path.is_file():
        payload = json.loads(data_path.read_text())
        if payload.get("schema") != "primitivewam_stage_one_gt_step_live_evaluation":
            raise ValueError("resume output has an incompatible schema")
        prior_seed_map = payload.get("seed_map", {})
        seed_map_changed = prior_seed_map != seed_map
        if seed_map_changed and args.allow_seed_override:
            changed_tasks = {task for task in set(prior_seed_map) | set(seed_map)
                             if prior_seed_map.get(task) != seed_map.get(task)}
            existing = {row["task"]: row for row in payload.get("tasks", [])}
            if (not changed_tasks <= set(args.tasks) or any(
                    existing.get(task, {}).get("passed") for task in changed_tasks)):
                raise ValueError("seed override may change only requested previously-failed tasks")
            payload["seed_map"] = seed_map
            seed_map_changed = False
        if (payload.get("task_tail_policy", "legacy_task_language") != task_tail_policy or
                (payload.get("seed") != args.seed and not args.allow_seed_override) or
                not _resume_deployment_matches(payload, deployment_identity) or
                payload.get("condition_scope") != args.condition_scope or
                payload.get("task_config") != args.task_config or
                payload.get("benchmark", "robotwin") != args.benchmark or
                seed_map_changed or
                payload.get("continue_after_primitive_failure", False) !=
                args.continue_after_primitive_failure or
                payload.get("evidence_split", "development") != args.evidence_split):
            raise ValueError("resume output does not match seed/checkpoint")
    else:
        payload = {
            "schema": "primitivewam_stage_one_gt_step_live_evaluation", "schema_version": "1.0",
            "seed": args.seed, "seed_map": seed_map, "task_config": args.task_config,
            "condition_scope": args.condition_scope, "requested_tasks": [],
            "benchmark": args.benchmark,
            "runtime": (str(args.runtime_root.resolve()) if args.runtime_root else
                        "robotwin/evaluation/WAM-pinned-RoboTwin2.0"),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": _file_sha256(args.checkpoint),
            "action_checkpoint": deployment_identity["action_checkpoint"],
            "action_checkpoint_sha256": deployment_identity["action_checkpoint_sha256"],
            "policy_seed": deployment_identity["policy_seed"],
            "robot_action_backend": "primitivewam",
            "deployment_identity": deployment_identity,
            "inference_mode": deployment_identity["inference_mode"], "tasks": [], "passed": False,
            "evidence_split": args.evidence_split,
            "continue_after_primitive_failure": args.continue_after_primitive_failure,
            "task_tail_policy": task_tail_policy,
            "source_path_remap": json.loads(os.environ.get("AWAM_SOURCE_PATH_REMAP", "{}")),
        }
    payload["requested_tasks"] = list(dict.fromkeys(payload["requested_tasks"] + args.tasks))
    for existing_row in payload["tasks"]:
        existing_row.setdefault("seed", payload["seed"])
    payload["seed_policy"] = "per_task_explicit"
    completed = {row["task"] for row in payload["tasks"]
                 if row.get("passed") and row.get(
                     "benchmark_task_success", row.get("robotwin_task_success"))}
    if args.benchmark == "bicoord":
        if args.runtime_root is None:
            raise ValueError("--runtime-root is required for --benchmark bicoord")
        from awam.simulation.environments.bicoord import build_bicoord_environment
        from awam.adapters.bicoord.record_bindings import bind_bicoord_task_actors

        def build_task(task, seed, **kwargs):
            return build_bicoord_environment(
                task, seed, runtime_root=args.runtime_root,
                task_config=kwargs.get("task_config", args.task_config))
        actor_binder = bind_bicoord_task_actors
    else:
        from awam.simulation.environments.robotwin import build_wam_environment
        build_task = build_wam_environment
        actor_binder = bind_task_actors
    for task in args.tasks:
        if task in completed:
            print(json.dumps({"task": task, "passed": True, "resumed": True}))
            continue
        payload["tasks"] = [row for row in payload["tasks"] if row["task"] != task]
        wrapper = None
        task_seed = int(seed_map.get(task, args.seed))
        row = {"task": task, "requested_seed": task_seed, "seed": task_seed,
               "steps": [], "passed": False, "unstable_reset_attempts": []}
        try:
            overrides = {"domain_randomization": {"cluttered_table": False}} if task == "lift_pot" else None
            for candidate_seed in range(task_seed, task_seed + 5):
                try:
                    wrapper = build_task(
                        task, candidate_seed, task_config=args.task_config,
                        task_overrides=overrides)
                    row["seed"] = candidate_seed
                    break
                except Exception as reset_error:
                    if type(reset_error).__name__ != "UnStableError":
                        raise
                    row["unstable_reset_attempts"].append(
                        {"seed": candidate_seed, "error": str(reset_error)})
            if wrapper is None:
                raise ValueError("five deterministic reset seeds were unstable")
            prepare_native_task_evaluator(task, wrapper.env)
            records, registry, source_episode = load_task_records(task)
            task_instruction = load_task_instruction(task)
            row["source_episode"] = source_episode
            row["task_instruction"] = task_instruction
            actors = actor_binder(task, wrapper.env)
            for record_index, record in enumerate(records):
                spec = ground_record(record, registry, actors, task)
                spec["primitive_condition"] = spec["condition"]
                spec["condition_scope"] = args.condition_scope
                aligned = (training_aligned_condition(task, record_index, spec)
                           if args.condition_scope == "capability" else None)
                if args.condition_scope == "released":
                    condition = record.get("released_wam_condition")
                    if not condition:
                        raise ValueError("released GT-step record has no canonical WAM instruction")
                    spec["released_condition"] = condition
                    spec["condition"] = condition
                    spec["condition_selection"] = (
                        "released_primitivewam_exact_canonical_gate_v1")
                elif aligned is not None:
                    spec["condition"] = aligned
                    spec["condition_selection"] = "native_v4_training_condition"
                elif use_task_condition(args.condition_scope, task, spec["primitive"]):
                    spec["condition"] = task_instruction
                    spec["condition_selection"] = "official_task_language_for_stack_transport"
                else:
                    spec["condition_selection"] = "grounded_primitive_language"
                result = _run_step(policy, wrapper.env, task, spec, assets,
                                   max_chunks=args.max_chunks, execute_steps=args.execute_steps,
                                   actor_binder=actor_binder)
                row["steps"].append(result)
                if not result["success"] and not args.continue_after_primitive_failure:
                    break
            row["passed"] = len(row["steps"]) == len(records) and all(
                step["success"] for step in row["steps"])
            row["task_success_before_tail"] = bool(wrapper.env.check_success())
            if args.condition_scope == "released":
                # GT Primitive evaluation must not finish a failed rollout
                # by exposing the global task instruction to PrimitiveWAM.
                row["episode_tail"] = {
                    "status": "DISABLED_STEP_ONLY_INPUT_CONTRACT",
                    "success": row["task_success_before_tail"],
                    "chunks": [], "timeline": []}
            else:
                row["episode_tail"] = _run_task_tail(
                    policy, wrapper.env, task, task_instruction, assets,
                    max_chunks=args.max_chunks, execute_steps=args.execute_steps)
            row["benchmark_task_success"] = row["episode_tail"]["success"]
            if args.benchmark == "robotwin":
                row["robotwin_task_success"] = row["benchmark_task_success"]
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        finally:
            if wrapper is not None:
                wrapper.close()
        payload["tasks"].append(row)
        payload["passed"] = set(payload["requested_tasks"]) == set(tasks) and all(
            next((item["passed"] and item.get(
                      "benchmark_task_success", item.get("robotwin_task_success", False))
                  for item in payload["tasks"] if item["task"] == task), False)
            for task in tasks)
        _write_payload(args.output, payload)
        print(json.dumps({"task": task, "passed": row["passed"],
                          "steps": [(step["primitive"], step["success"])
                                    for step in row["steps"]], "error": row.get("error")}))


def _real_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline-run', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--stats', type=Path, default=Path('train_wam/configs/data/normalization_real.json'))
    parser.add_argument('--model-base', type=Path, default=Path('data_public/data_models'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--inference-steps', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--task', action='append', dest='tasks', help='Infer only named tasks from this replay')
    args = parser.parse_args(argv)
    from awam.evaluation.real_inference import run as run_recorded_real
    result = run_recorded_real(**vars(args))
    print(json.dumps({'status':result['status'],'calls':len(result['records'])}))


def _robodojo_cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('train_awam/configs/robodojo/wam_inference.yaml'))
    parser.add_argument('--env-url',required=True)
    parser.add_argument('--task',required=True)
    parser.add_argument('--layout',type=int,default=0)
    parser.add_argument('--condition-index',type=int,default=0)
    parser.add_argument('--steps',type=int,default=28)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.steps < 1 or args.steps % 28:
        parser.error("--steps must be a positive multiple of 28")
    output_root=Path(__file__).resolve().parents[2]/'outputs'
    if output_root.is_symlink() or not args.output.resolve().is_relative_to(output_root) or args.output.resolve()==output_root:
        parser.error('--output must be a new directory beneath the real project-local outputs/')
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='RUNNING',phase='MODEL_IDENTITY',executed_rows=0,actiondit_updates=0)
    def save(): (args.output/'status.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    client = None
    try:
        config=yaml.safe_load(args.config.read_text())
        from awam.adapters.robodojo.catalog import preflight_memory
        preflight_memory(Path(config['memory']),args.task)
        for key,path in [('checkpoint',config['checkpoint']),('stats',config['stats'])]:
            if _file_sha256(Path(path)) != config[key + "_sha256"]:
                raise ValueError(f"{key} identity mismatch")
        deployment=Path(config['deployment_config'])
        from awam.execution.executor import PrimitiveWAMDeployment,load_native_policy
        from awam.adapters.robodojo.catalog import load_memory_conditions
        from awam.simulation.environments.robodojo import RoboDojoEnvironment
        source=load_memory_conditions(Path(config['memory']),args.task)
        if not 0 <= args.condition_index < len(source):
            raise ValueError("Published condition index out of range")
        instruction=source[args.condition_index].condition
        identity=PrimitiveWAMDeployment(checkpoint=Path(config['checkpoint']),dataset_stats=Path(config['stats']),
            model_base=Path(config['model_base']),deployment_config=deployment,device=args.device,
            inference_steps=config['inference_steps'],seed=config['policy_seed'])
        report.update(
            phase="LOAD_WAM",
            instruction=instruction,
            condition_id=source[args.condition_index].released_step_id,
            model=identity.identity(),
            scope="Bounded online Primitive inference; not complete task success validation",
        )
        save()
        policy=load_native_policy(identity)
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'third_party/RPent'))
        from rpent.utils.rpc.http_rpc import HttpRpcClient
        from robots.robodojo.env_client import RoboDojoEnvClient
        rpc=HttpRpcClient(args.env_url)
        metadata=rpc.call('env.get_env_meta')
        if metadata["task"] != args.task or metadata["layout"] != args.layout:
            raise ValueError("Wrong simulator task/layout")
        if metadata.get("num_envs") != 1:
            raise ValueError("Single-scene native RPC required")
        report.update(phase="NATIVE_RESET", environment=metadata)
        save()
        client=RoboDojoEnvClient(rpc,expected_meta=metadata)
        env=RoboDojoEnvironment(client,metadata['max_episode_steps'])
        actions=[]
        chunks=0
        report.update(phase="ONLINE_INFERENCE")
        save()
        while len(actions)<args.steps and not env.stopped():
            observation=env.get_obs()
            chunk=np.asarray(policy._infer_action_chunk(observation,instruction))
            if chunk.shape != (32, 14) or not np.isfinite(chunk).all():
                raise ValueError("Invalid WAM action chunk")
            np.savez_compressed(args.output/f'chunk_{chunks:04d}.npz',commands=chunk)
            chunks+=1
            report['generated_chunks']=chunks
            save()
            for row in chunk[:min(28,args.steps-len(actions))]:
                if env.stopped():
                    break
                env.take_action(row)
                actions.append(row.copy())
            report["executed_rows"] = len(actions)
            save()
        np.savez_compressed(args.output/'actions.npz',commands=np.asarray(actions))
        report.update(
            status="COMPLETE",
            phase="DONE",
            native_status=client.get_status(),
            gripper_diagnostics=env.gripper_diagnostics(),
        )
        save()
    except BaseException:
        report.update(status="ERROR", error=traceback.format_exc())
        save()
        raise
    finally:
        if client is not None:
            client.close()

def main(argv=None):
    return dispatch(__doc__, {
        'simulation': _simulation_cli,
        'robodojo': _robodojo_cli,
        'real': _real_cli,
    }, argv)


if __name__ == '__main__':
    raise SystemExit(main())
