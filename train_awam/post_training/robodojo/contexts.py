"""Released Record admission and task/Primitive collection planning."""

import json
from pathlib import Path

from awam.contracts.common import file_sha256
from train_awam.post_training.run_artifacts import write_json


def context_intents(context, requested):
    """Honor an explicit applicability budget without inventing branch intents."""
    maximum = context.get("max_intents", requested)
    if type(maximum) is not int or maximum < 1:
        raise ValueError("max_intents must be a positive integer")
    return min(requested, maximum)


def resolve_auto_contexts(root, memory, args):
    """Admit intact source Records; verify physical restoration in each rollout."""
    from types import SimpleNamespace
    import yaml
    from awam.adapters.robodojo.catalog import load_memory_conditions
    from awam.planner.primitives import source_primitive_action
    from train_awam.post_training.robodojo.primitive_records import load_record
    from awam.adapters.robodojo.native_bindings import (
        resolve_native_binding,
        measurement_binding,
    )

    specs = json.loads(args.contexts.read_text())
    if not isinstance(specs, list) or not specs:
        raise ValueError("Nonempty source Record contexts required")
    bindings = yaml.safe_load(
        (root / "train_awam/configs/robodojo/native_bindings.yaml").read_text()
    )["tasks"]
    result, rejected, seen, ids, cache = [], [], set(), set(), {}
    for index, spec in enumerate(specs):
        try:
            path = (root / spec["prefix_record"]).resolve()
            record, _ = load_record(path)
            sha = file_sha256(path)
            identifier = spec["context_id"]
            if (
                sha in seen
                or identifier in ids
                or Path(identifier).name != identifier
                or identifier in ("", ".", "..")
            ):
                raise ValueError("Duplicate or invalid Record context")
            if (
                record["identity"]["task"] != spec["task"]
                or record["identity"]["scene_seed"] != spec["layout"]
            ):
                raise ValueError("Record task/layout mismatch")
            task = memory.resolve_task(spec["task"])
            if task not in cache:
                cache[task] = load_memory_conditions(memory.root, task)
            catalog = cache[task]
            condition = next(
                (c for c in catalog if c.condition == record["instruction"]), None
            )
            if condition is None and (
                args.rounds != 1 or args.intents != 1 or args.validation_matrix
            ):
                raise ValueError("Uncatalogued Record instructions support J1/K1 only")
            empty = measurement_binding()
            try:
                binding = resolve_native_binding(
                    record["composition"],
                    bindings.get(task, {}),
                    condition=condition,
                    catalog=catalog,
                )
                reason = None
            except ValueError as error:
                binding, reason = dict(empty), str(error)
            binding["coarse_reward"] = True
            released = condition or SimpleNamespace(
                condition=record["instruction"], released_step_id="record:" + sha
            )
            native_bindings = {record["instruction"]: binding}
            released_conditions = {record["instruction"]: released}
            if args.rounds > 1 or args.intents > 1 or args.validation_matrix:
                for candidate in catalog:
                    if candidate.condition in released_conditions:
                        continue
                    try:
                        candidate_binding = resolve_native_binding(
                            source_primitive_action(
                                candidate.step.left, candidate.step.right
                            ),
                            bindings.get(task, {}),
                            condition=candidate,
                            catalog=catalog,
                        )
                    except ValueError:
                        candidate_binding = dict(empty)
                    candidate_binding["coarse_reward"] = True
                    native_bindings[candidate.condition] = candidate_binding
                    released_conditions[candidate.condition] = candidate
            if len(released_conditions) < context_intents(
                spec, 2 if args.validation_matrix else args.intents
            ):
                raise ValueError("Record has insufficient released distinct intents")
            physics_device = spec["physics_device"]
            if getattr(args, "sim_physics_device", None) not in (None, physics_device):
                raise ValueError(
                    "Physics override differs from the captured Record backend"
                )
            source_binding = spec.get("source_binding", empty)
            if not isinstance(source_binding, dict):
                raise ValueError("Explicit source replay binding required")
            result.append(
                dict(
                    context_id=identifier,
                    environment_id="prefix:" + sha,
                    task=spec["task"],
                    memory_task=task,
                    layout=spec["layout"],
                    bindings=native_bindings,
                    released=released_conditions,
                    **(
                        {"max_intents": spec["max_intents"]}
                        if "max_intents" in spec
                        else {}
                    ),
                    seed_offset=index * 100000,
                    coverage_group=spec["task"]
                    + "|"
                    + ",".join(
                        sorted(
                            {op["primitive"] for op in record["composition"].values()}
                        )
                    ),
                    prefix_record=str(path),
                    prefix_identity=record["identity"],
                    prefix_binding=source_binding,
                    prefix_tolerance=1e-6,
                    physics_device=physics_device,
                    render_profile=spec.get("render_profile", "default"),
                    sim_device=spec.get("sim_device", args.sim_device),
                    rgb_calibration=None,
                    reward_mode="auto",
                    fine_binding_gap=reason,
                )
            )
            seen.add(sha)
            ids.add(identifier)
        except (ValueError, KeyError, OSError) as error:
            rejected.append(dict(context_id=spec.get("context_id"), error=str(error)))
    write_json(args.output / "admission_rejections.json", rejected)
    if not result:
        raise ValueError("No intact source Records available")
    return result


def resolve_collection_contexts(root, memory, args):
    """Admit certified real AWAM prefixes only; no exported-state training path."""
    import yaml
    from awam.adapters.robodojo.catalog import load_memory_conditions
    from awam.planner.primitives import source_primitive_action
    from awam.adapters.robodojo.native_bindings import resolve_native_binding
    from train_awam.post_training.robodojo.primitive_records import (
        load_record,
        verify_certificate,
        _compare,
    )
    from train_awam.post_training.robodojo.prefix_environment import NativePrefixFactory

    if args.contexts is None:
        raise ValueError("Certified Primitive Record contexts required")
    if getattr(args, "reward_mode", "fine") == "auto":
        return resolve_auto_contexts(root, memory, args)
    specs = json.loads(args.contexts.read_text())
    if not isinstance(specs, list) or not specs:
        raise ValueError("Nonempty context list required")
    bindings = yaml.safe_load(
        (root / "train_awam/configs/robodojo/native_bindings.yaml").read_text()
    )["tasks"]
    result = []
    ids = set()
    records = set()
    cache = {}
    for index, spec in enumerate(specs):
        identifier = spec["context_id"]
        if (
            not isinstance(identifier, str)
            or not identifier
            or Path(identifier).name != identifier
            or identifier in (".", "..")
            or identifier in ids
        ):
            raise ValueError("Invalid or duplicate context identity")
        ids.add(identifier)
        if not spec.get("prefix_record"):
            raise ValueError("Certified Primitive Record required for every context")
        path = (root / spec["prefix_record"]).resolve()
        prefix, _ = load_record(path)
        certificate = json.loads(
            (
                root / spec.get("certificate", path.parent / "certificate.json")
            ).read_text()
        )
        physics_device = args.sim_physics_device or certificate.get("physics_device")
        if physics_device not in ("cpu", "cuda"):
            raise ValueError("Certificate must declare its validated physics backend")
        factory = NativePrefixFactory(
            root,
            args.output / "prefix_preflight" / identifier,
            task=spec["task"],
            layout=spec["layout"],
            binding=certificate["source_binding"],
            device=spec.get("sim_device", args.sim_device),
            physics_device=physics_device,
            timeout=args.environment_timeout,
            render_profile=certificate["render_profile"],
            observer_bindings=certificate.get("observer_bindings", ()),
            source_simulator_identity_sha256=prefix["identity"][
                "simulator_identity_sha256"
            ],
        )
        certificate = verify_certificate(path, factory)
        if certificate.get("rgb_calibration"):
            calibration = json.loads(
                (root / certificate["rgb_calibration"]).read_text()
            )
            _compare(
                prefix["boundary_state"],
                calibration["static_state"],
                certificate["tolerance"],
            )
        if (
            prefix["identity"]["task"] != spec["task"]
            or prefix["identity"]["scene_seed"] != spec["layout"]
        ):
            raise ValueError("Prefix task/layout mismatch")
        record_id = file_sha256(path)
        if record_id in records:
            raise ValueError("Duplicate reconstruction context")
        records.add(record_id)
        task = memory.resolve_task(spec["task"])
        if task not in cache:
            cache[task] = load_memory_conditions(memory.root, task)
        requested = spec.get("condition_ids")
        if requested is not None and (
            not isinstance(requested, list)
            or not requested
            or len(set(requested)) != len(requested)
        ):
            raise ValueError("Explicit unique condition IDs required")
        released = {}
        native_bindings = {}
        found = set()
        for c in cache[task]:
            if requested is not None and c.released_step_id not in requested:
                continue
            action = source_primitive_action(c.step.left, c.step.right)
            try:
                binding = resolve_native_binding(
                    action, bindings.get(task, {}), condition=c, catalog=cache[task]
                )
            except ValueError:
                if requested is not None:
                    raise
                continue
            released[c.condition] = c
            native_bindings[c.condition] = binding
            found.add(c.released_step_id)
        if requested is not None and found != set(requested):
            raise ValueError("Requested condition absent from released Memory")
        if sorted(
            native_bindings.values(), key=lambda b: json.dumps(b, sort_keys=True)
        ) != list(factory.observer_bindings):
            raise ValueError(
                "Sampling observer configuration differs from the certified RGB/physical configuration"
            )
        required_intents = context_intents(
            spec, 2 if args.validation_matrix else args.intents
        )
        if len(released) < required_intents:
            raise ValueError(
                f"{task}: need {required_intents} supported distinct intents before training"
            )
        compositions = {
            tuple(
                sorted(
                    operation["primitive"]
                    for operation in binding["operations"].values()
                )
            )
            for binding in native_bindings.values()
        }
        # A mixed-intent catalog cannot promise the Primitive actually sampled.
        # Only homogeneous requested compositions can substitute for one another.
        coverage_group = (
            spec["task"] + "|" + ",".join(next(iter(compositions)))
            if len(compositions) == 1
            else identifier
        )
        result.append(
            dict(
                context_id=identifier,
                environment_id="prefix:" + record_id,
                task=spec["task"],
                memory_task=task,
                layout=spec["layout"],
                bindings=native_bindings,
                released=released,
                seed_offset=index * 100000,
                coverage_group=coverage_group,
                prefix_record=str(path),
                prefix_identity=prefix["identity"],
                prefix_binding=certificate["source_binding"],
                prefix_tolerance=certificate["tolerance"],
                render_profile=certificate["render_profile"],
                physics_device=physics_device,
                sim_device=spec.get("sim_device", args.sim_device),
                rgb_calibration=certificate.get("rgb_calibration"),
                **(
                    {"max_intents": spec["max_intents"]}
                    if "max_intents" in spec
                    else {}
                ),
            )
        )
    return result


def inventory_collection(root, out, checkpoint):
    """Enumerate the entire official scope; static coverage never certifies labels."""
    from collections import Counter
    import yaml
    from awam.adapters.robodojo.catalog import load_memory_conditions
    from awam.memory.layered import LayeredPlannerMemory
    from awam.planner.primitives import source_primitive_action
    from awam.adapters.robodojo.native_bindings import resolve_native_binding
    from awam.adapters.robodojo.primitive_outcomes import (
        MOTION_PRIMITIVES,
        PLACEMENT_PRIMITIVES,
        SCHEDULED_PRIMITIVES,
        TOOL_PRIMITIVES,
    )
    from awam.adapters.robodojo.primitive_outcomes import COMPLETION_FACTS

    memory_root = root / "train_awam/data/prior_memory_robodojo"
    memory = LayeredPlannerMemory(memory_root, benchmark="robodojo")
    memory.verify_integrity()
    official = root / "outputs/robodojo_official/source"
    task_dir = official / "task/RoboDojo/tasks"
    tasks = sorted(p.stem for p in task_dir.glob("*.py") if not p.name.startswith("_"))
    if not tasks:
        raise ValueError("No pinned official task inventory")
    binding_path = root / "train_awam/configs/robodojo/native_bindings.yaml"
    bindings = yaml.safe_load(binding_path.read_text())["tasks"]
    cache = {}
    rows = []
    counts = Counter()
    implemented_counts = Counter()
    for task in tasks:
        base = memory.resolve_task(task)
        if base not in cache:
            cache[base] = load_memory_conditions(memory_root, base)
        task_rows = []
        for condition in cache[base]:
            action = source_primitive_action(condition.step.left, condition.step.right)
            primitives = sorted({lane["primitive"] for lane in action.values()})
            counts.update(primitives)
            aliases = bindings.get(base, {}).get("aliases", {})
            objects = {
                side: aliases.get(lane.get("object"), [])
                for side, lane in action.items()
            }
            blockers = []
            try:
                resolve_native_binding(
                    action,
                    bindings.get(base, {}),
                    condition=condition,
                    catalog=cache[base],
                )
                implemented = True
                implemented_counts.update(primitives)
            except ValueError as error:
                implemented = False
                blockers.append(str(error))
            supported = {
                "Grasp",
                "Handover",
                *MOTION_PRIMITIVES,
                *PLACEMENT_PRIMITIVES,
                *SCHEDULED_PRIMITIVES,
                *TOOL_PRIMITIVES,
            } | set(bindings.get(base, {}).get("joint_goals", {}))
            blockers.append("current_source_native_collection_not_validated")
            task_rows.append(
                {
                    "condition_id": condition.released_step_id,
                    "instruction": condition.condition,
                    "action": action,
                    "primitives": primitives,
                    "native_object_candidates": objects,
                    "provenance_splits": sorted(
                        {p["split"] for p in condition.source_provenance}
                    ),
                    "native_reader_primitives": sorted(supported),
                    "collector_implemented": implemented,
                    "required_completion_facts": {
                        name: list(COMPLETION_FACTS[name]) for name in primitives
                    },
                    "native_collection_verified": False,
                    "blockers": blockers,
                }
            )
        rows.append(
            {
                "task": task,
                "memory_task": base,
                "conditions": task_rows,
                "status": "PENDING_NATIVE_COLLECTION",
            }
        )
        write_json(
            out / "coverage_progress.json",
            {"tasks_enumerated": len(rows), "tasks_total": len(tasks)},
        )
    report = {
        "schema": "awam-stage2-collection-coverage/v1",
        "status": "INCOMPLETE_NATIVE_VALIDATION",
        "checkpoint": str(checkpoint.relative_to(root)),
        "checkpoint_sha256": file_sha256(checkpoint),
        "memory_manifest_sha256": file_sha256(memory_root / "release_manifest.json"),
        "official_manifest_sha256": file_sha256(
            official / "official_source_manifest.json"
        ),
        "bindings_sha256": file_sha256(binding_path),
        "tasks_total": len(tasks),
        "memory_tasks": len(cache),
        "conditions_total": sum(len(t["conditions"]) for t in rows),
        "primitive_condition_counts": dict(sorted(counts.items())),
        "implemented_condition_counts": dict(sorted(implemented_counts.items())),
        "implementation_scope": {
            "source_preparation": "train_awam.cli.robodojo.prepare_primitive_records",
            "native_measurements": "awam.adapters.robodojo.physical_evidence",
            "geometric_goals": "awam.adapters.robodojo.native_goals",
            "outcome_labels": "awam.adapters.robodojo.primitive_outcomes",
            "prefix_certification": "train_awam.post_training.robodojo.primitive_records",
            "parallel_collection": "train_awam.post_training.collectors",
            "synchronous_update": "train_awam.post_training.fpo_plus_plus",
            "joint_training": "train_awam.cli.robodojo.train_fpo_plus_plus",
        },
        "native_tasks_verified": 0,
        "optimizer_steps": 0,
        "tasks": rows,
    }
    write_json(out / "collection_coverage.json", report)
    lines = [
        "# Stage2 collection coverage",
        "",
        "Static inventory only. No native rollout or physical label is certified by this report.",
        "",
        "| Task | Memory | Conditions | Implemented reader conditions | Native verified |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {t['task']} | {t['memory_task']} | {len(t['conditions'])} | "
        f"{sum(c['collector_implemented'] for c in t['conditions'])} | 0 |"
        for t in rows
    )
    (out / "collection_coverage.md").write_text("\n".join(lines) + "\n")
    return report


def resolve_source_plan(rows, memory):
    """Validate world selection; RPent alone chooses the operation sequence."""
    from awam.adapters.robodojo.native_bindings import measurement_binding

    rows = rows if isinstance(rows, list) else json.loads(Path(rows).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Nonempty source plan required")
    result, seen = [], set()
    for row in rows:
        required = {"source_id", "task", "layout", "physics_device"}
        if not isinstance(row, dict) or not required <= set(row):
            raise ValueError(
                "Source plan requires source_id, task, layout and physics_device"
            )
        if row.get("prefix_steps") or row.get("condition_id") is not None:
            raise ValueError(
                "RPent selects its operations; omit prefix_steps and condition_id"
            )
        if set(row) - required - {"prefix_steps", "condition_id"}:
            raise ValueError("Unknown source plan field")
        identifier = row["source_id"]
        if (
            not isinstance(identifier, str)
            or not identifier
            or Path(identifier).name != identifier
            or identifier in (".", "..")
            or identifier in seen
        ):
            raise ValueError("Unique simple source_id required")
        if (
            type(row["layout"]) is not int
            or row["layout"] < 0
            or row["physics_device"] not in ("cpu", "cuda")
        ):
            raise ValueError("Explicit native layout and physics backend required")
        memory.resolve_task(row["task"])
        seen.add(identifier)
        result.append(
            {**{key: row[key] for key in required}, "binding": measurement_binding()}
        )
    return result


def task_collection_plan(root, *, layout=0, physics_device="cuda"):
    """Record every official world independently of private reward bindings."""
    import yaml

    tasks = sorted(
        p.stem
        for p in (root / "outputs/robodojo_official/source/task/RoboDojo/tasks").glob(
            "*.py"
        )
        if not p.name.startswith("_")
    )
    if not tasks:
        raise ValueError("Pinned official task inventory unavailable")
    rows = []
    for task in tasks:
        config = yaml.safe_load(
            (root / f"third_party/RoboDojo/task/RoboDojo/config/{task}.yml").read_text()
        )
        # Upstream skips these object types under CUDA physics.
        backend = (
            "cpu" if config.get("Fluid") or config.get("Garment") else physics_device
        )
        rows.append(
            dict(
                source_id=task,
                task=task,
                layout=layout,
                condition_id=None,
                physics_device=backend,
            )
        )
    return rows
