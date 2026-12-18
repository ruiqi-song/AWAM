"""Private task bindings shared by preparation, inventory and native training.

These declarations ground released roles without entering model inputs. A
resolved binding is not a native label or a collection certificate.
"""

from copy import deepcopy
from numbers import Integral
import numpy as np
import itertools
from awam.adapters.robodojo.primitive_outcomes import (
    MOTION_PRIMITIVES,
    PLACEMENT_PRIMITIVES,
    SCHEDULED_PRIMITIVES,
    TOOL_PRIMITIVES,
)


def native_goal_spec(task_spec, operation):
    """Ground effects by their public role; a Strike's object is not its tool."""
    if operation["primitive"] == "Strike":
        return task_spec.get("object_parts", {}).get(operation.get("object"), {})
    entry = task_spec.get("references", {}).get(operation.get("reference"), {})
    return {**entry, **entry.get("object_goals", {}).get(operation.get("object"), {})}


def native_role_binding(composition, spec):
    """Validate physical role/goal declarations without importing the Planner."""
    from awam.adapters.robodojo.native_goals import validate_goal

    if (
        not composition
        or not set(composition) <= {"left", "right", "dual_arm"}
        or ("dual_arm" in composition and len(composition) != 1)
    ):
        raise ValueError(
            "Explicit independent or cooperative native operations required"
        )
    cooperative = "dual_arm" in composition
    operations = (
        {side: dict(composition["dual_arm"]) for side in ("left", "right")}
        if cooperative
        else composition
    )
    eligible = {}
    for side, operation in operations.items():
        primitive = operation["primitive"]
        source = (
            operation.get("tool") if primitive == "Strike" else operation.get("object")
        )
        labels = spec.get("aliases", {}).get(source, [])
        if not labels or len(set(labels)) != len(labels):
            raise ValueError(
                "Explicit native object binding required: "
                + str(operation.get("object"))
            )
        if (
            primitive in ("Close", "Press", "operate_device", "Push")
            and len(labels) != 1
            and not spec.get("role_selectors", {}).get(source)
        ):
            raise ValueError("Unique measured operation target required")
        if primitive in ("Close", "Press", "operate_device"):
            if primitive not in spec.get("joint_goals", {}):
                raise ValueError("Native joint goal unavailable: " + primitive)
        elif (
            primitive
            in MOTION_PRIMITIVES
            | PLACEMENT_PRIMITIVES
            | SCHEDULED_PRIMITIVES
            | TOOL_PRIMITIVES
        ):
            goal = native_goal_spec(spec, operation)
            if not goal.get("label") or "goal" not in goal:
                raise ValueError(
                    "Instruction-bound native geometry unavailable: "
                    + str(operation.get("reference"))
                )
            validate_goal(goal["goal"])
            for variants in (
                goal.get("model_overrides", {}),
                goal.get("object_overrides", {}),
            ):
                for variant in variants.values():
                    if "goal" in variant:
                        validate_goal(variant["goal"])
            if "engagement_goal" in goal:
                validate_goal(goal["engagement_goal"])
            if (
                primitive == "place_precise"
                and goal.get("precision_in_goal") is not True
                and not (
                    spec.get("measurement_policy") == "coarse_effect"
                    and goal.get("coarse_placement") is True
                )
            ):
                raise ValueError("Precise placement geometry is not calibrated")
            if primitive == "Twist":
                axis = np.asarray(goal.get("reference_axis"), dtype=float)
                if (
                    axis.shape != (3,)
                    or not np.isfinite(axis).all()
                    or np.linalg.norm(axis) < 1e-8
                    or operation.get("direction")
                    not in ("clockwise", "counterclockwise")
                ):
                    raise ValueError(
                        "Explicit measured reference axis and Twist direction required"
                    )
        elif primitive == "Handover":
            if not cooperative or {
                operation.get("giver_arm"),
                operation.get("receiver_arm"),
            } != {"left", "right"}:
                raise ValueError(
                    "Handover requires one dual_arm operation with distinct roles"
                )
        elif primitive != "Grasp":
            raise ValueError("Native operation reader unavailable: " + primitive)
        eligible[side] = list(labels)
    if cooperative:
        assignments = {side: labels[0] for side, labels in eligible.items()}
    else:

        def independent(values):
            for (side, label), (other, other_label) in itertools.combinations(
                zip(eligible, values), 2
            ):
                if label != other_label:
                    continue
                parts = spec.get("object_parts", {})
                first = parts.get(operations[side].get("object"), {})
                second = parts.get(operations[other].get("object"), {})
                a, b = first.get("deformable_tags", []), second.get(
                    "deformable_tags", []
                )
                if not (
                    first.get("label") == second.get("label") == label
                    and a
                    and b
                    and not set(a).intersection(b)
                ):
                    return False
            return True

        choices = [
            values
            for values in itertools.product(*eligible.values())
            if independent(values)
        ]
        if not choices:
            raise ValueError(
                "Independent operations require distinct eligible physical instances"
            )
        assignments = dict(zip(eligible, choices[0]))
    binding = dict(
        assignments=assignments,
        eligible_labels=eligible,
        operations=operations,
        composition=composition,
    )
    return binding


def resolve_native_binding(composition, spec, *, condition=None, catalog=()):
    """Ground native roles and calibrate released Pour/Twist call limits."""
    binding = native_role_binding(composition, spec)
    operations = binding["operations"]
    if any(op["primitive"] in SCHEDULED_PRIMITIVES for op in operations.values()):
        from awam.execution.primitive_budget import PrimitiveCallBudget
        from awam.planner.primitives import source_primitive_action

        if (
            condition is None
            or not catalog
            or source_primitive_action(condition.step.left, condition.step.right)
            != composition
        ):
            raise ValueError(
                "Released condition and catalog required for the unchanged execution schedule"
            )
        budget = PrimitiveCallBudget(catalog)
        limits = {
            side: budget.limit_for(condition, side)
            for side, op in operations.items()
            if op["primitive"] in SCHEDULED_PRIMITIVES
        }
        if any(type(value) is not int or value < 1 for value in limits.values()):
            raise ValueError("Released per-lane execution schedule unavailable")
        binding.update(condition_id=condition.released_step_id, call_limits=limits)
    return binding


def measurement_binding(*, coarse_reward=False):
    """A recording/fallback world with no invented operation or object binding."""
    return dict(
        assignments={},
        eligible_labels={},
        operations={},
        composition={},
        measurement_only=True,
        coarse_reward=coarse_reward,
    )


def native_group_labels(layout, prefixes):
    """Resolve declared task groups across native and randomized layouts."""
    if (
        not isinstance(prefixes, list)
        or not prefixes
        or any(not isinstance(prefix, str) or not prefix for prefix in prefixes)
    ):
        raise ValueError("Explicit nonempty native group prefixes required")
    return list(
        dict.fromkeys(
            label
            for prefix in prefixes
            for label in layout.get_labels_by_prefix(0, prefix)
        )
    )


class NativeSceneBindings:
    def __init__(self, controller):
        self.controller = controller
        self.layout = controller.env.scene_manager.layout_manager
        self.initial_positions = {}
        self.initial_poses = {}
        self.caught = set()
        self.caught_history_complete = True
        self.placed = set()
        self.capture_new_positions()

    def capture_new_positions(self):
        for label in self.layout.get_labels_by_prefix(0, ""):
            if label in self.initial_positions:
                continue
            try:
                pose = self.pose(label)
                self.initial_poses[label] = pose.copy()
                self.initial_positions[label] = pose[:3].copy()
            except ValueError:
                # Particle identities remain available; rigid pose is not invented.
                pass

    def pose(self, label):
        from awam.adapters.robodojo.native_goals import MeasuredLayout

        layout = MeasuredLayout(self.layout, self.controller.native_body_registry)
        position, quaternion = layout.get_instance_pose(0, label=label)
        return np.r_[position, quaternion]

    def position(self, label):
        return self.pose(label)[:3]

    def metadata(self, label):
        value = self.layout.get_instance_metadata(0, label=label)
        if not isinstance(value, dict):
            raise ValueError("Native identity metadata unavailable: " + label)
        return value

    def select(self, candidates, selector=None, *, object_label=None):
        present = set(self.layout.get_labels_by_prefix(0, ""))
        labels = [
            label for label in candidates if label in present and label != object_label
        ]
        if not selector:
            return labels
        allowed = {
            "category",
            "model_id",
            "model_modulo",
            "model_value",
            "rank",
            "axis",
            "initial",
            "descending",
            "exclude_caught",
            "task_attribute",
            "indices",
            "placed_only",
            "axes",
            "initial_near",
            "threshold",
            "unoccupied_by",
            "region",
        }
        if set(selector) - allowed:
            raise ValueError(
                "Unknown native role selector: " + str(set(selector) - allowed)
            )
        if selector.get("placed_only"):
            labels = [label for label in labels if label in self.placed]
        if selector.get("exclude_caught"):
            if not self.caught_history_complete:
                raise ValueError("Uncaught-object binding requires reconstructed retention history")
            labels = [label for label in labels if label not in self.caught]
        if "region" in selector:
            region = selector["region"]
            minimum, maximum = np.asarray(region["minimum"], float), np.asarray(
                region["maximum"], float
            )
            if (
                minimum.shape != (3,)
                or maximum.shape != (3,)
                or not np.isfinite([minimum, maximum]).all()
                or (minimum > maximum).any()
            ):
                raise ValueError("Finite measured reference region required")
            origin = (
                self.table_frame() if region.get("frame") == "table" else np.zeros(3)
            )
            if region.get("frame") not in ("table", "world"):
                raise ValueError("Explicit native reference region frame required")
            labels = [
                label
                for label in labels
                if np.all(self.position(label) - origin >= minimum)
                and np.all(self.position(label) - origin <= maximum)
            ]
        for key, field in [("category", "model_name"), ("model_id", "model_id")]:
            if key in selector:
                values = (
                    selector[key]
                    if isinstance(selector[key], list)
                    else [selector[key]]
                )
                for label in labels:
                    identity = self.metadata(label).get(field)
                    if (field == "model_id" and not isinstance(identity, Integral)) or (
                        field == "model_name"
                        and (not isinstance(identity, str) or not identity)
                    ):
                        raise ValueError("Native identity field unavailable: " + field)
                labels = [
                    label
                    for label in labels
                    if self.metadata(label).get(field) in values
                ]
        if "model_modulo" in selector:
            modulo = selector["model_modulo"]
            value = selector["model_value"]
            if type(modulo) is not int or modulo < 1 or type(value) is not int:
                raise ValueError("Explicit positive identity modulo and value required")
            if any(
                not isinstance(self.metadata(label).get("model_id"), Integral)
                for label in labels
            ):
                raise ValueError("Native numeric identity unavailable")
            labels = [
                label
                for label in labels
                if isinstance(self.metadata(label).get("model_id"), Integral)
                and self.metadata(label)["model_id"] % modulo == value
            ]
        if "task_attribute" in selector:
            # Read a declared semantic identity, never call a task method or scorer.
            name = selector["task_attribute"]
            if not isinstance(name, str) or name.startswith("_"):
                raise ValueError("Explicit public task identity attribute required")
            value = getattr(self.controller.env, name, None)
            for index in selector.get("indices", []):
                value = value[index]
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, (list, tuple)) or any(
                not isinstance(x, str) for x in value
            ):
                raise ValueError(
                    "Native semantic identity attribute unavailable: " + name
                )
            labels = [label for label in labels if label in value]
        if "initial_near" in selector:
            reference = (
                object_label
                if selector["initial_near"] == "$object"
                else selector["initial_near"]
            )
            threshold = selector.get("threshold")
            if (
                type(threshold) not in (int, float)
                or not np.isfinite(threshold)
                or threshold <= 0
            ):
                raise ValueError("Positive measured initial spatial threshold required")
            origin = self.initial_positions[reference]
            axes = selector.get("axes", [0, 1])
            if not axes or any(
                type(axis) is not int or axis not in (0, 1, 2) for axis in axes
            ):
                raise ValueError("Explicit measured coordinate axes required")
            labels = [
                label
                for label in labels
                if label in self.initial_positions
                and np.linalg.norm(self.initial_positions[label][axes] - origin[axes])
                <= threshold
            ]
        if "unoccupied_by" in selector:
            threshold = selector.get("threshold")
            if not np.isfinite(threshold) or threshold <= 0:
                raise ValueError("Positive native vacancy distance required")
            occupied = [
                label for label in selector["unoccupied_by"] if label in present
            ]
            if any(label not in self.initial_positions for label in occupied):
                raise ValueError(
                    "Vacancy cannot be proved without measured initial positions"
                )
            labels = [
                label
                for label in labels
                if all(
                    np.linalg.norm(
                        self.initial_positions[label][:2]
                        - self.initial_positions[other][:2]
                    )
                    > threshold
                    for other in occupied
                )
            ]
        if "rank" in selector:
            rank = selector["rank"]
            axis = selector.get("axis", "x")
            if (
                type(rank) is not int
                or rank < 0
                or axis not in ("x", "y", "z", "model_id")
            ):
                raise ValueError("Explicit ordered native role required")

            def coordinate(label):
                if axis == "model_id":
                    result = self.metadata(label).get("model_id")
                    if not isinstance(result, Integral):
                        raise ValueError("Missing native model identity")
                    return result
                pose = (
                    self.initial_positions.get(label)
                    if selector.get("initial", True)
                    else self.position(label)
                )
                if pose is None:
                    raise ValueError("Missing initial measured pose: " + label)
                return float(pose["xyz".index(axis)])

            ordered = sorted(
                ((coordinate(label), label) for label in labels),
                reverse=selector.get("descending", False),
            )
            if rank >= len(ordered):
                return []
            if any(
                i != rank and abs(v[0] - ordered[rank][0]) <= 1e-6
                for i, v in enumerate(ordered)
            ):
                raise ValueError("Ambiguous native rank; do not choose by label order")
            labels = [ordered[rank][1]]
        return labels

    def goal_spec(self, spec, *, object_label):
        result = deepcopy(spec)
        if result.get("label") == "$object":
            result["label"] = object_label
        overrides = result.get("model_overrides", {})
        if overrides:
            model = self.metadata(object_label).get("model_id")
            result.update(deepcopy(overrides.get(model, {})))
        object_overrides = result.get("object_overrides", {})
        if object_overrides:
            if object_label not in object_overrides:
                raise ValueError(
                    "Native object-specific goal is not declared: " + object_label
                )
            result.update(deepcopy(object_overrides[object_label]))
        contents = result.get("contents_by_object", {}).get(object_label)

        def replace_contents(value):
            if isinstance(value, str) and value == "$contents":
                if not contents:
                    raise ValueError("Explicit native contents identity required")
                return contents
            if isinstance(value, dict):
                return {k: replace_contents(v) for k, v in value.items()}
            if isinstance(value, list):
                return [replace_contents(v) for v in value]
            return value

        result = replace_contents(result)
        if result.get("optional_reference") and result.get(
            "label"
        ) not in self.layout.get_labels_by_prefix(0, ""):
            result["applicable"] = False
            return result
        if "selector" in result:
            labels = self.select(
                result.get("candidates", []),
                result["selector"],
                object_label=object_label,
            )
            if len(labels) != 1:
                raise ValueError(
                    "Native goal requires one measured reference; found " + str(labels)
                )
            result["label"] = labels[0]
        if result.get("allow_table_support"):
            result["support_label"] = None
            roots = ["/World/envs/env_0/Table"]
            reference = result.get("label")
            if reference and reference != object_label:
                name = self.layout.get_instance_name(0, reference)
                obj = self.layout.get_scene_object(0, name)
                if obj is not None:
                    roots.append(str(obj.prim_path))
            result["support_roots"] = roots
        if result.get("support_candidates"):
            roots = list(result.get("support_roots", []))
            candidates = result["support_candidates"]
            if result.get("stack_reference"):
                candidates = self.select(
                    candidates,
                    {
                        "region": dict(
                            frame="table",
                            minimum=[-0.1, -0.25, 0],
                            maximum=[0.1, 0.1, 0.65],
                        )
                    },
                    object_label=object_label,
                )
                # An existing stack needs actual upward support from a peer.
                # Table support is the coarse first-placement fallback only.
                if candidates:
                    roots = []
            present = set(self.layout.get_labels_by_prefix(0, ""))
            for label in candidates:
                if label == object_label or label not in present:
                    continue
                obj = self.layout.get_scene_object(
                    0, self.layout.get_instance_name(0, label)
                )
                roots.append(str(obj.prim_path))
            result["support_roots"] = list(dict.fromkeys(roots))
        return result

    def table_frame(self):
        """Read the fixed tabletop frame from the official layout geometry.

        Table coordinates in table_info are native environment-relative values;
        unlike a moving object, this fixed frame has no runtime authored-pose
        fallback. No official method or reward/parser state is modified.
        """
        info = self.layout.table_info[0]
        position = np.asarray(info["pos"], dtype=float).copy()
        height = float(info["height"])
        if (
            position.shape != (3,)
            or not np.isfinite(position).all()
            or not np.isfinite(height)
        ):
            raise ValueError("Invalid native fixed tabletop metadata")
        position[2] = height
        return position
