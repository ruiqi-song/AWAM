"""Read-only official geometric predicates over measured native body poses.

The evaluator keeps its own parser and history. It never calls task scoring,
changes official reward state, or uses authored transforms for moving bodies.
Only reviewed, non-mutating predicates are available to private RL bindings.
"""

from copy import deepcopy
import inspect

import numpy as np
from scipy.spatial.transform import Rotation

from awam.adapters.robodojo.native_body_registry import pose_matrix


PREDICATES = frozenset(
    {
        "is_A_in_B",
        "is_in_line",
        "is_A_xy_close_to_B_support_point",
        "is_A_covered_by_any_of_B",
        "is_A_on_B_left",
        "is_A_z_lower_than_B_bbox_zmax",
        "is_A_functional_point_close_to_B_functional_point",
        "is_A_functional_point_higher_than_z",
        "is_A_fluid_in_B",
        "is_garment_pointA_close_to_pointB_by_x_range",
        "is_garment_pointA_close_to_pointB_by_y_range",
        "is_garment_line_intersection_angle_less_than_threshold",
        "measured_pose_region",
        "measured_initial_pose",
        "measured_minimum_separation",
        "measured_table_edge",
        "measured_approach",
        "measured_row_extreme",
        "measured_group_relation",
        "is_pointA_close_to_pointB",
        "is_A_bbox_cover_rect_region",
        "is_A_functional_point_in_B_bbox",
        "is_A_cover_B",
        "is_stacked",
        "is_A_bbox_in_B_bbox",
        "is_A_depth_in_B",
        "is_axis_up",
        "is_axis_aligned",
        "is_qpos_close",
        "is_AB_xy_distance_within_threshold",
        "is_A_up_B",
        "is_pointA_in_B_functional_bbox",
        "is_A_point_above_B_point_by_z_range",
        "is_functional_point_lower_than_root_point",
        "is_A_in_B_support_circle",
        "is_all_A_in_B_support_circle",
        "is_all_pointA_in_B_functional_bbox",
    }
)


class MeasuredLayout:
    """Adapt private predicate reads without modifying the native layout manager."""

    def __init__(self, layout, registry):
        self.layout = layout
        self.registry = registry

    def __getattr__(self, name):
        return getattr(self.layout, name)

    def get_instance_name(self, env_idx, label):
        name = self.layout.get_instance_name(env_idx, label)
        if name is None:
            raise ValueError("Native predicate label unavailable: " + str(label))
        return name

    def get_scene_object(self, env_idx, inst_name):
        obj = self.layout.get_scene_object(env_idx, inst_name)
        if obj is None:
            raise ValueError("Native predicate object unavailable: " + str(inst_name))
        if self.layout.instance_type_by_env[env_idx].get(inst_name) == "garment":
            return MeasuredGarment(obj)
        return obj

    def get_instance_bbox_vertices(self, inst_name, env_idx):
        value = self.layout.get_instance_bbox_vertices(inst_name, env_idx)
        vertices = np.asarray(value, dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) < 4
            or not np.isfinite(vertices).all()
        ):
            raise ValueError(
                "Native predicate bounding geometry unavailable: " + str(inst_name)
            )
        return vertices

    def get_instance_pose(self, env_idx, label=None, inst_name=None, relative=True):
        if env_idx != 0:
            raise ValueError("One native training world required")
        name = inst_name or self.layout.get_instance_name(env_idx, label)
        obj = self.layout.get_scene_object(env_idx, name)
        if obj is None:
            raise ValueError(
                "Native predicate object unavailable: " + str(label or name)
            )
        kind = self.layout.instance_type_by_env[env_idx].get(name)
        if kind == "geometry":
            # Fixed geometry has no PhysX rigid body. This is an explicitly
            # static frame, never a fallback for missing moving-body readback.
            pose = obj.get_state(is_relative=False)["root_pose"]
            if hasattr(pose, "detach"):
                pose = pose.detach().cpu().numpy()
            pose = np.asarray(pose, dtype=float)
        elif kind in ("rigid", "articulation"):
            pose = np.asarray(self.registry.object_pose(obj), dtype=float)
        else:
            raise ValueError("Native geometry predicate cannot certify " + str(kind))
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Finite measured predicate pose required")
        position = pose[:3].copy()
        if relative:
            origin = self.layout.scene_manager.env_origins[env_idx]
            if hasattr(origin, "detach"):
                origin = origin.detach().cpu().numpy()
            position -= np.asarray(origin)
        return position, pose[3:].copy()

    def get_functional_points(
        self, tag, type, config=None, ret="list", obj_name=None, env_idx=None
    ):
        if ret not in ("list", "matrix") or env_idx != 0:
            raise ValueError("Explicit native functional frame representation required")
        item = (config or {}).get(type, {}).get("functional", {}).get(tag)
        if not item or not item.get("frame"):
            raise ValueError("Native functional geometry unavailable: " + str(tag))
        return self.world_frames(item, item["frame"], obj_name, env_idx, ret)

    def get_support_points(
        self, tag, type, config=None, ret="list", obj_name=None, env_idx=None, **kwargs
    ):
        item = (config or {}).get(type, {}).get("support", {}).get(tag)
        if not item or not item.get("center"):
            raise ValueError("Native support geometry unavailable: " + str(tag))
        radius = np.asarray(item.get("radius"), dtype=float)
        if (
            radius.shape != (len(item["center"]),)
            or not np.isfinite(radius).all()
            or (radius <= 0).any()
        ):
            raise ValueError("Finite positive native support radii required")
        return (
            self.world_frames(item, item["center"], obj_name, env_idx, ret),
            radius.tolist(),
        )

    def world_frames(self, item, frames, obj_name, env_idx, ret):
        if ret not in ("list", "matrix") or env_idx != 0:
            raise ValueError("Explicit native frame representation required")
        if item.get("base_link"):
            obj = self.layout.get_scene_object(env_idx, obj_name)
            root = str(obj.prim_path)
            articulation = getattr(obj, "_articulation_view", None)
            owned = (
                {str(path) for path in articulation._physics_view.link_paths[0]}
                if articulation is not None
                else {
                    path
                    for path in self.registry.indices
                    if path == root or path.startswith(root + "/")
                }
            )
            candidates = [
                path
                for path in self.registry.indices
                if path in owned and path.rsplit("/", 1)[-1] == item["base_link"]
            ]
            if len(candidates) != 1:
                raise ValueError(
                    "Unique measured functional link required: " + item["base_link"]
                )
            actor = pose_matrix(self.registry.pose(candidates[0]))
            origin = self.layout.scene_manager.env_origins[env_idx]
            if hasattr(origin, "detach"):
                origin = origin.detach().cpu().numpy()
            actor[:3, 3] -= np.asarray(origin)
        else:
            position, quaternion = self.get_instance_pose(env_idx, inst_name=obj_name)
            actor = pose_matrix(np.r_[position, quaternion])
        result = []
        for local in frames:
            matrix = actor @ pose_matrix(local)
            if ret == "matrix":
                result.append(matrix)
            else:
                xyzw = Rotation.from_matrix(matrix[:3, :3]).as_quat()
                result.append(np.r_[matrix[:3, 3], xyzw[[3, 0, 1, 2]]].tolist())
        return result


class MeasuredGarment:
    """Cloth vertices from the active PhysX view, in the task's fixed frame.

    Cloth has no rigid orientation. The native garment predicates use its
    initial reference axes; only vertices, never those axes, describe motion.
    """

    def __init__(self, obj):
        self.obj = obj

    def __getattr__(self, name):
        return getattr(self.obj, name)

    def sample_mesh_vertices(self):
        import omni.timeline

        view = self.obj._cloth_prim_view
        if omni.timeline.get_timeline_interface().is_stopped():
            raise ValueError(
                "Active native cloth particle view required; USD fallback forbidden"
            )
        if view._physics_view is None:
            if getattr(self.obj, "_device", None) != "cpu":
                raise ValueError(
                    "Active native cloth particle view required; USD fallback forbidden"
                )
            import carb

            # CPU/USD is the official task's own readback path. It is allowed
            # only when PhysX explicitly synchronizes live state into USD.
            if not carb.settings.get_settings().get_as_bool("/physics/updateToUsd"):
                raise ValueError("Live native particle USD synchronization unavailable")
            from pxr import Usd, UsdGeom

            mesh = UsdGeom.Mesh(self.obj.stage.GetPrimAtPath(self.obj.mesh_prim_path))
            local = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            transform = np.asarray(
                UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(
                    mesh.GetPrim()
                ),
                dtype=float,
            ).T
            if local.ndim != 2 or local.shape[1] != 3 or transform.shape != (4, 4):
                raise ValueError("Native synchronized cloth mesh unavailable")
            points = local @ transform[:3, :3].T + transform[:3, 3]
        else:
            points = view.get_world_positions()
        if hasattr(points, "detach"):
            points = points.detach().cpu().numpy()
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        orientation = np.asarray(self.obj.init_ori, dtype=float)
        if (
            not len(points)
            or not np.isfinite(points).all()
            or orientation.shape != (4,)
        ):
            raise ValueError(
                "Finite native cloth particles and reference frame required"
            )
        if not np.isfinite(orientation).all() or np.linalg.norm(orientation) < 1e-8:
            raise ValueError("Valid native garment reference quaternion required")
        return points, points.copy(), points.mean(axis=0), orientation.copy()


def validate_goal(expression):
    """Reject arbitrary callbacks, score lookups and malformed logical groups."""
    if not isinstance(expression, dict):
        raise ValueError("Explicit private geometric predicate required")
    if set(expression) in ({"all"}, {"any"}):
        children = next(iter(expression.values()))
        if not isinstance(children, list) or not children:
            raise ValueError("Nonempty geometric predicate group required")
        for child in children:
            validate_goal(child)
    elif (
        set(expression) != {"predicate", "args"}
        or expression["predicate"] not in PREDICATES
        or not isinstance(expression["args"], dict)
        or "env_idx" in expression["args"]
    ):
        raise ValueError("Unreviewed or malformed native geometric predicate")
    else:

        def validate_argument(value):
            if isinstance(value, dict):
                if any(not isinstance(key, str) for key in value):
                    raise ValueError("Native goal argument keys must be strings")
                for child in value.values():
                    validate_argument(child)
            elif isinstance(value, list):
                for child in value:
                    validate_argument(child)
            elif type(value) in (int, float):
                if not np.isfinite(value):
                    raise ValueError("Finite native goal arguments required")
            elif value is not None and type(value) not in (str, bool):
                raise ValueError("Native goal arguments must be data, never callbacks")

        validate_argument(expression["args"])


class NativeGeometryGoal:
    def __init__(
        self, controller, expression, *, object_label, reference_label=None, targets=()
    ):
        from env.reward_manager.func_parser import Func_Parser

        validate_goal(expression)
        self.expression = deepcopy(expression)
        self.labels = {
            "$object": object_label,
            "$reference": reference_label,
            "$targets": list(targets) if targets else None,
        }
        self.parser = Func_Parser(1)
        self.parser.initialize(controller.env)
        self.layout = MeasuredLayout(
            controller.env.scene_manager.layout_manager, controller.native_body_registry
        )
        self.parser.layout_manager = self.layout
        self.trace = []
        self.controller = controller
        self.approach_baselines = {}

        def capture(expression):
            if expression.get("predicate") == "measured_approach":
                args = expression["args"]
                lhs = self.labels.get(args["label"], args["label"])
                rhs = self.labels.get(args["reference"], args["reference"])
                a = np.asarray(self.layout.get_instance_pose(0, label=lhs)[0])
                b = np.asarray(self.layout.get_instance_pose(0, label=rhs)[0])
                self.approach_baselines[(lhs, rhs)] = float(
                    np.linalg.norm(a[:2] - b[:2])
                )
            for operator in ("all", "any"):
                for child in expression.get(operator, []):
                    capture(child)

        capture(self.expression)

    def evaluate(self):
        self.trace = []

        def resolve(value):
            if isinstance(value, str) and value in self.labels:
                label = self.labels[value]
                if label is None:
                    raise ValueError("Explicit native goal reference required")
                return label
            if isinstance(value, list):
                return [resolve(child) for child in value]
            if isinstance(value, dict):
                return {key: resolve(child) for key, child in value.items()}
            return value

        def visit(expression):
            for operator in ("all", "any"):
                if operator in expression:
                    values = [visit(child) for child in expression[operator]]
                    return all(values) if operator == "all" else any(values)
            arguments = resolve(expression["args"])
            if expression["predicate"] == "measured_pose_region":
                value = self.pose_region(arguments)
            elif expression["predicate"] == "measured_initial_pose":
                value = self.initial_pose(arguments)
            elif expression["predicate"] == "measured_minimum_separation":
                value = self.minimum_separation(arguments)
            elif expression["predicate"] == "measured_table_edge":
                value = self.table_edge(arguments)
            elif expression["predicate"] == "measured_approach":
                value = self.approach(arguments)
            elif expression["predicate"] == "measured_row_extreme":
                value = self.row_extreme(arguments)
            elif expression["predicate"] == "measured_group_relation":
                value = self.group_relation(arguments)
            else:
                name = expression["predicate"]
                wrapper = getattr(self.controller.env.reward_manager, name, None)
                if wrapper is None:
                    raise ValueError("Official predicate wrapper unavailable: " + name)
                parameters = inspect.signature(wrapper).parameters
                if set(arguments) - set(parameters):
                    raise ValueError("Unknown native predicate arguments: " + name)
                defaults = {
                    key: deepcopy(parameter.default)
                    for key, parameter in parameters.items()
                    if parameter.default is not inspect.Parameter.empty
                }
                arguments = {**defaults, **arguments}
                value = getattr(self.parser, name)({**arguments, "env_idx": 0})
            if (
                not np.isscalar(value)
                or not np.isfinite(value)
                or float(value) not in (0.0, 1.0)
            ):
                raise ValueError(
                    "Native geometric predicate must return finite binary evidence"
                )
            self.trace.append(
                dict(
                    predicate=expression["predicate"], args=arguments, value=bool(value)
                )
            )
            return bool(value)

        return visit(self.expression)

    def pose_region(self, arguments):
        """Explicit local motion bounds, separate from the official score.

        Coordinates use the native environment frame. Initial frames are stored
        before manipulation; a later pose must never redefine a swap target.
        """
        allowed = {"label", "frame", "reference", "minimum", "maximum"}
        if set(arguments) - allowed:
            raise ValueError("Unknown measured region field")
        label = arguments.get("label", self.labels["$object"])
        position = np.asarray(
            self.layout.get_instance_pose(0, label=label)[0], dtype=float
        )
        frame = arguments.get("frame", "world")
        scene = self.controller.binding_scene
        if frame == "table":
            position -= scene.table_frame()
        elif frame == "initial_object":
            position -= scene.initial_positions[label]
        elif frame == "initial_reference":
            position -= scene.initial_positions[arguments["reference"]]
        elif frame == "reference":
            position -= np.asarray(
                self.layout.get_instance_pose(0, label=arguments["reference"])[0]
            )
        elif frame != "world":
            raise ValueError("Unknown measured region frame")
        low = np.asarray(arguments.get("minimum"), dtype=float)
        high = np.asarray(arguments.get("maximum"), dtype=float)
        if (
            low.shape != (3,)
            or high.shape != (3,)
            or not np.isfinite(low).all()
            or not np.isfinite(high).all()
            or (low > high).any()
        ):
            raise ValueError("Finite ordered 3-D region bounds required")
        return bool(((position >= low) & (position <= high)).all())

    def initial_pose(self, arguments):
        if set(arguments) != {"label", "reference", "xy_tolerance", "angle_degrees"}:
            raise ValueError("Explicit native initial-pose tolerances required")
        distance = arguments["xy_tolerance"]
        angle = arguments["angle_degrees"]
        if (
            not np.isfinite([distance, angle]).all()
            or distance <= 0
            or not 0 < angle <= 180
        ):
            raise ValueError("Finite positive initial-pose tolerances required")
        position, quaternion = self.layout.get_instance_pose(
            0, label=arguments["label"]
        )
        reference = self.controller.binding_scene.initial_poses[arguments["reference"]]
        current = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])
        initial = Rotation.from_quat(reference[[4, 5, 6, 3]])
        return bool(
            np.linalg.norm(np.asarray(position)[:2] - reference[:2]) <= distance
            and np.degrees((current * initial.inv()).magnitude()) <= angle
        )

    def minimum_separation(self, arguments):
        if set(arguments) != {"label", "others", "minimum_xy", "z_window"}:
            raise ValueError("Explicit native occupancy separation required")
        distance, z_window = arguments["minimum_xy"], arguments["z_window"]
        if not np.isfinite([distance, z_window]).all() or min(distance, z_window) <= 0:
            raise ValueError("Finite positive native occupancy bounds required")
        position = np.asarray(
            self.layout.get_instance_pose(0, label=arguments["label"])[0]
        )
        for label in arguments["others"]:
            if label == arguments["label"]:
                continue
            other = np.asarray(self.layout.get_instance_pose(0, label=label)[0])
            if (
                abs(other[2] - position[2]) < z_window
                and np.linalg.norm(other[:2] - position[:2]) < distance
            ):
                return False
        return True

    def table_edge(self, arguments):
        if set(arguments) != {"label", "tolerance"}:
            raise ValueError("Explicit table-edge bounds required")
        tolerance = float(arguments["tolerance"])
        if not np.isfinite(tolerance) or not 0 < tolerance < 0.2:
            raise ValueError("Invalid table-edge tolerance")
        label = arguments["label"]
        position, quaternion = self.layout.get_instance_pose(0, label=label)
        name = self.layout.get_instance_name(0, label)
        vertices = self.layout.get_instance_bbox_vertices(name, 0)
        transform = pose_matrix(np.r_[position, quaternion])
        points = vertices @ transform[:3, :3].T + transform[:3, 3]
        info = self.layout.table_info[0]
        bounds = (
            np.asarray(info["size"], float)
            + np.asarray(info["pos"], float)[[0, 1, 0, 1]]
        )
        extrema = [
            points[:, 0].min(),
            points[:, 1].min(),
            points[:, 0].max(),
            points[:, 1].max(),
        ]
        on_table = (
            bounds[0] <= position[0] <= bounds[2]
            and bounds[1] <= position[1] <= bounds[3]
            and points[:, 2].min() >= float(info["height"]) - 0.03
        )
        return bool(on_table and min(abs(np.asarray(extrema) - bounds)) <= tolerance)

    def approach(self, arguments):
        if set(arguments) != {
            "label",
            "reference",
            "minimum_progress",
            "arrival_tolerance",
        }:
            raise ValueError("Explicit per-call approach criterion required")
        progress, tolerance = (
            arguments["minimum_progress"],
            arguments["arrival_tolerance"],
        )
        if (
            not np.isfinite([progress, tolerance]).all()
            or min(progress, tolerance) <= 0
        ):
            raise ValueError("Positive measured approach bounds required")
        a = np.asarray(self.layout.get_instance_pose(0, label=arguments["label"])[0])
        b = np.asarray(
            self.layout.get_instance_pose(0, label=arguments["reference"])[0]
        )
        now = float(np.linalg.norm(a[:2] - b[:2]))
        baseline = self.approach_baselines[(arguments["label"], arguments["reference"])]
        return bool(now <= tolerance or baseline - now >= progress)

    def row_extreme(self, arguments):
        if set(arguments) != {
            "label",
            "others",
            "which",
            "minimum_gap",
            "row_tolerance",
        }:
            raise ValueError("Explicit measured sorting-row criterion required")
        if arguments["which"] not in {"left", "right"}:
            raise ValueError("Native row side must be left or right")
        gap, tolerance = arguments["minimum_gap"], arguments["row_tolerance"]
        if not np.isfinite([gap, tolerance]).all() or min(gap, tolerance) <= 0:
            raise ValueError("Positive native row bounds required")
        position = np.asarray(
            self.layout.get_instance_pose(0, label=arguments["label"])[0]
        )
        # Membership follows actual release/support/settling, never an expert
        # cursor. A first placed object establishes the row's measured anchor.
        for label in arguments["others"]:
            if (
                label == arguments["label"]
                or label not in self.controller.binding_scene.placed
            ):
                continue
            other = np.asarray(self.layout.get_instance_pose(0, label=label)[0])
            delta = (
                other[0] - position[0]
                if arguments["which"] == "left"
                else position[0] - other[0]
            )
            if delta < gap or abs(other[1] - position[1]) > tolerance:
                return False
        return True

    def group_relation(self, arguments):
        if set(arguments) != {"label", "target_prefixes", "relation", "distance"}:
            raise ValueError("Explicit native group relation required")
        limit = arguments["distance"]
        if arguments["relation"] != "left" or not np.isfinite(limit) or limit <= 0:
            raise ValueError("Unsupported native group relation")
        from awam.adapters.robodojo.native_bindings import native_group_labels

        labels = native_group_labels(self.layout, arguments["target_prefixes"])
        if not labels:
            raise ValueError("Measured target group unavailable")
        points = np.asarray(
            [self.layout.get_instance_pose(0, label=label)[0] for label in labels]
        )
        position = np.asarray(
            self.layout.get_instance_pose(0, label=arguments["label"])[0]
        )
        return bool(
            position[0] <= points[:, 0].min()
            and np.linalg.norm(position[:2] - points[:, :2].mean(0)) <= limit
        )
