"""Native contact, holding and geometry measurements; no outcome classification."""

import numpy as np
from awam.adapters.robodojo.native_body_registry import (
    native_object_bodies,
    pose_matrix,
)


def grasp_closing_evidence(bilateral, opening, commanded):
    """Large objects may clamp at wide measured apertures; require closing load."""
    if not bilateral or not np.isfinite(opening):
        return False
    return bool(np.isfinite(commanded) and commanded < opening - 0.01)


class NativeUnverifiedContact:
    """An explicitly unavailable particle contact channel, never zero force."""

    def __init__(self, controller, label, side):
        self.controller, self.label, self.side = controller, label, side
        layout = controller.env.scene_manager.layout_manager
        self.obj = layout.get_scene_object(0, layout.get_instance_name(0, label))
        if self.obj is None:
            raise ValueError("Native particle target unavailable: " + label)

    def observe(self):
        return dict(
            label=self.label,
            side=self.side,
            retained=None,
            bilateral=None,
            finger_contact_forces=None,
            source="particle_contact_unavailable",
        )


class NativeObjectContact:
    def __init__(self, controller, label, side):
        self.controller = controller
        self.label = label
        self.side = side
        env = controller.env
        layout = env.scene_manager.layout_manager
        instance = layout.get_instance_name(0, label)
        kind = layout.instance_type_by_env[0].get(instance)
        if kind in {"garment", "fluid"}:
            raise ValueError(
                "Native rigid contact views cannot certify particle interaction: "
                + label
            )
        self.obj = layout.get_scene_object(0, instance)
        if self.obj is None:
            raise ValueError("Native contact target unavailable: " + label)
        import carb
        import omni.physics.tensors as tensors
        from pxr import PhysxSchema, UsdPhysics
        import omni.usd

        robot = controller.arms[side][0]
        idx = controller.manager.robot_list.index(robot)
        root = str(controller.manager.robot_key[idx].root_physx_view.prim_paths[0])
        stage = omni.usd.get_context().get_stage()
        paths = []
        from awam.adapters.robodojo.collision_contact_audit import (
            ensure_contact_report,
        )

        for prim in stage.Traverse():
            if (
                str(prim.GetPath()).startswith(root + "/")
                and prim.GetName() in {"link7", "link8"}
                and prim.HasAPI(UsdPhysics.RigidBodyAPI)
            ):
                ensure_contact_report(prim, PhysxSchema.PhysxContactReportAPI)
                paths.append(str(prim.GetPath()))
            elif str(prim.GetPath()).startswith(root + "/") and prim.HasAPI(
                UsdPhysics.RigidBodyAPI
            ):
                ensure_contact_report(prim, PhysxSchema.PhysxContactReportAPI)
        if len(paths) != 2:
            raise ValueError("Exactly two measured finger bodies required")
        carb.settings.get_settings().set_bool(
            "/physics/disableContactProcessing", False
        )
        self.view = tensors.create_simulation_view("torch")
        self.view.set_subspace_roots("/")
        # Match physical bodies exactly: object_1* would also admit object_10.
        targets = native_object_bodies(self.obj)
        self.contacts = [
            self.view.create_rigid_contact_view(path, filter_patterns=targets)
            for path in paths
        ]

    def observe(self):
        import torch

        dt = float(self.controller.manager.dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Valid native physics dt required")
        forces = []
        for view in self.contacts:
            force = view.get_contact_force_matrix(dt=dt)
            if (
                force.ndim != 3
                or force.shape[-1] != 3
                or not torch.isfinite(force).all()
            ):
                raise ValueError("Invalid native finger contact matrix")
            forces.append(float(force.norm(dim=-1).sum()))
        return dict(
            label=self.label,
            side=self.side,
            finger_contact_forces=forces,
            bilateral=all(force > 1e-6 for force in forces),
        )


class NativeHolding(NativeObjectContact):
    """Measured bilateral retention; repeated reads do not establish stability."""

    def __init__(self, controller, label, side):
        super().__init__(controller, label, side)
        self.previous = None
        self.stable = 0
        self.last_time = None
        self.last_result = None

    def observe(self):
        c = self.controller
        now = float(c.env.sim.sim.current_time)
        if not np.isfinite(now):
            raise ValueError("Finite native physics time required")
        if self.last_time is not None and now == self.last_time:
            return dict(self.last_result)
        if self.last_time is not None and now < self.last_time:
            self.previous = None
            self.stable = 0
        robot = c.arms[self.side][0]
        contact = super().observe()
        forces = contact["finger_contact_forces"]
        pose = c.native_body_registry.object_pose(self.obj)
        pos = pose[:3]
        tool = pose_matrix(c.manager.get_real_endpose(robot, is_relative=False)[0])
        relative = tool[:3, :3].T @ (np.asarray(pos).reshape(3) - tool[:3, 3])
        fingers = np.asarray(
            c.manager.get_end_effector_real_val(robot, env_idx_list=[0])[0]
        )
        (low, high) = robot.gripper_scale
        if (
            fingers.shape != (2,)
            or not np.isfinite(fingers).all()
            or not np.isfinite([low, high]).all()
            or high == low
        ):
            raise ValueError("Valid measured finger positions and scale required")
        opening = float((fingers.mean() - low) / (high - low))
        bilateral = all((v > 1e-06 for v in forces))
        commanded = (
            float(c.commands[-1][6 if self.side == "left" else 13])
            if c.commands
            else 1.0
        )
        stable = (
            grasp_closing_evidence(bilateral, opening, commanded)
            and self.previous is not None
            and (np.linalg.norm(relative - self.previous) <= 0.002)
        )
        self.stable = self.stable + 1 if stable else 0
        self.previous = relative.copy()
        result = dict(
            label=self.label,
            side=self.side,
            bilateral=bilateral,
            finger_contact_forces=forces,
            measured_finger_joints_m=fingers.tolist(),
            measured_opening=opening,
            relative_object_position_m=relative.tolist(),
            stable_rows=self.stable,
            retained=self.stable >= 3,
        )
        result.update(
            commanded_opening=commanded,
            closing_load=bool(commanded < opening - 0.01),
            criterion="Same-object bilateral force, stable relative pose, closing command against measured aperture",
        )
        result.update(pose_source="native_physx_root", physics_time_s=now)
        self.last_time = now
        self.last_result = dict(result)
        return result


def projected_gap(bounds, intrinsic, camera_to_world, *, pixel_gap=1.0):
    """Head-projected geometric clearance, with image resolution as the unit.

    Bounds are measured world-space end-effector corners. This supplies a
    conservative separation predicate, not a semantic visibility classifier.
    Unavailable/behind-camera geometry stays unknown.
    """
    intrinsic = np.asarray(intrinsic, dtype=float)
    camera_to_world = np.asarray(camera_to_world, dtype=float)
    if (
        intrinsic.shape != (3, 3)
        or camera_to_world.shape != (4, 4)
        or not np.isfinite(intrinsic).all()
        or not np.isfinite(camera_to_world).all()
        or min(intrinsic[0, 0], intrinsic[1, 1]) <= 1.0
    ):
        raise ValueError("Calibrated native Head camera required")
    world_to_camera = np.linalg.inv(camera_to_world)
    rectangles = []
    for points in bounds:
        points = np.asarray(points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Finite measured gripper bounds required")
        local = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        depth = -local[:, 2]  # Native USD cameras look along local -Z.
        if (depth <= 0).any():
            return None
        pixels = np.c_[
            intrinsic[0, 0] * local[:, 0] / depth + intrinsic[0, 2],
            intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / depth,
        ]
        low, high = pixels.min(axis=0), pixels.max(axis=0)
        resolution = 2 * intrinsic[:2, 2]
        if (low < 0).any() or (high >= resolution).any():
            return None
        rectangles.append((low, high))
    if len(rectangles) != 2:
        raise ValueError("Two measured end effectors required")
    (a0, a1), (b0, b1) = rectangles
    gap = np.maximum(np.maximum(a0 - b1, b0 - a1), 0.0)
    return bool(np.linalg.norm(gap) >= pixel_gap)


class NativeHeadSeparation:
    """Project local gripper bounds using actual PhysX link poses."""

    def __init__(self, controller):
        self.controller = controller
        self.bounds = {}
        for side, (robot, _) in controller.arms.items():
            view = controller.manager.robot_key[
                controller.manager.robot_list.index(robot)
            ].root_physx_view
            root = str(view.prim_paths[0])
            parts = []
            for path in controller.native_body_registry.indices:
                if path.startswith(root + "/") and path.rsplit("/", 1)[-1] in {
                    robot.ee_link_name,
                    "link7",
                    "link8",
                }:
                    controller.native_body_registry.bounds(path)
                    parts.append(path)
            if len(parts) != 3:
                raise ValueError("Measured palm and both fingers required: " + side)
            self.bounds[side] = parts
        cameras = controller.env.camera_manager
        indices = [
            i
            for i, name in enumerate(cameras.camera_names[0])
            if "head" in name.lower()
        ]
        if len(indices) != 1:
            raise ValueError("Unique native Head camera required")
        self.camera = indices[0]

    def observe(self):
        world = []
        for side in ("left", "right"):
            points = []
            for path in self.bounds[side]:
                points.append(self.controller.native_body_registry.bounds(path))
            world.append(np.concatenate(points))
        cameras = self.controller.env.camera_manager
        return projected_gap(
            world,
            cameras.get_camera_intrinsics(self.camera, 0),
            cameras.get_camera_extrinsics(self.camera, 0),
        )


class NativeBodyContact:
    """Actual source-body to target-collider forces, including fixed fixtures."""

    def __init__(
        self, controller, source_label, target_label=None, *, target_roots=None
    ):
        self.controller = controller
        self.source_label, self.target_label = source_label, target_label
        layout = controller.env.scene_manager.layout_manager
        source = layout.get_scene_object(0, layout.get_instance_name(0, source_label))
        target = (
            layout.get_scene_object(0, layout.get_instance_name(0, target_label))
            if target_label is not None
            else None
        )
        if source is None or (target_label is not None and target is None):
            raise ValueError("Explicit native contact pair required")
        audit = controller.contact_audit
        if target is not None:
            root = str(target.prim_path)
            self.targets = [
                path
                for path in audit.filters
                if path == root or path.startswith(root + "/")
            ]
        else:
            root = str(source.prim_path)
            self.targets = [
                path
                for path in audit.filters
                if path != root
                and not path.startswith(root + "/")
                and path not in audit.paths
            ]
        if target_roots is not None:
            if not isinstance(target_roots, (list, tuple)) or not target_roots:
                raise ValueError("Explicit native support roots required")
            self.targets = [
                path
                for path in self.targets
                if any(
                    path == root or path.startswith(root + "/") for root in target_roots
                )
            ]
        if not self.targets:
            raise ValueError(
                "Native target colliders unavailable: " + str(target_label)
            )
        self.sources = native_object_bodies(source)
        if not self.sources:
            raise ValueError("Native source bodies unavailable: " + source_label)
        self.views = [
            controller.native_body_registry.sim.create_rigid_contact_view(
                path, filter_patterns=self.targets
            )
            for path in self.sources
        ]

    def observe(self):
        import torch

        dt = float(self.controller.manager.dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Positive native contact dt required")
        forces = []
        for view in self.views:
            matrix = view.get_contact_force_matrix(dt=dt)
            if (
                matrix.shape != (1, len(self.targets), 3)
                or not torch.isfinite(matrix).all()
            ):
                raise ValueError("Invalid native object contact matrix")
            forces.append(matrix[0].detach().cpu().tolist())
        values = np.asarray(forces)
        return dict(
            source_label=self.source_label,
            target_label=self.target_label,
            source_bodies=self.sources,
            target_colliders=self.targets,
            forces_N=forces,
            contact=bool((np.linalg.norm(values, axis=-1) > 1e-6).any()),
            upward_force_N=float(np.maximum(values[..., 2], 0.0).sum()),
        )


def finger_clearance(controller, label, side):
    """Prove clearance conservatively; overlapping bounds remain unknown."""
    layout = controller.env.scene_manager.layout_manager
    obj = layout.get_scene_object(0, layout.get_instance_name(0, label))
    registry = controller.native_body_registry
    points = np.concatenate(
        [registry.bounds(path) for path in native_object_bodies(obj)]
    )
    low, high = points.min(axis=0), points.max(axis=0)
    robot = controller.arms[side][0]
    view = controller.manager.robot_key[
        controller.manager.robot_list.index(robot)
    ].root_physx_view
    root = str(view.prim_paths[0])
    fingers = [
        path
        for path in registry.indices
        if path.startswith(root + "/") and path.rsplit("/", 1)[-1] in {"link7", "link8"}
    ]
    if len(fingers) != 2:
        raise ValueError("Two measured distal finger geometries required")
    for path in fingers:
        finger = registry.bounds(path)
        if not ((high < finger.min(axis=0)).any() or (finger.max(axis=0) < low).any()):
            return None
    return True


def validate_planner_devices(planners, expected_device):
    """A current CUDA context does not override CuRobo's explicit default device."""
    devices = {
        name: str(planner.device_cfg.device) for name, planner in planners.items()
    }
    if not devices or any(device != expected_device for device in devices.values()):
        raise ValueError(
            f"Native planner GPU mismatch: expected {expected_device}, actual {devices}"
        )
    return devices
