"""Measured PhysX body poses, independent of semantic asset root transforms."""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(pose):
    pose = np.asarray(pose, dtype=float).reshape(7)
    if not np.isfinite(pose).all():
        raise ValueError("Finite native pose required")
    matrix = np.eye(4)
    matrix[:3, 3] = pose[:3]
    matrix[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    return matrix


def tensor_poses(paths, transforms):
    poses = (
        transforms.detach().cpu().numpy()
        if hasattr(transforms, "detach")
        else np.asarray(transforms)
    )
    if poses.shape != (len(paths), 7) or not np.isfinite(poses).all():
        raise ValueError("INVALID_NATIVE_BODY_TRANSFORMS")
    if len(paths) and (np.linalg.norm(poses[:, 3:], axis=1) < 1e-8).any():
        raise ValueError("INVALID_NATIVE_BODY_TRANSFORMS: zero quaternion")
    return {
        str(path): np.r_[p[:3], p[[6, 3, 4, 5]]].tolist()
        for path, p in zip(paths, poses)
    }


def semantic_body_paths(root, bodies):
    return sorted(
        path for path in bodies if path == root or path.startswith(root + "/")
    )


class NativeBodyRegistry:
    def __init__(self, patterns, articulations=()):
        import omni.physics.tensors as tensors

        self.sim = tensors.create_simulation_view("torch")
        self.sim.set_subspace_roots("/")
        self.view = (
            self.sim.create_rigid_body_view(sorted(set(patterns))) if patterns else None
        )
        try:
            paths = list(self.view.prim_paths) if self.view is not None else []
        except Exception as error:
            raise ValueError("NATIVE_BODY_ENUMERATION_UNAVAILABLE") from error
        self.rigid_indices = {str(path): i for i, path in enumerate(paths)}
        self.articulations = list(articulations)
        self.indices = dict(self.rigid_indices)
        self.semantic_frames = {}
        self.local_bounds = {}
        for view in self.articulations:
            for path in view.link_paths[0]:
                self.indices.setdefault(str(path), None)
        if not self.indices:
            raise ValueError("EMPTY_NATIVE_BODY_REGISTRY")
        self.snapshot()

    def canonical_body(self, path):
        matches = [p for p in self.indices if path == p or path.startswith(p + "/")]
        return max(matches, key=len) if matches else None

    def snapshot(self):
        poses = (
            tensor_poses(list(self.rigid_indices), self.view.get_transforms())
            if self.view is not None
            else {}
        )
        for view in self.articulations:
            poses.update(
                tensor_poses(view.link_paths[0], view.get_link_transforms()[0])
            )
        return poses

    def velocities(self):
        result = {}
        views = []
        if self.view is not None:
            views.append((list(self.rigid_indices), self.view.get_velocities()))
        views.extend(
            (view.link_paths[0], view.get_link_velocities()[0])
            for view in self.articulations
        )
        for paths, values in views:
            values = (
                values.detach().cpu().numpy()
                if hasattr(values, "detach")
                else np.asarray(values)
            )
            if values.shape != (len(paths), 6) or not np.isfinite(values).all():
                raise ValueError("INVALID_NATIVE_BODY_VELOCITIES")
            result.update({str(p): v.tolist() for p, v in zip(paths, values)})
        if set(result) != set(self.indices):
            raise ValueError("INCOMPLETE_NATIVE_BODY_VELOCITIES")
        return result

    def pose(self, path):
        if path not in self.indices:
            raise ValueError("UNMEASURED_NATIVE_BODY: " + path)
        if path in self.rigid_indices:
            index = self.rigid_indices[path]
            return tensor_poses([path], self.view.get_transforms()[index : index + 1])[
                path
            ]
        for view in self.articulations:
            paths = [str(p) for p in view.link_paths[0]]
            if path in paths:
                index = paths.index(path)
                return tensor_poses(
                    [path], view.get_link_transforms()[0, index : index + 1]
                )[path]
        raise ValueError("UNMEASURED_NATIVE_BODY: " + path)

    def object_pose(self, obj):
        """Live world pose from PhysX, never an authored USD root transform.

        Articulation roots can be nonphysical Xforms; read their native root
        link. A rigid object must resolve to one actual physical body.
        """
        articulation = getattr(obj, "_articulation_view", None)
        if articulation is not None:
            view = articulation._physics_view
            roots = view.get_root_transforms()
            pose = tensor_poses([str(obj.prim_path)], roots[:1])[str(obj.prim_path)]
        else:
            paths = semantic_body_paths(str(obj.prim_path), self.indices)
            if len(paths) != 1:
                raise ValueError(
                    "AMBIGUOUS_OR_UNMEASURED_NATIVE_OBJECT: " + str(obj.prim_path)
                )
            pose = self.pose(paths[0])
        offset = getattr(self, "semantic_frames", {}).get(str(obj.prim_path))
        if offset is None:
            return pose
        matrix = pose_matrix(pose) @ offset
        xyzw = Rotation.from_matrix(matrix[:3, :3]).as_quat()
        return np.r_[matrix[:3, 3], xyzw[[3, 0, 1, 2]]].tolist()

    def bind_object_frame(self, obj, stage):
        """Bind a constant asset-root offset once; dynamics still come from PhysX.

        Functional points/bboxes use the semantic asset frame. A native body
        nested under that asset may have a nonidentity local transform. Authored
        root-to-body geometry is used only as a fixed frame conversion.
        """
        from pxr import Usd, UsdGeom

        root = str(obj.prim_path)
        articulation = getattr(obj, "_articulation_view", None)
        if articulation is not None:
            view = articulation._physics_view
            body = str(view.link_paths[0][0])
            root_pose = tensor_poses([body], view.get_root_transforms()[:1])[body]
            link_pose = tensor_poses([body], view.get_link_transforms()[0, :1])[body]
            if not np.allclose(
                pose_matrix(root_pose), pose_matrix(link_pose), atol=1e-6, rtol=0
            ):
                raise ValueError(
                    "Native articulation root-link mapping unavailable: " + root
                )
        else:
            paths = semantic_body_paths(root, self.indices)
            if len(paths) != 1:
                raise ValueError("Unique semantic rigid-body frame required: " + root)
            body = paths[0]
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        def rigid_matrix(path):
            matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
            quaternion = matrix.ExtractRotationQuat()
            return pose_matrix(
                [
                    *matrix.ExtractTranslation(),
                    quaternion.GetReal(),
                    *quaternion.GetImaginary(),
                ]
            )

        # T_world_asset = T_world_body @ T_body_asset.
        self.semantic_frames[root] = np.linalg.inv(rigid_matrix(body)) @ rigid_matrix(
            root
        )

    def bounds(self, path):
        """Conservative world bounds of geometry owned by one measured body.

        Descendant rigid links are excluded; each has its own live transform.
        Authored scale belongs to local geometry, never to the PhysX pose.
        """
        if path not in self.indices:
            raise ValueError("Unmeasured native bounds: " + path)
        if path not in self.local_bounds:
            import itertools
            import omni.usd
            from pxr import Usd, UsdGeom

            stage = omni.usd.get_context().get_stage()
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
            prim = stage.GetPrimAtPath(path)
            authored = transforms.GetLocalToWorldTransform(prim)
            q = authored.ExtractRotationQuat()
            body = pose_matrix(
                [*authored.ExtractTranslation(), q.GetReal(), *q.GetImaginary()]
            )
            points = []
            for child in Usd.PrimRange(prim):
                if (
                    not child.IsA(UsdGeom.Boundable)
                    or self.canonical_body(str(child.GetPath())) != path
                ):
                    continue
                box = cache.ComputeUntransformedBound(child).ComputeAlignedRange()
                if box.IsEmpty():
                    continue
                corners = np.array(
                    list(itertools.product(*zip(box.GetMin(), box.GetMax())))
                )
                local = (
                    np.linalg.inv(body)
                    @ np.asarray(transforms.GetLocalToWorldTransform(child)).T
                )
                points.append(corners @ local[:3, :3].T + local[:3, 3])
            if not points:
                raise ValueError("Native body geometry unavailable: " + path)
            self.local_bounds[path] = np.concatenate(points)
        matrix = pose_matrix(self.pose(path))
        return self.local_bounds[path] @ matrix[:3, :3].T + matrix[:3, 3]

    def immovable_paths(self):
        """Native inverse mass/fixed-root flags, including anchored fixtures."""
        result = set()

        def zero_mass(paths, values):
            if hasattr(values, "detach"):
                values = values.detach().cpu().numpy()
            values = np.asarray(values).reshape(-1)
            if (
                len(values) != len(paths)
                or not np.isfinite(values).all()
                or (values < 0).any()
            ):
                raise ValueError("Invalid native inverse-mass inventory")
            result.update(str(p) for p, v in zip(paths, values) if v == 0.0)

        if self.view is not None:
            zero_mass(list(self.rigid_indices), self.view.get_inv_masses())
        for view in self.articulations:
            paths = view.link_paths[0]
            zero_mass(paths, view.get_inv_masses()[0, : len(paths)])
            if view.shared_metatype.fixed_base:
                result.add(str(paths[0]))
        return result


def native_object_bodies(obj):
    if getattr(obj, "_awam_native_body_paths", None):
        return list(obj._awam_native_body_paths)
    view = getattr(obj, "_articulation_view", None)
    return (
        [str(path) for path in view._physics_view.link_paths[0]]
        if view is not None
        else [str(obj.prim_path)]
    )
