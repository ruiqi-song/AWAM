"""Native physics-substep robot contact measurements for Primitive training."""

import torch
from awam.contracts.common import append_jsonl, write_json


def is_table_path(path):
    root = "/World/envs/env_0/Table"
    return path == root or path.startswith(root + "/")


def ensure_contact_report(prim, api_type):
    """Do not repeatedly author live USD schemas after tensor views exist."""
    api = api_type(prim) if prim.HasAPI(api_type) else api_type.Apply(prim)
    attribute = api.GetThresholdAttr()
    if not attribute or attribute.Get() != 0.0:
        api.CreateThresholdAttr().Set(0.0)


def is_enabled_rigid_body(prim, rigid_api):
    return bool(
        prim.HasAPI(rigid_api)
        and rigid_api(prim).GetRigidBodyEnabledAttr().Get() is not False
    )


def allowed_target_contact(body, other, target, active_root):
    return (
        body.startswith(active_root + "/")
        and body.rsplit("/", 1)[-1] in {"link7", "link8"}
        and (other == target or other.startswith(target + "/"))
    )


class PhysicsContactAudit:
    """Observe every actual physics step, keeping the native integration intact."""

    def __init__(
        self,
        controller,
        output,
        *,
        contact_roots,
        contact_targets,
        witness_labels,
        ignore_table_contacts=False,
    ):
        from pathlib import Path
        import omni.usd
        from pxr import UsdPhysics, PhysxSchema

        self.c = controller
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.dt = float(controller.manager.dt)
        self.count = 0
        self.forbidden_steps = 0
        self.positive_steps = 0
        self.static_witness = False
        self.static_witness_source = None
        self.ignore_table_contacts = ignore_table_contacts
        self.ignored_table_steps = 0
        self.error = None
        self.max_force = 0.0
        stage = omni.usd.get_context().get_stage()
        layout = controller.env.scene_manager.layout_manager
        self.unobserved_particle_labels = sorted(
            label
            for label in layout.get_labels_by_prefix(0, "")
            if layout.instance_type_by_env[0].get(layout.get_instance_name(0, label))
            in {"garment", "fluid"}
        )
        manager = controller.manager
        roots = []
        for robot in manager.robot_list:
            if robot.robot_type == "arm":
                roots.append(
                    str(
                        manager.robot_key[
                            manager.robot_list.index(robot)
                        ].root_physx_view.prim_paths[0]
                    )
                )
        self.contact_roots = list(contact_roots)
        self.contact_targets = list(contact_targets)
        paths = []
        colliders = []
        filters = set()
        static = set()
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if any(path.startswith(root + "/") for root in roots) and prim.HasAPI(
                UsdPhysics.RigidBodyAPI
            ):
                ensure_contact_report(prim, PhysxSchema.PhysxContactReportAPI)
                paths.append(path)
            if not path.startswith("/World/") or not prim.HasAPI(
                UsdPhysics.CollisionAPI
            ):
                continue
            if path.startswith("/World/envs/") and not path.startswith(
                "/World/envs/env_0/"
            ):
                continue
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            if enabled is False:
                continue
            owner = prim
            while (
                owner
                and str(owner.GetPath()).startswith("/World/")
                and not owner.HasAPI(UsdPhysics.RigidBodyAPI)
            ):
                owner = owner.GetParent()
            if owner and owner.HasAPI(UsdPhysics.RigidBodyAPI):
                body = str(owner.GetPath())
                api = UsdPhysics.RigidBodyAPI(owner)
                if (
                    api.GetKinematicEnabledAttr().Get() is True
                    or api.GetRigidBodyEnabledAttr().Get() is False
                ):
                    static.add(body)
            else:
                body = path
                static.add(body)
            authored_owner = body
            registry = getattr(controller, "native_body_registry", None)
            if body not in static and registry is not None:
                native_body = registry.canonical_body(body)
                if native_body is None:
                    raise ValueError("NATIVE_COLLIDER_BODY_UNBOUND: " + body)
                body = native_body
            filters.add(body)
            colliders.append(
                dict(path=path, filter=body, authored_owner=authored_owner)
            )
        if not paths or not colliders or not static:
            raise ValueError("Robot and static collider inventory required")
        self.paths = sorted(set(paths))
        self.filters = sorted(filters)
        import carb
        import omni.physics.tensors as tensors

        carb.settings.get_settings().set_bool(
            "/physics/disableContactProcessing", False
        )
        # Contact measurement owns its view; no selected manipulation target is
        # needed when recording the world before private reward binding.
        self.physics_view = tensors.create_simulation_view("torch")
        self.physics_view.set_subspace_roots("/")
        self.views = [
            self.physics_view.create_rigid_contact_view(
                path,
                filter_patterns=self.filters,
            )
            for path in self.paths
        ]
        self.static_views = []
        self.static_sensor_paths = []
        layout = controller.env.scene_manager.layout_manager
        registry = getattr(controller, "native_body_registry", None)
        if registry is not None:
            static.update(registry.immovable_paths())
        self.static_filters = sorted(static & filters)
        witness_labels = list(witness_labels)
        from awam.adapters.robodojo.native_body_registry import (
            native_object_bodies,
        )

        witness_paths = set()
        for label in witness_labels:
            obj = layout.get_scene_object(0, layout.get_instance_name(0, label))
            for path in native_object_bodies(obj):
                if path in witness_paths or path not in self.filters:
                    continue
                prim = stage.GetPrimAtPath(path)
                # Only actual physical links with colliders can be sensors.
                if not is_enabled_rigid_body(prim, UsdPhysics.RigidBodyAPI):
                    continue
                ensure_contact_report(prim, PhysxSchema.PhysxContactReportAPI)
                self.static_views.append(
                    self.physics_view.create_rigid_contact_view(
                        path,
                        filter_patterns=self.static_filters,
                    )
                )
                self.static_sensor_paths.append(path)
                witness_paths.add(path)
        write_json(
            self.output / "coverage.json",
            dict(
                robot_bodies=self.paths,
                scene_filters=self.filters,
                static_filters=self.static_filters,
                colliders=colliders,
                allowed_contact_roots=self.contact_roots,
                allowed_contact_targets=self.contact_targets,
                dt_s=self.dt,
                source="Native PhysX force tensors; all enabled scene colliders enumerated; static includes disabled/kinematic rigid bodies",
                static_observability_requires_positive_resting_object_witness=True,
                static_witness_labels=witness_labels,
            ),
        )
        self.sim = controller.env.sim.sim
        self.original = self.sim.step
        self.start_time = float(self.sim.current_time)

        def step(*args, **kwargs):
            result = self.original(*args, **kwargs)
            try:
                self.observe()
            except Exception as error:
                self.error = str(error)
            return result

        self.sim.step = step

    def observe(self):
        values = torch.cat(
            [v.get_contact_force_matrix(dt=self.dt) for v in self.views], dim=0
        )
        if (
            values.shape != (len(self.paths), len(self.filters), 3)
            or not torch.isfinite(values).all()
        ):
            raise ValueError("Invalid full-robot contact matrix")
        norms = values.norm(dim=-1)
        ids = torch.nonzero(norms > 1e-6).cpu().tolist()
        pairs = []
        bad = []
        ignored = []
        for i, j in ids:
            body, other = self.paths[i], self.filters[j]
            if body == other:
                continue
            force = float(norms[i, j])
            self.max_force = max(self.max_force, force)
            row = dict(body=body, other=other, force_N=force)
            pairs.append(row)
            kind = self.contact_kind(body, other)
            if kind == "ignored_arm_table":
                ignored.append(row)
            elif kind == "forbidden":
                bad.append(row)
        self.ignored_table_steps = self.ignored_table_steps + bool(ignored)
        self.count += 1
        self.positive_steps += bool(pairs)
        self.forbidden_steps += bool(bad)
        if not self.static_witness:
            witnesses = []
            for path, view in zip(self.static_sensor_paths, self.static_views):
                force = view.get_contact_force_matrix(dt=self.dt)
                if not torch.isfinite(force).all():
                    raise ValueError("Invalid static contact witness forces")
                norm = force.norm(dim=-1)
                for i, j in torch.nonzero(norm > 1e-6).cpu().tolist():
                    witnesses.append(
                        dict(
                            body=path,
                            other=self.static_filters[j],
                            force_N=float(norm[i, j]),
                        )
                    )
            self.static_witness = bool(witnesses)
            if witnesses:
                target = self.output / "static_contact_witness.json"
                write_json(
                    target,
                    dict(
                        source="native_physx_contact_force_matrix",
                        physics_time_s=float(self.sim.current_time),
                        contacts=witnesses,
                    ),
                )
                self.static_witness_source = str(target.resolve())
        append_jsonl(
            self.output / "physics_contacts.jsonl",
            dict(
                step=self.count,
                time_s=float(self.sim.current_time),
                contacts=pairs,
                forbidden=bad,
                ignored_table_contacts=ignored,
            ),
        )

    def contact_kind(self, body, other):
        """Override classification without replacing native coverage collection."""
        if self.ignore_table_contacts and is_table_path(other):
            return "ignored_arm_table"
        if any(
            allowed_target_contact(body, other, target, root)
            for root in self.contact_roots
            for target in self.contact_targets
        ):
            return "instruction_contact"
        return "forbidden"

    def close(self):
        self.sim.step = self.original
        elapsed = float(self.sim.current_time) - self.start_time
        expected = int(round(elapsed / self.dt))
        complete = self.count == expected and self.count > 0 and self.error is None
        result = dict(
            physics_steps=self.count,
            expected_physics_steps=expected,
            elapsed_s=elapsed,
            complete_substep_coverage=complete,
            positive_contact_steps=self.positive_steps,
            static_contact_witness=self.static_witness,
            forbidden_steps=self.forbidden_steps,
            static_contact_witness_source=self.static_witness_source,
            forbidden_seconds=self.forbidden_steps * self.dt,
            max_force_N=self.max_force,
            error=self.error,
            unobserved_particle_labels=getattr(self, "unobserved_particle_labels", []),
            collision_free_certified=bool(
                complete
                and self.static_witness
                and not self.forbidden_steps
                and not getattr(self, "unobserved_particle_labels", [])
            ),
        )
        result.update(
            ignore_table_contacts=self.ignore_table_contacts,
            ignored_table_steps=self.ignored_table_steps,
            policy_safe_certified=result["collision_free_certified"],
        )
        result["collision_free_certified"] = bool(
            result["collision_free_certified"] and not result["ignored_table_steps"]
        )
        write_json(self.output / "result.json", result)
        return result
