"""Shared read-only physical observers for native training and official evaluation."""

from pathlib import Path
from types import SimpleNamespace
import torch
from awam.adapters.robodojo.physical_evidence import (
    NativeObjectContact,
    NativeHolding,
    NativeUnverifiedContact,
)
from awam.adapters.robodojo.native_bindings import native_goal_spec
from awam.adapters.robodojo.collision_contact_audit import PhysicsContactAudit
from awam.adapters.robodojo.primitive_outcomes import (
    NativeJointGoal,
    NativeMotionGoal,
    NativeHandoverGoal,
    NativePlacementGoal,
    NativeScheduledGoal,
    NativeToolGoal,
    NativeGeometryEffect,
    apply_measurement_policy,
    restore_goal_history,
    cooperative_grasp_satisfied,
    independent_grasp_satisfied,
    MOTION_PRIMITIVES,
    PLACEMENT_PRIMITIVES,
    SCHEDULED_PRIMITIVES,
    TOOL_PRIMITIVES,
    RETENTION_PRIMITIVES,
    primitive_outcome,
    combine_outcomes,
)


class NativePhysicalObserver:
    """Measurement helpers; subclasses provide the live environment and bindings."""

    def _create_controller(self, previous_commands):
        manager = self.agent.env.robot_manager
        arms = {
            s: (manager.get_robot_by_arm_name(s + "_arm"), None)
            for s in ("left", "right")
        }
        self.controller = SimpleNamespace(
            env=self.agent.env,
            manager=manager,
            arms=arms,
            commands=previous_commands,
            operation_calls=self.operation_calls,
        )
        import omni.usd
        from pxr import UsdPhysics
        from awam.adapters.robodojo.native_body_registry import (
            NativeBodyRegistry,
            semantic_body_paths,
        )

        manager_views = [
            manager.robot_key[manager.robot_list.index(arms[side][0])].root_physx_view
            for side in arms
        ]
        layout = self.agent.env.scene_manager.layout_manager
        labels = layout.get_labels_by_prefix(0, "")
        objects = []
        patterns = []
        for label in labels:
            obj = layout.get_scene_object(0, layout.get_instance_name(0, label))
            objects.append(obj)
            view = getattr(obj, "_articulation_view", None)
            if view is not None:
                manager_views.append(view._physics_view)
        stage = omni.usd.get_context().get_stage()
        for prim in stage.Traverse():
            if (
                prim.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
                is not False
            ):
                patterns.append(str(prim.GetPath()))
        registry = NativeBodyRegistry(patterns, manager_views)
        self.controller.native_body_registry = registry
        from awam.adapters.robodojo.native_bindings import NativeSceneBindings

        scene = getattr(self, "binding_scene", None)
        if scene is not None:
            scene.controller = self.controller
        self.controller.binding_scene = scene
        for sensors in self.passive_sensors.values():
            for sensor in sensors.values():
                sensor.controller = self.controller
        for obj in objects:
            actual = semantic_body_paths(str(obj.prim_path), registry.indices)
            if actual:
                obj._awam_native_body_paths = actual
                registry.bind_object_frame(obj, stage)
        if self.controller.binding_scene is None:
            self.binding_scene = NativeSceneBindings(self.controller)
            self.controller.binding_scene = self.binding_scene
        else:
            self.binding_scene.capture_new_positions()
        return arms, labels

    def _initialize_sensors(
        self, assignments, eligible_labels, labels, operations, previous_sensors
    ):
        self.assignments = assignments
        eligible_labels = eligible_labels or {
            side: [label] for side, label in assignments.items()
        }
        if set(eligible_labels) != set(assignments) or any(
            not isinstance(values, list)
            or not values
            or len(values) != len(set(values))
            for values in eligible_labels.values()
        ):
            raise ValueError("Nonempty explicit eligible object sets required")
        self.candidate_labels = {
            side: list(values) for side, values in eligible_labels.items()
        }
        self.inapplicable_sides = {
            side
            for side, operation in operations.items()
            if self.task_spec.get("references", {})
            .get(operation.get("reference"), {})
            .get("optional_reference")
            and self.task_spec["references"][operation["reference"]]["label"]
            not in labels
        }
        self.eligible_labels = {}
        for side, values in eligible_labels.items():
            operation = operations[side]
            role = (
                operation.get("tool")
                if operation["primitive"] == "Strike"
                else operation.get("object")
            )
            selector = self.task_spec.get("role_selectors", {}).get(role)
            self.eligible_labels[side] = self.binding_scene.select(values, selector)
        self.assignments = {
            side: values[0] for side, values in self.eligible_labels.items() if values
        }
        # Complete live inventory plus an explicit role selector can establish
        # absence. This differs from a missing mapping or unreadable metadata.
        self.absent_targets = {
            side for side, values in self.eligible_labels.items() if not values
        }

        def sensor_class(side, label):
            layout = self.binding_scene.layout
            kind = layout.instance_type_by_env[0].get(
                layout.get_instance_name(0, label)
            )
            if (
                kind in {"garment", "fluid"}
                and self.task_spec.get("measurement_policy") == "coarse_effect"
            ):
                return NativeUnverifiedContact
            return (
                NativeHolding
                if operations[side]["primitive"] in RETENTION_PRIMITIVES
                else NativeObjectContact
            )

        self.sensors = {
            side: {
                label: (sensor_class(side, label))(self.controller, label, side)
                for label in values
            }
            for side, values in self.eligible_labels.items()
        }
        for side, holders in self.sensors.items():
            for label, holder in holders.items():
                old = previous_sensors.get(side, {}).get(label)
                if isinstance(holder, NativeHolding) and isinstance(old, NativeHolding):
                    holder.previous = (
                        None if old.previous is None else old.previous.copy()
                    )
                    holder.stable, holder.last_time, holder.last_result = (
                        old.stable,
                        old.last_time,
                        old.last_result,
                    )
        self.controller.initial_interactions = {
            side: {label: sensor.observe() for label, sensor in sensors.items()}
            for side, sensors in self.sensors.items()
        }

    def _make_goal(self, side, operation, label):
        name = operation["primitive"]
        if (
            name
            in TOOL_PRIMITIVES
            | SCHEDULED_PRIMITIVES
            | PLACEMENT_PRIMITIVES
            | MOTION_PRIMITIVES
        ):
            spec = self.binding_scene.goal_spec(
                native_goal_spec(self.task_spec, operation), object_label=label
            )
            if spec.get("geometric_effect_only"):
                return NativeGeometryEffect(self.controller, label, name, spec)
            if name in TOOL_PRIMITIVES:
                return NativeToolGoal(self.controller, label, side, operation, spec)
            if name in SCHEDULED_PRIMITIVES:
                return NativeScheduledGoal(
                    self.controller,
                    label,
                    side,
                    operation,
                    spec,
                    self.call_limits[side],
                )
            if name in PLACEMENT_PRIMITIVES:
                return NativePlacementGoal(self.controller, label, side, name, spec)
            return NativeMotionGoal(self.controller, label, side, name, spec)
        return NativeJointGoal(self.controller, label, name, self.joint_specs[name])

    def _initialize_goals(
        self, operations, call_limits, previous_goals, previous_operations
    ):
        self.operation_goals = {}
        self.call_limits = call_limits or {}
        selected_labels = {}
        handover = None
        for side, operation in operations.items():
            name = operation["primitive"]
            if (
                side in getattr(self, "absent_targets", set())
                or side in getattr(self, "inapplicable_sides", set())
                or name == "Grasp"
            ):
                continue
            if name == "Handover":
                if handover is None:
                    handover = NativeHandoverGoal(
                        self.controller, operation, self.eligible_labels[side]
                    )
                self.operation_goals[side] = handover
                continue
            candidates = self.eligible_labels[side]
            old = previous_goals.get(side)
            unchanged = operation == previous_operations.get(side)
            # A measured target remains the target after a drop; selecting only
            # currently held objects would erase exactly those failure examples.
            previous_label = getattr(old, "label", None) if unchanged else None
            if previous_label in candidates:
                candidates = [previous_label]
            elif len(candidates) != 1:
                candidates = [
                    label
                    for label in candidates
                    if self.controller.initial_interactions[side][label].get("retained")
                    is True
                ]
            label = candidates[0] if len(candidates) == 1 else None
            selected_labels[side] = label
            if label is None:
                # Keep measurements for every eligible object. Bind when actual
                # control establishes identity; never choose by list order.
                self.operation_goals[side] = None
                continue
            monitor = self._make_goal(side, operation, label)
            if unchanged:
                restore_goal_history(monitor, old)
            self.operation_goals[side] = monitor
        selected = {value for value in selected_labels.values() if value is not None}
        if self.cooperative and len(selected) > 1:
            raise ValueError(
                "Cooperative operations require the same measured physical instance"
            )
        return selected_labels

    def _initialize_contacts(self, assignments, labels, previous_audit):
        manager, arms = self.controller.manager, self.controller.arms
        flat_holders = [
            h for holders in self.sensors.values() for h in holders.values()
        ]
        roots = [
            str(
                manager.robot_key[
                    manager.robot_list.index(arms[s][0])
                ].root_physx_view.prim_paths[0]
            )
            for s in assignments
        ]
        targets = [str(h.obj.prim_path) for h in flat_holders]
        count = getattr(self, "count", 0)
        self.count = count + 1
        self.audit = PhysicsContactAudit(
            self.controller,
            Path(self.config.task_config.save_dir) / "primitive" / str(count),
            contact_roots=roots,
            contact_targets=targets,
            ignore_table_contacts=not self.options.strict_contact_policy,
            witness_labels=sorted(labels),
        )
        self.controller.contact_audit = self.audit
        if (
            previous_audit is not None
            and previous_audit.static_witness
            and previous_audit.paths == self.audit.paths
            and previous_audit.filters == self.audit.filters
            and previous_audit.static_filters == self.audit.static_filters
            and previous_audit.dt == self.audit.dt
        ):
            # Same live world and sensor inventory: retain a real earlier
            # witness without importing its reward/collision counters.
            self.audit.static_witness = True
            self.audit.static_witness_source = previous_audit.static_witness_source
        # Independent arms may contact only their own instruction-bound object.
        from awam.adapters.robodojo.collision_contact_audit import (
            allowed_target_contact,
        )

        original_kind = self.audit.contact_kind
        permitted = [
            (robot_root, str(h.obj.prim_path))
            for robot_root, side in zip(roots, assignments)
            for h in self.sensors[side].values()
        ]
        self.audit.contact_kind = lambda body, other: (
            "instruction_contact"
            if any(allowed_target_contact(body, other, t, r) for r, t in permitted)
            else (
                "ignored_arm_table"
                if original_kind(body, other) == "ignored_arm_table"
                else "forbidden"
            )
        )

    def _check_entry_conditions(
        self, operations, selected_labels, previous_operations, previous_entry
    ):
        manager, arms = self.controller.manager, self.controller.arms
        self.entry_conditions = {}
        for side, operation in operations.items():
            name = operation["primitive"]
            if side in getattr(self, "absent_targets", set()) or side in getattr(
                self, "inapplicable_sides", set()
            ):
                self.entry_conditions[side] = False
                continue
            if (
                operation == previous_operations.get(side)
                and previous_entry.get(side) is True
            ):
                valid = True
            elif name == "Handover":
                giver = operation["giver_arm"]
                receiver = operation["receiver_arm"]
                held = any(
                    value.get("retained") is True
                    for value in self.controller.initial_interactions[giver].values()
                )
                receiver_root = str(
                    manager.robot_key[
                        manager.robot_list.index(arms[receiver][0])
                    ].root_physx_view.prim_paths[0]
                )
                receiver_views = [
                    view
                    for path, view in zip(self.audit.paths, self.audit.views)
                    if path.startswith(receiver_root + "/")
                    and path.rsplit("/", 1)[-1] in {"link7", "link8"}
                ]
                matrices = [
                    view.get_contact_force_matrix(dt=self.audit.dt)
                    for view in receiver_views
                ]
                empty = len(matrices) == 2 and all(
                    torch.isfinite(value).all()
                    and not bool((value.norm(dim=-1) > 1e-6).any())
                    for value in matrices
                )
                valid = held and empty
            elif name == "Twist":
                valid = self.operation_goals[side].goal.evaluate()
            elif name in RETENTION_PRIMITIVES - {"Grasp"}:
                label = selected_labels[side]
                valid = label is not None and (
                    self.controller.initial_interactions[side][label].get("retained")
                    is True
                )
            else:
                valid = True
            self.entry_conditions[side] = bool(valid)

    def _observe_outcome(self):
        self.interactions = {
            s: {label: h.observe() for label, h in holders.items()}
            for s, holders in self.sensors.items()
        }
        self.controller.interactions = self.interactions
        self.binding_scene.caught.update(
            label
            for holders in self.interactions.values()
            for label, value in holders.items()
            if value.get("retained") is True
        )
        lanes = {}
        for side in getattr(self, "absent_targets", set()):
            operation = self.operations[side]
            role = (
                operation.get("tool")
                if operation["primitive"] == "Strike"
                else operation.get("object")
            )
            selector = self.task_spec.get("role_selectors", {}).get(role)
            if self.binding_scene.select(self.candidate_labels[side], selector):
                # An object can enter on a conveyor during this very prefix.
                # No earlier no-target conclusion or contact allow-list may be
                # applied to that later world without new measurement views.
                self.outcome = primitive_outcome(
                    operation["primitive"],
                    dict(
                        source="native_executed_measurements",
                        hard_failure=None,
                        forbidden_collision=None,
                        interaction_formed=None,
                    ),
                )
                self.outcome["measurement"] = dict(target_appeared_during_prefix=True)
                return
        for side, operation in self.operations.items():
            holders = self.interactions[side]
            collision = bool(self.audit.forbidden_steps)
            if side in getattr(self, "inapplicable_sides", set()):
                lanes[side] = primitive_outcome(
                    operation["primitive"],
                    dict(
                        source="native_executed_measurements",
                        hard_failure=None,
                        forbidden_collision=None,
                        interaction_formed=None,
                    ),
                )
                lanes[side].update(
                    applicable=False,
                    inapplicable_reason="Declared optional reference absent in native layout",
                )
                continue
            if side in getattr(self, "absent_targets", set()):
                lanes[side] = primitive_outcome(
                    operation["primitive"],
                    dict(
                        source="native_executed_measurements",
                        hard_failure=True,
                        forbidden_collision=collision,
                        interaction_formed=False,
                    ),
                )
                lanes[side]["measurement"] = dict(
                    source="complete_native_scene_identity_inventory",
                    target_absent=True,
                    operation=operation,
                )
                continue
            if operation["primitive"] == "Grasp":
                values = [h["retained"] for h in holders.values()]
                held = (
                    True
                    if any(v is True for v in values)
                    else (False if all(v is False for v in values) else None)
                )
                lanes[side] = primitive_outcome(
                    "Grasp",
                    dict(
                        source="native_executed_measurements",
                        control_retained=held,
                        hard_failure=False,
                        forbidden_collision=collision,
                        interaction_formed=held,
                    ),
                )
            else:
                monitor = self.operation_goals[side]
                if monitor is None:
                    controlled = [
                        label
                        for label, value in holders.items()
                        if value.get("retained") is True
                    ]
                    if len(controlled) == 1:
                        monitor = self._make_goal(side, operation, controlled[0])
                        self.operation_goals[side] = monitor
                    else:
                        name = operation["primitive"]
                        necessary = {
                            "Carry": "control_retained",
                            "Hold": "control_retained",
                            "Insert": "insertion_control_valid",
                            "Pour": "source_control_valid",
                            "Place": "released",
                            "place_precise": "released",
                            "Use_tool": "tool_control_valid",
                            "Strike": "tool_control_valid",
                        }.get(name)
                        facts = dict(
                            source="native_executed_measurements",
                            hard_failure=False,
                            forbidden_collision=collision,
                            interaction_formed=(
                                bool(controlled) if name in {"Carry", "Hold"} else None
                            ),
                        )
                        if necessary and not controlled:
                            facts[necessary] = False
                        lanes[side] = primitive_outcome(name, facts)
                        lanes[side]["measurement"] = dict(
                            target_identity_pending=True,
                            controlled_candidates=controlled,
                        )
                        continue
                if operation["primitive"] == "Handover":
                    lanes[side] = monitor.observe(collision=collision)
                    continue
                if (
                    operation["primitive"]
                    in PLACEMENT_PRIMITIVES | SCHEDULED_PRIMITIVES | TOOL_PRIMITIVES
                ):
                    lanes[side] = monitor.observe(
                        holding=holders[monitor.label], collision=collision
                    )
                    facts = lanes[side].get("facts", {})
                    if operation["primitive"] in PLACEMENT_PRIMITIVES and all(
                        facts.get(key) is True
                        for key in (
                            "released",
                            "supported",
                            "settled",
                            "at_destination",
                        )
                    ):
                        self.binding_scene.placed.add(monitor.label)
                    continue
                selected = holders[monitor.label]
                contact = any(f > 1e-6 for f in selected["finger_contact_forces"])
                extra = (
                    {"retained": selected["retained"]}
                    if operation["primitive"] in ("Insert", "Carry", "Hold")
                    else {}
                )
                lanes[side] = monitor.observe(
                    contact=contact, collision=collision, **extra
                )
        if (
            getattr(self.audit, "unobserved_particle_labels", [])
            and not self.audit.forbidden_steps
        ):
            # A rigid contact matrix cannot establish absence of particle
            # collisions. Preserve measured interaction and explicit failures,
            # but never publish a collision-free success from missing evidence.
            for side, lane in lanes.items():
                facts = {**lane["facts"], "forbidden_collision": None}
                revised = primitive_outcome(self.operations[side]["primitive"], facts)
                if "measurement" in lane:
                    revised["measurement"] = lane["measurement"]
                lanes[side] = revised
        self.outcome = combine_outcomes(lanes) if lanes else None
        if self.cooperative:
            identities = {
                getattr(monitor, "label", None)
                for monitor in self.operation_goals.values()
                if monitor is not None and hasattr(monitor, "label")
            }
            if len(identities) > 1:
                name = next(iter(self.operations.values()))["primitive"]
                self.outcome = primitive_outcome(
                    name,
                    dict(
                        source="native_executed_measurements",
                        hard_failure=True,
                        forbidden_collision=bool(self.audit.forbidden_steps),
                        interaction_formed=True,
                    ),
                )
                self.outcome["identity_conflict"] = True
        if (
            self.outcome is not None
            and self.task_spec.get("measurement_policy") == "coarse_effect"
        ):
            self.outcome = apply_measurement_policy(
                self.outcome,
                independent_effect=True,
                collision_verified=bool(getattr(self.audit, "static_witness", False))
                and not getattr(self.audit, "unobserved_particle_labels", []),
                contact_verified=bool(getattr(self.audit, "static_witness", False))
                or bool(getattr(self.audit, "positive_steps", 0)),
            )

        if (
            self.operations
            and all(op["primitive"] == "Grasp" for op in self.operations.values())
            and self.outcome["result"] == "success"
            and not (
                cooperative_grasp_satisfied(self.interactions)
                if self.cooperative
                else independent_grasp_satisfied(
                    self.interactions, self.assignments, self.eligible_labels
                )
            )
        ):
            self.outcome = primitive_outcome(
                "Grasp",
                dict(
                    source="native_executed_measurements",
                    control_retained=False,
                    hard_failure=True,
                    forbidden_collision=(
                        collision if self.outcome["mask"][3] else None
                    ),
                    interaction_formed=True,
                ),
            )
            self.outcome["identity_conflict"] = True
