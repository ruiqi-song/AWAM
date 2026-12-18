"""Native Primitive RPC service; CLI startup and policy decisions live elsewhere."""

import time
import numpy as np
from robots.robodojo.env_facade import RoboDojoEnvFacade
from awam.execution.robodojo_codec import wam_to_rpent_action
from awam.simulation.environments.robodojo import native_observation_to_wam
from awam.adapters.robodojo.physical_evidence import (
    NativeHolding,
)
from awam.adapters.robodojo.primitive_outcomes import (
    NativeScheduledGoal,
    MOTION_PRIMITIVES,
    PLACEMENT_PRIMITIVES,
    SCHEDULED_PRIMITIVES,
    TOOL_PRIMITIVES,
    RETENTION_PRIMITIVES,
)
from awam.adapters.robodojo.native_bindings import (
    resolve_native_binding,
)
import torch


from awam.adapters.robodojo.physical_observer import NativePhysicalObserver


def coarse_task_reward(before, after):
    """Read-only official score delta; task success is never a Primitive label."""
    scores = np.asarray([before["score"], after["score"]], dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Finite official progress scores required")
    reward = float(np.clip((scores[1] - scores[0]) / 100.0, -1.0, 1.0))
    if after["success"] and not before["success"]:
        reward = max(reward, 1.0)
    elif after["terminated"] and not after["success"] and not after["truncated"]:
        reward = -1.0
    return reward


def training_outcome(outcome, before, after, *, labels_verified):
    """Prefer bound Primitive reward; coarse task signals never label PHead."""
    if outcome is not None and outcome.get("applicable") is False:
        return dict(
            outcome, reward_source="not_applicable", reward=None, reward_verified=False
        )
    if outcome is not None and outcome["reward_verified"] and labels_verified:
        return dict(outcome, reward_source="native_primitive")
    if outcome is not None and outcome.get("effect_verified") and labels_verified:
        return dict(
            outcome,
            reward=outcome["effect_reward"],
            reward_verified=True,
            reward_source="native_geometric_effect",
        )
    physical = outcome or dict(
        schema="robodojo-primitive-outcome/v1",
        primitive="composition",
        result="unverified",
        target=[0.0] * 5,
        mask=[False] * 5,
    )
    result = dict(
        physical,
        reward=coarse_task_reward(before, after),
        reward_verified=True,
        reward_source="official_task_progress",
        task_progress=after,
    )
    if not labels_verified:
        result["mask"] = [False] * 5
    return result


def execution_transition(
    outcome,
    *,
    boundary,
    measurement_error=False,
    forbidden_contact=False,
    native_terminated=False,
    budget_exhausted=False,
    schedule_complete=False,
):
    """Score completion at the call boundary, preserving native safety stops.

    Transient success inside a 28-row call must not hide a later collision or
    pay repeated success rewards. Unknown measurements retain an unknown reward.
    Simulator-budget exhaustion is a truncation, not a terminal GAE target.
    """
    result = (outcome or {}).get("result")
    priorities = (
        ("measurement_error", measurement_error),
        ("forbidden_contact", forbidden_contact),
        ("native_termination", native_terminated),
        ("simulator_budget", budget_exhausted),
        ("primitive_success", boundary and result == "success"),
        (
            "geometric_effect_reached",
            boundary
            and outcome is not None
            and outcome.get("effect_verified")
            and outcome.get("effect_reward", 0) > 0,
        ),
        ("primitive_failure", boundary and result == "failure"),
        ("operation_schedule_complete", boundary and schedule_complete),
    )
    reason = next((name for name, active in priorities if active), None)
    reward = outcome["reward"] if outcome is not None else None
    if reward is None and outcome is not None and outcome.get("effect_verified"):
        reward = outcome["effect_reward"]
    if reward is not None and not boundary and reason is None:
        reward = 0.0
    return reason, reward, reason is not None and reason != "simulator_budget"


class PrimitiveEnvironment(NativePhysicalObserver, RoboDojoEnvFacade):
    def __init__(self, agent, options, config, *, root, task_spec):
        self.agent = agent
        self.options = options
        self.config = config
        self.root = root
        self.task_spec = task_spec
        self.joint_specs = task_spec.get("joint_goals", {})
        self.released_catalog = None
        super().__init__(agent)

    def released_condition(self, condition_id):
        if self.released_catalog is None:
            from awam.adapters.robodojo.catalog import load_memory_conditions

            self.released_catalog = load_memory_conditions(
                self.root / "train_awam/data/prior_memory_robodojo", self.options.task
            )
        matches = [
            condition
            for condition in self.released_catalog
            if condition.released_step_id == condition_id
        ]
        if len(matches) != 1:
            raise ValueError("Released scheduled condition unavailable")
        return matches[0]

    audit = None

    def capabilities(self):
        import os

        return dict(
            server_id=f"{os.getpid()}:{self.options.port}",
            primitives=sorted(
                {
                    "Grasp",
                    "Handover",
                    *self.joint_specs,
                    *MOTION_PRIMITIVES,
                    *PLACEMENT_PRIMITIVES,
                    *SCHEDULED_PRIMITIVES,
                    *TOOL_PRIMITIVES,
                }
            ),
            scope="reader implementations; each instruction requires a private task binding",
            cooperative=True,
            strict_contact_policy=self.options.strict_contact_policy,
            snapshot_scope="episode_initial_state",
            state_schema="native_body_state/v2",
        )

    def _register_rpc(self):
        super()._register_rpc()
        self._rpc.update(
            {
                "primitive.begin": self.begin,
                "primitive.execute": self.execute,
                "primitive.finish": self.finish,
                "primitive.abort": self.abort,
                "primitive.capabilities": self.capabilities,
                "primitive.record_state": self.record_state,
                "primitive.observe_bindings": self.observe_bindings,
            }
        )

    def observe_bindings(self, bindings):
        """Rebuild measured retention history during exact command replay.

        No actions, rendering, reward binding, or task state changes. The
        prefix's real elapsed physics establishes stability; repeated reads
        at one instant cannot create it.
        """
        if not getattr(self, "measurement_only", False) or self.audit is None:
            raise ValueError("Observers require an initialized measurement-only world")
        if not isinstance(bindings, list) or not bindings:
            raise ValueError("Explicit released observer bindings required")
        selected = set()
        for binding in bindings:
            condition = (
                self.released_condition(binding["condition_id"])
                if binding.get("condition_id")
                else None
            )
            expected = resolve_native_binding(
                binding["composition"],
                self.task_spec,
                condition=condition,
                catalog=self.released_catalog or (),
            )
            if binding != expected:
                raise ValueError(
                    "Observer binding differs from released native binding"
                )
            for side, operation in binding["operations"].items():
                if operation["primitive"] in RETENTION_PRIMITIVES:
                    selected.update(
                        (side, label) for label in binding["eligible_labels"][side]
                    )
        if getattr(self, "passive_sensors", None):
            raise ValueError("Replay observers are installed once per fresh world")
        self.passive_sensors = {}
        for side, label in sorted(selected):
            sensor = NativeHolding(self.controller, label, side)
            sensor.observe()
            self.passive_sensors.setdefault(side, {})[label] = sensor
        return dict(observed_targets=len(selected), executed_rows=0)

    def begin(
        self,
        assignments,
        eligible_labels=None,
        native_reset=False,
        continue_world=False,
        operations=None,
        composition=None,
        condition_id=None,
        call_limits=None,
        measurement_only=False,
        coarse_reward=False,
    ):
        if any(
            type(flag) is not bool
            for flag in (native_reset, continue_world, measurement_only, coarse_reward)
        ):
            raise ValueError("Native mode flags must be explicit booleans")
        if operations is None:
            raise ValueError("Explicit Primitive operations required")
        if measurement_only and (operations or assignments or composition):
            raise ValueError("World recording cannot declare operation targets")
        self.measurement_only = bool(measurement_only)
        self.coarse_reward = bool(coarse_reward)
        if not (native_reset or continue_world):
            raise ValueError("Fresh native reset or same-world continuation required")
        if native_reset and continue_world:
            raise ValueError("Conflicting native reset modes")
        previous_sensors = (
            {
                side: {
                    **getattr(self, "sensors", {}).get(side, {}),
                    **getattr(self, "passive_sensors", {}).get(side, {}),
                }
                for side in ("left", "right")
            }
            if continue_world
            else {}
        )
        if not continue_world:
            self.passive_sensors = {}
            self.binding_scene = None
        previous_commands = (
            self.controller.commands
            if continue_world and hasattr(self, "controller")
            else []
        )
        previous_operations = getattr(self, "operations", {}) if continue_world else {}
        previous_goals = getattr(self, "operation_goals", {}) if continue_world else {}
        previous_calls = getattr(self, "operation_calls", {}) if continue_world else {}
        previous_rows = getattr(self, "replay_rows", {}) if continue_world else {}
        previous_entry = getattr(self, "entry_conditions", {}) if continue_world else {}
        previous_audit = (
            (self.audit or getattr(self, "last_audit", None))
            if continue_world
            else None
        )
        if self.audit is not None:
            if not continue_world:
                raise ValueError("Finish previous Primitive first")
            self.abort()
        condition = (
            self.released_condition(condition_id) if condition_id is not None else None
        )
        expected = (
            dict(assignments={}, eligible_labels={}, operations={}, composition={})
            if measurement_only
            else resolve_native_binding(
                composition or operations,
                self.task_spec,
                condition=condition,
                catalog=self.released_catalog or (),
            )
        )
        if (
            assignments != expected["assignments"]
            or eligible_labels != expected["eligible_labels"]
            or operations != expected["operations"]
            or (call_limits or {}) != expected.get("call_limits", {})
        ):
            raise ValueError(
                "Native assignments differ from the instruction-bound private binding"
            )
        self.operations = operations
        self.operation_calls = {
            side: (
                previous_calls.get(side, 0)
                if op == previous_operations.get(side)
                else 0
            )
            for side, op in operations.items()
        }
        self.replay_rows = {
            side: (
                previous_rows.get(side, 0) if op == previous_operations.get(side) else 0
            )
            for side, op in operations.items()
        }
        self.cooperative = "dual_arm" in expected["composition"]
        # Prevent concurrent sampler requests; one facade owns one candidate.
        started = time.monotonic()
        print("primitive.begin: resetting native scene", flush=True)
        if native_reset and hasattr(self, "count"):
            raise ValueError(
                "Native-prefix reconstruction requires a fresh server/world"
            )
        if continue_world:
            if not hasattr(self, "controller"):
                raise ValueError("No native world to continue")
            observation = self.agent.get_obs()
        else:
            observation = self.agent.reset_episode()
        reset_seconds = time.monotonic() - started
        print(
            f"primitive.begin: scene reset in {reset_seconds:.1f}s; constructing measurement views",
            flush=True,
        )
        _, labels = self._create_controller(previous_commands)
        self._initialize_sensors(
            assignments, eligible_labels, labels, operations, previous_sensors
        )
        selected_labels = self._initialize_goals(
            operations, call_limits, previous_goals, previous_operations
        )
        self._initialize_contacts(assignments, labels, previous_audit)
        self._check_entry_conditions(
            operations, selected_labels, previous_operations, previous_entry
        )
        self.interactions = {}
        self.outcome = None
        self.terminal = False
        self.termination_reason = None
        self.replay_chunk_rows = 0
        observation = self.agent.get_obs()
        print(
            f"primitive.begin: native measurement ready in {time.monotonic()-started:.1f}s",
            flush=True,
        )
        return dict(
            observation=native_observation_to_wam(observation),
            applicable=not bool(self.inapplicable_sides),
            inapplicable_sides=sorted(self.inapplicable_sides),
            state=self.measure_state(),
            entry_conditions=self.entry_conditions,
            reset_anchor_policy=(
                "native_task_reset" if native_reset else "continued_native_world"
            ),
            native_audit_directory=str(self.audit.output.resolve()),
            timings=dict(
                scene_reset_seconds=reset_seconds,
                measurement_setup_seconds=time.monotonic() - started - reset_seconds,
            ),
        )

    def measure_state(self):
        manager = self.controller.manager
        arms = self.controller.arms
        from awam.execution.robodojo_codec import native_to_wam

        registry = self.controller.native_body_registry
        import omni.usd
        from pxr import UsdGeom, Usd

        stage = omni.usd.get_context().get_stage()
        # Fixed geometry has no native rigid-body pose. Keep its authored
        # collider transforms separate from measured PhysX body dynamics.
        static_geometry = {}
        for path in self.audit.static_filters:
            if registry.canonical_body(path) is not None:
                continue
            prim = stage.GetPrimAtPath(path)
            transform = np.asarray(
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
            )
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError("Invalid fixed collider transform: " + path)
            static_geometry[path] = transform.tolist()
        return dict(
            body_poses=registry.snapshot(),
            body_velocities=registry.velocities(),
            semantic_body_frames={
                name: matrix.tolist()
                for name, matrix in registry.semantic_frames.items()
            },
            joints=native_to_wam(self.agent.env.get_obs()).tolist(),
            static_geometry=dict(
                source="usd_fixed_collider_transforms", transforms=static_geometry
            ),
            robot_velocity={
                side: manager.robot_key[manager.robot_list.index(arms[side][0])]
                .data.joint_vel[0]
                .detach()
                .cpu()
                .tolist()
                for side in arms
            },
        )

    def record_state(self):
        if self.audit is None:
            raise ValueError("Native measurement views required")

        def value(x):
            if hasattr(x, "detach"):
                return x.detach().cpu().tolist()
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, np.generic):
                return x.item()
            if isinstance(x, dict):
                return {str(k): value(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [value(v) for v in x]
            if x is None or type(x) in (str, bool, int, float):
                return x
            if callable(x):
                return "callable:" + x.__module__ + "." + x.__qualname__
            raise ValueError("Uncaptured native task state type: " + type(x).__name__)

        state = self.measure_state()
        cameras = self.agent.env.camera_manager
        geometry = {}
        for index, name in enumerate(cameras.camera_names[0]):
            matrices = dict(
                intrinsic_matrix=np.asarray(cameras.get_camera_intrinsics(index, 0)),
                extrinsic_matrix=np.asarray(cameras.get_camera_extrinsics(index, 0)),
            )
            if any(
                not np.isfinite(matrix).all() or matrix.size == 0
                for matrix in matrices.values()
            ):
                raise ValueError("Invalid native camera geometry: " + name)
            geometry[name] = value(matrices)
        state["camera_geometry"] = geometry
        state["articulation_state"] = {}
        state["unverified_fields"] = []
        layout = self.agent.env.scene_manager.layout_manager
        for label in layout.get_labels_by_prefix(0, ""):
            obj = layout.get_scene_object(0, layout.get_instance_name(0, label))
            if getattr(obj, "_cloth_prim_view", None) is not None or callable(
                getattr(obj, "get_particle_positions", None)
            ):
                # Rigid snapshots cannot certify particle dynamics or contact.
                # Keep actual execution, but do not admit an incomplete MDP state.
                state["unverified_fields"].append(
                    label + ":particle_dynamics_and_contacts"
                )
            view = getattr(obj, "_articulation_view", None)
            if view is not None:
                state["articulation_state"][label] = value(
                    dict(
                        positions=view._physics_view.get_dof_positions()[0],
                        velocities=view._physics_view.get_dof_velocities()[0],
                    )
                )
        audit = self.audit
        forces = torch.cat(
            [v.get_contact_force_matrix(dt=audit.dt) for v in audit.views], dim=0
        )
        if (
            forces.shape != (len(audit.paths), len(audit.filters), 3)
            or not torch.isfinite(forces).all()
        ):
            raise ValueError("Invalid native contact snapshot")
        contacts = {
            body: {
                other: forces[i, j].cpu().tolist()
                for j, other in enumerate(audit.filters)
            }
            for i, body in enumerate(audit.paths)
        }
        observable = audit.static_witness or any(
            bool((v.get_contact_force_matrix(dt=audit.dt).norm(dim=-1) > 1e-6).any())
            for v in audit.static_views
        )
        rm = self.agent.env.reward_manager
        from train_awam.post_training.robodojo.primitive_records import (
            declared_task_attributes,
        )

        state.update(
            action_rows=int(self.agent.env.take_action_cnt[0]),
            contacts=contacts,
            contact_observable=bool(observable),
            task_state=value(
                dict(
                    success=self.agent.env.success,
                    end_flag=self.agent.env.end_flag,
                    step_limit=int(self.agent.env.step_lim),
                    reward={
                        k: v
                        for k, v in vars(rm).items()
                        if k not in ("env", "func_parser")
                    },
                    predicates={
                        k: v
                        for k, v in vars(rm.func_parser).items()
                        if k not in ("env", "layout_manager", "robot_manager")
                    },
                    task_attributes={
                        name: dict(
                            present=hasattr(self.agent.env, name),
                            value=getattr(self.agent.env, name, None),
                        )
                        for name in declared_task_attributes(type(self.agent.env))
                    },
                    controls=self.agent.env.robot_manager.control_manager.prev_control,
                )
            ),
        )
        return state

    def execute(self, commands, replay_prefix=False):
        if self.audit is None or (self.terminal and not replay_prefix):
            raise ValueError("No active Primitive")
        if not replay_prefix and getattr(self, "inapplicable_sides", set()):
            raise ValueError("Condition not applicable to this native layout")
        if (
            not replay_prefix
            and not self.coarse_reward
            and not all(self.entry_conditions.values())
        ):
            raise ValueError(
                "Operation prerequisites are not established in this native world"
            )
        commands = np.asarray(commands, float)
        if (
            commands.ndim != 2
            or commands.shape[1] != 14
            or not 1 <= len(commands) <= 32
            or not np.isfinite(commands).all()
        ):
            raise ValueError("Finite bounded Nx14 commands required")
        rows = 0
        physics_start = self.audit.count
        forbidden_start = self.audit.forbidden_steps
        rewards = []
        features = []
        terminals = []
        from train_awam.post_training.critic import observation_features

        def task_snapshot():
            status = self.agent.get_status()
            return dict(
                status, score=float(self.agent.env.reward_manager.get_score()[0])
            )

        coarse = self.coarse_reward and not replay_prefix
        previous_task = task_snapshot() if coarse else None
        for row in commands:
            features.append(
                observation_features(
                    native_observation_to_wam(self.agent.get_obs())
                ).tolist()
            )
            self.controller.commands.append(row.copy())
            self.agent.step_native(wam_to_rpent_action(row))
            rows += 1
            if replay_prefix and self.measurement_only and not self.passive_sensors:
                self.binding_scene.caught_history_complete = False
            for sensors in self.passive_sensors.values():
                for label, sensor in sensors.items():
                    if sensor.observe().get("retained") is True:
                        self.binding_scene.caught.add(label)
            if replay_prefix:
                self.replay_chunk_rows = (self.replay_chunk_rows + 1) % 28
            if not self.audit.error and not self.audit.forbidden_steps:
                for side, operation in self.operations.items():
                    if operation["primitive"] not in SCHEDULED_PRIMITIVES:
                        continue
                    if replay_prefix:
                        self.replay_rows[side] += 1
                        if self.replay_rows[side] == 28:
                            self.operation_calls[side] += 1
                            self.replay_rows[side] = 0
                    elif rows == 28 and len(commands) == 28:
                        self.operation_calls[side] += 1
            self._observe_outcome()
            status = self.agent.get_status()
            self.termination_reason, reward, terminated = execution_transition(
                self.outcome,
                boundary=(self.replay_chunk_rows == 0 if replay_prefix else rows == 28),
                measurement_error=bool(self.audit.error),
                forbidden_contact=bool(self.audit.forbidden_steps)
                and not self.measurement_only,
                native_terminated=bool(status["terminated"])
                and not bool(status.get("truncated", False)),
                budget_exhausted=self.agent.env.take_action_cnt[0]
                >= self.agent.env.step_lim,
                schedule_complete=any(
                    isinstance(goal, NativeScheduledGoal) and goal.complete
                    for goal in self.operation_goals.values()
                ),
            )
            if coarse:
                current_task = task_snapshot()
                self.outcome = training_outcome(
                    self.outcome,
                    previous_task,
                    current_task,
                    labels_verified=bool(
                        (
                            self.audit.static_witness
                            or self.task_spec.get("measurement_policy")
                            == "coarse_effect"
                        )
                        and not self.audit.error
                        and not self.measurement_only
                    ),
                )
                if self.outcome["reward_source"] in {
                    "official_task_progress",
                    "native_geometric_effect",
                }:
                    reward = self.outcome["reward"]
                    if (
                        self.outcome["reward_source"] == "native_geometric_effect"
                        and rows != 28
                    ):
                        reward = 0.0
                previous_task = current_task
            self.terminal = self.termination_reason is not None
            rewards.append(reward)
            terminals.append(terminated)
            if self.terminal and (
                not replay_prefix
                or self.termination_reason
                in ("native_termination", "simulator_budget", "measurement_error")
            ):
                break
        return dict(
            observation=native_observation_to_wam(self.agent.get_obs()),
            executed_rows=rows,
            terminal=self.terminal,
            termination_reason=self.termination_reason,
            rewards=rewards,
            critic_features=features,
            terminated=terminals,
            interaction_evidence=self.interactions,
            forbidden_steps=self.audit.forbidden_steps,
            physics_step_begin=physics_start,
            physics_step_end=self.audit.count,
            forbidden_step_begin=forbidden_start,
            forbidden_step_end=self.audit.forbidden_steps,
            physics_steps=self.audit.count,
            static_contact_witness=self.audit.static_witness,
            audit_error=self.audit.error,
            outcome=self.outcome,
        )

    def finish(self):
        if self.audit is None:
            raise ValueError("No active Primitive")
        self.last_audit = self.audit
        safety = self.audit.close()
        self.audit = None
        safety["scope"] = (
            "robot_scene_and_self_contacts; payload_environment_not_certified"
        )
        verified = (
            self.outcome is not None
            and safety["complete_substep_coverage"]
            and safety["static_contact_witness"]
            and safety["error"] is None
        )
        if self.coarse_reward and self.outcome is not None:
            verified = bool(self.outcome.get("reward_verified"))
        if self.outcome is None:
            return dict(
                verified=False,
                success=False,
                reward=None,
                safety=safety,
                interaction_evidence=self.interactions,
            )
        return dict(
            verified=verified,
            success=verified and self.outcome["result"] == "success",
            reward=self.outcome["reward"] if verified else None,
            outcome=self.outcome,
            safety=safety,
            interaction_evidence=self.interactions,
        )

    def abort(self):
        if self.audit is not None:
            self.audit.close()
            self.audit = None
        return dict(aborted=True)
