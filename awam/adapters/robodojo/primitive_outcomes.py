"""RoboDojo outcome labels from explicit measured facts, with unknown masks.

This is the label contract, not a simulator or a task-success proxy. Native
adapters supply operation-specific facts; an absent reader remains unknown.
Pour/Twist schedule completion never substitutes for their physical effect.
"""

import itertools
import numpy as np
from awam.adapters.robodojo.native_body_registry import (
    pose_matrix,
    native_object_bodies,
)
from awam.adapters.robodojo.physical_evidence import (
    NativeBodyContact,
    NativeHeadSeparation,
    finger_clearance,
)
from awam.contracts.robodojo import REQUIRED


COMPLETION_FACTS = {
    "Grasp": ("control_retained",),
    "Carry": ("control_retained", "arrived"),
    "Hold": ("control_retained", "responsibility_ended"),
    "Handover": ("receiver_retained", "giver_released", "effectors_separated"),
    "Place": ("released", "supported", "settled", "at_destination"),
    "place_precise": ("released", "supported", "settled", "at_destination", "aligned"),
    "Close": ("articulation_closed",),
    "Pour": (
        "source_control_valid",
        "transfer_observed",
        "operation_schedule_complete",
    ),
    "Twist": (
        "engagement_valid",
        "directed_rotation_observed",
        "operation_schedule_complete",
    ),
    "Press": ("press_goal_reached",),
    "Push": ("target_contact_observed", "push_goal_reached"),
    "Strike": ("tool_control_valid", "target_impact_observed", "strike_goal_reached"),
    "Insert": ("insertion_control_valid", "seated"),
    "Use_tool": (
        "tool_control_valid",
        "target_interaction_observed",
        "tool_effect_reached",
    ),
    "operate_device": ("device_interaction_observed", "device_goal_reached"),
}
assert set(COMPLETION_FACTS) == set(REQUIRED) | {"place_precise"}


def primitive_outcome(primitive, facts):
    """Build eligible five-label targets without turning unknown facts into 0.

    hard_failure is an observed operation-specific loss of prerequisite or
    failed ended attempt, not lack of progress. Collision facts are scoped to
    the explicitly declared native monitoring policy by the evidence producer.
    """
    if primitive not in COMPLETION_FACTS:
        raise ValueError("Unsupported RoboDojo Primitive: " + str(primitive))
    if facts.get("source") != "native_executed_measurements":
        raise ValueError(
            "Executed native measurements required, not annotations/predictions"
        )
    names = (
        *COMPLETION_FACTS[primitive],
        "hard_failure",
        "forbidden_collision",
        "interaction_formed",
    )
    for name in names:
        if facts.get(name) is not None and type(facts[name]) is not bool:
            raise ValueError("Measured fact must be bool or unknown: " + name)
    target = [0.0, 0.0, 0.0, 0.0, 0.0]
    mask = [False] * 5
    collision = facts.get("forbidden_collision")
    failure = facts.get("hard_failure")
    # These are ended, observed unsuccessful attempts, not ongoing progress.
    if primitive in ("Place", "place_precise") and facts.get("released") is True:
        if facts.get("at_destination") is False or (
            primitive == "place_precise" and facts.get("aligned") is False
        ):
            failure = True
    # A receiver not yet meeting temporal retention is ongoing transfer, not
    # proof of a drop. The native producer must observe an actual loss and
    # supply hard_failure; lack of confirmed control cannot manufacture it.
    required = (
        COMPLETION_FACTS["Place"]
        if primitive == "place_precise" and facts.get("coarse_placement") is True
        else COMPLETION_FACTS[primitive]
    )
    missing = [name for name in required if facts.get(name) is None]
    if failure is True or collision is True:
        target[2] = 1.0
        mask[:3] = [True] * 3
        result = "failure"
    elif (
        failure is False
        and (
            collision is False or facts.get("collision_independent_completion") is True
        )
        and not missing
    ):
        success = all(facts[name] for name in required)
        target[0 if success else 1] = 1.0
        mask[:3] = [True] * 3
        result = "success" if success else "intermediate"
    else:
        result = "unverified"
    for index, name in ((3, "forbidden_collision"), (4, "interaction_formed")):
        if facts.get(name) is not None:
            target[index] = float(facts[name])
            mask[index] = True
    reward = {"success": 1.0, "intermediate": 0.0, "failure": -1.0}.get(result)
    outcome = dict(
        schema="robodojo-primitive-outcome/v1",
        primitive=primitive,
        result=result,
        target=target,
        mask=mask,
        reward=reward,
        reward_verified=reward is not None,
        missing_completion_facts=missing,
        evidence_source=facts["source"],
        facts=dict(facts),
    )
    effect = facts.get("geometric_effect_reached")
    if type(effect) is bool:
        delta = float(facts.get("geometric_effect_delta", float(effect)))
        if not np.isfinite(delta) or not -1 <= delta <= 1:
            raise ValueError("Finite bounded measured geometric effect delta required")
        outcome.update(
            effect_reward=-1.0 if result == "failure" else delta,
            effect_verified=True,
        )
    if facts.get("collision_independent_completion") is True:
        outcome["label_scope"] = "primitive_effect; collision separately masked"
    return outcome


def apply_measurement_policy(
    outcome, *, independent_effect, collision_verified, contact_verified
):
    """Keep independent measurements when a contact channel is unavailable."""
    if "lanes" in outcome:
        return combine_outcomes(
            {
                side: apply_measurement_policy(
                    lane,
                    independent_effect=independent_effect,
                    collision_verified=collision_verified,
                    contact_verified=contact_verified,
                )
                for side, lane in outcome["lanes"].items()
            }
        )
    facts = dict(outcome["facts"])
    if not collision_verified and facts.get("forbidden_collision") is not True:
        facts["forbidden_collision"] = None
    if not contact_verified and facts.get("interaction_formed") is False:
        facts["interaction_formed"] = None
    if not contact_verified:
        if facts.get("hard_failure") is True and any(
            facts.get(name) is False
            for name in (
                "control_retained",
                "source_control_valid",
                "tool_control_valid",
                "insertion_control_valid",
                "receiver_retained",
            )
        ):
            # Loss inferred solely from a silent contact channel is unknown.
            # An observed collision or geometric placement failure still wins.
            facts["hard_failure"] = None
        for name in (
            "control_retained",
            "source_control_valid",
            "tool_control_valid",
            "insertion_control_valid",
            "receiver_retained",
            "giver_released",
            "released",
            "supported",
            "settled",
            "engagement_valid",
            "target_contact_observed",
            "target_interaction_observed",
            "target_impact_observed",
            "device_interaction_observed",
        ):
            if facts.get(name) is False:
                facts[name] = None
    if independent_effect:
        facts["collision_independent_completion"] = True
    revised = primitive_outcome(outcome["primitive"], facts)
    for key in ("measurement", "applicable", "inapplicable_reason"):
        if key in outcome:
            revised[key] = outcome[key]
    return revised


def combine_outcomes(lanes):
    """One complete bimanual invocation; never borrow a peer's success label."""
    if not lanes:
        raise ValueError("Actual operation lane outcomes required")
    rows = list(lanes.values())
    if any(r.get("schema") != "robodojo-primitive-outcome/v1" for r in rows):
        raise ValueError("Native Primitive outcomes required")
    target = [0.0] * 5
    mask = [False] * 5
    if any(r["result"] == "failure" for r in rows):
        target[2] = 1.0
        mask[:3] = [True] * 3
        result = "failure"
    elif all(r["reward_verified"] for r in rows):
        success = all(r["result"] == "success" for r in rows)
        target[0 if success else 1] = 1.0
        mask[:3] = [True] * 3
        result = "success" if success else "intermediate"
    else:
        result = "unverified"
    for index in (3, 4):
        if any(r["mask"][index] and r["target"][index] == 1.0 for r in rows):
            target[index] = 1.0
            mask[index] = True
        elif all(r["mask"][index] for r in rows):
            mask[index] = True
    reward = {"success": 1.0, "intermediate": 0.0, "failure": -1.0}.get(result)
    combined = dict(
        schema="robodojo-primitive-outcome/v1",
        primitive="composition",
        result=result,
        target=target,
        mask=mask,
        reward=reward,
        reward_verified=reward is not None,
        lanes=lanes,
    )
    if any(r.get("label_scope") for r in rows):
        combined["label_scope"] = "primitive_effect; collision separately masked"
    if any(r.get("applicable") is False for r in rows):
        combined.update(
            applicable=False,
            result="not_applicable",
            reward=None,
            reward_verified=False,
            mask=[False] * 5,
        )
    if all(r.get("effect_verified") for r in rows):
        combined.update(
            effect_verified=True, effect_reward=min(r["effect_reward"] for r in rows)
        )
    return combined


MOTION_PRIMITIVES = frozenset({"Push", "Insert", "Carry", "Hold"})

PLACEMENT_PRIMITIVES = frozenset({"Place", "place_precise"})

SCHEDULED_PRIMITIVES = frozenset({"Pour", "Twist"})

TOOL_PRIMITIVES = frozenset({"Strike", "Use_tool"})

RETENTION_PRIMITIVES = (
    frozenset({"Grasp", "Handover", "Insert", "Carry", "Hold"})
    | PLACEMENT_PRIMITIVES
    | SCHEDULED_PRIMITIVES
    | TOOL_PRIMITIVES
)


class NativeJointGoal:
    """Read actual PhysX articulation coordinates; no writes to official rewards.

    Thresholds/tags are task-bound in native_bindings.yaml and originate in the
    official task predicates. Press counts measured down/return cycles, not calls.
    """

    history_fields = ("last_time", "down", "cycles", "contact", "armed")

    def __init__(self, controller, label, primitive, spec):
        import numpy as np

        self.controller, self.label, self.primitive = controller, label, primitive
        self.spec = dict(spec)
        self.last_time = None
        self.down = False
        self.cycles = 0
        self.contact = False
        if primitive not in ("Close", "Press", "operate_device"):
            raise ValueError("No native joint reader for " + primitive)
        layout = controller.env.scene_manager.layout_manager
        self.obj = layout.get_scene_object(0, layout.get_instance_name(0, label))
        metadata = layout.get_instance_metadata(0, label=label)
        names = metadata["passive"]["functional"][spec["tag"]]["parent_joint"]
        names = [names] if isinstance(names, str) else names
        if not names or len(set(names)) != len(names):
            raise ValueError("Explicit native functional joints required")
        self.indices = [self.obj.dof_names.index(name) for name in names]
        if primitive == "Press" and (
            len(self.indices) != 1
            or type(spec.get("cycles")) is not int
            or spec["cycles"] < 1
        ):
            raise ValueError(
                "Press requires one measured joint and a positive cycle count"
            )
        limits = ("below", "return_above") if primitive == "Press" else ("above",)
        if any(
            not isinstance(spec.get(k), (int, float))
            or not np.isfinite(spec[k])
            or not 0 < spec[k] < 1
            for k in limits
        ):
            raise ValueError("Finite calibrated joint ratio thresholds required")
        if primitive == "Press" and spec["below"] >= spec["return_above"]:
            raise ValueError("Distinct down and return thresholds required")
        initial = self.ratios()  # Fail before any policy action if unavailable.
        self.armed = primitive == "Press" and initial[0] > spec["return_above"]

    def ratios(self):
        import numpy as np

        view = self.obj._articulation_view._physics_view
        positions = view.get_dof_positions()[0]
        limits = view.get_dof_limits()[0]
        if hasattr(positions, "detach"):
            positions = positions.detach().cpu().numpy()
        if hasattr(limits, "detach"):
            limits = limits.detach().cpu().numpy()
        positions, limits = np.asarray(positions), np.asarray(limits)
        values = []
        for i in self.indices:
            low, high = limits[i]
            if not np.isfinite([low, high, positions[i]]).all() or high <= low:
                raise ValueError("Invalid native articulation state/limits")
            values.append(float((positions[i] - low) / (high - low)))
        return values

    def observe(self, *, contact, collision):
        now = float(self.controller.env.sim.sim.current_time)
        import numpy as np

        if (
            not np.isfinite(now)
            or type(contact) is not bool
            or type(collision) is not bool
        ):
            raise ValueError(
                "Finite native time and measured contact/collision booleans required"
            )
        ratios = self.ratios()
        if self.last_time is not None and now < self.last_time:
            raise ValueError("Native joint monitor cannot cross a physics reset")
        if self.last_time is None or now > self.last_time:
            self.contact = self.contact or bool(contact)
            if self.primitive == "Press":
                if self.armed and ratios[0] < self.spec["below"]:
                    self.down = True
                elif self.down and ratios[0] > self.spec["return_above"]:
                    self.cycles += 1
                    self.down = False
                if ratios[0] > self.spec["return_above"]:
                    self.armed = True
            self.last_time = now
        reached = (
            self.cycles >= self.spec["cycles"]
            if self.primitive == "Press"
            else any(r > self.spec["above"] for r in ratios)
        )
        name = {
            "Close": "articulation_closed",
            "Press": "press_goal_reached",
            "operate_device": "device_goal_reached",
        }[self.primitive]
        facts = dict(
            source="native_executed_measurements",
            hard_failure=False,
            forbidden_collision=bool(collision),
            interaction_formed=self.contact,
            **{name: reached}
        )
        if self.primitive == "Press" and (self.down or self.cycles > 0):
            facts["interaction_formed"] = True
        if self.primitive == "operate_device":
            facts["device_interaction_observed"] = self.contact
        outcome = primitive_outcome(self.primitive, facts)
        outcome["measurement"] = dict(
            label=self.label,
            ratios=ratios,
            cycles=self.cycles,
            physics_time_s=now,
            source="native_physx_dof",
            spec=self.spec,
        )
        return outcome


def independent_grasp_satisfied(holding, assignments, eligible_labels):
    """Independent arms must retain distinct instruction-eligible objects."""
    candidates = [
        [
            label
            for label in eligible_labels[side]
            if holding.get(side, {}).get(label, {}).get("retained") is True
        ]
        for side in assignments
    ]
    return (
        bool(candidates)
        and all(candidates)
        and any(
            len(set(labels)) == len(labels) for labels in itertools.product(*candidates)
        )
    )


def cooperative_grasp_satisfied(holding):
    """Both hands must retain the same physical instance, not two peers."""
    labels = [
        {
            label
            for label, value in holding.get(side, {}).items()
            if value.get("retained") is True
        }
        for side in ("left", "right")
    ]
    return bool(labels[0] & labels[1])


class NativeHandoverGoal:
    """Same-instance ownership transfer with giver/receiver roles kept intact."""

    history_fields = ("selected",)

    def __init__(self, controller, operation, labels):
        self.controller = controller
        self.giver, self.receiver = operation["giver_arm"], operation["receiver_arm"]
        if {self.giver, self.receiver} != {"left", "right"}:
            raise ValueError("Distinct explicit Handover roles required")
        self.labels = tuple(labels)
        initial = getattr(controller, "initial_interactions", {}).get(self.giver, {})
        candidates = [
            label for label in labels if initial.get(label, {}).get("retained") is True
        ]
        if len(candidates) > 1:
            raise ValueError("Ambiguous initial physical Handover ownership")
        self.selected = candidates[0] if candidates else None
        self.separation = NativeHeadSeparation(controller)

    def observe(self, *, collision):
        sensors = self.controller.interactions
        giver, receiver = sensors[self.giver], sensors[self.receiver]
        if self.selected is None:
            candidates = [label for label in self.labels if giver[label]["retained"]]
            if len(candidates) > 1:
                raise ValueError("Ambiguous physical Handover ownership")
            if candidates:
                self.selected = candidates[0]
        received, released = False, False
        if self.selected is not None:
            received = receiver[self.selected]["retained"]
            state = giver[self.selected]
            if not any(force > 1e-6 for force in state["finger_contact_forces"]):
                released = finger_clearance(self.controller, self.selected, self.giver)
        separated = self.separation.observe()
        outcome = primitive_outcome(
            "Handover",
            dict(
                source="native_executed_measurements",
                receiver_retained=received,
                giver_released=released,
                effectors_separated=separated,
                hard_failure=bool(
                    released
                    and self.selected is not None
                    and not any(
                        force > 1e-6
                        for force in receiver[self.selected]["finger_contact_forces"]
                    )
                ),
                forbidden_collision=collision,
                interaction_formed=received,
            ),
        )
        outcome["measurement"] = dict(
            source="native_physx_ownership_and_head_projection",
            object_label=self.selected,
            giver_arm=self.giver,
            receiver_arm=self.receiver,
            separation_scope="projected measured end-effector bounds; visibility not classified",
        )
        return outcome


class NativeMotionGoal:
    """Measured motion/contact plus an explicit instruction-bound geometric goal."""

    history_fields = ("contact", "engagement", "control_established")

    def __init__(self, controller, label, side, primitive, spec):
        from awam.adapters.robodojo.native_goals import NativeGeometryGoal

        if primitive not in MOTION_PRIMITIVES:
            raise ValueError("No measured motion reader for " + primitive)
        self.controller, self.primitive = controller, primitive
        self.contact = False
        self.engagement = False
        self.object_contact = None
        self.label, self.reference_label = label, spec["label"]
        self.control_established = (
            getattr(controller, "initial_interactions", {})
            .get(side, {})
            .get(label, {})
            .get("retained")
            is True
        )
        self.goal = NativeGeometryGoal(
            controller, spec["goal"], object_label=label, reference_label=spec["label"]
        )

    def observe(self, *, contact, collision, retained=None):
        if type(contact) is not bool or type(collision) is not bool:
            raise ValueError("Measured contact and collision required")
        self.contact = self.contact or contact
        interaction = self.contact
        contact_measurement = None
        if self.primitive == "Insert":
            if self.object_contact is None:
                self.object_contact = NativeBodyContact(
                    self.controller, self.label, self.reference_label
                )
            contact_measurement = self.object_contact.observe()
            self.engagement = self.engagement or contact_measurement["contact"]
            # Possession alone is not engagement with the receptacle.
            interaction = self.engagement
        reached = self.goal.evaluate()
        facts = dict(
            source="native_executed_measurements",
            hard_failure=False,
            forbidden_collision=collision,
            interaction_formed=interaction,
        )
        if self.primitive == "Push":
            facts.update(
                target_contact_observed=self.contact, push_goal_reached=reached
            )
        else:
            if type(retained) is not bool:
                raise ValueError("Measured object control required")
            if self.primitive == "Insert":
                facts.update(insertion_control_valid=retained, seated=reached)
            else:
                facts.update(
                    control_retained=retained,
                    **{
                        (
                            "arrived"
                            if self.primitive == "Carry"
                            else "responsibility_ended"
                        ): reached
                    }
                )
                facts["interaction_formed"] = retained
                facts["hard_failure"] = self.control_established and not contact
            self.control_established = self.control_established or retained
        outcome = primitive_outcome(self.primitive, facts)
        outcome["measurement"] = dict(
            source="native_physx_geometry",
            predicates=self.goal.trace,
            object_contact=contact_measurement,
            physics_time_s=float(self.controller.env.sim.sim.current_time),
        )
        return outcome


class NativeGeometryEffect:
    """Coarse geometric reward with unsupported release/contact labels masked."""

    history_fields = ("initial_effect",)

    def __init__(self, controller, label, primitive, spec):
        from awam.adapters.robodojo.native_goals import NativeGeometryGoal

        self.controller, self.label, self.primitive = controller, label, primitive
        self.goal = NativeGeometryGoal(
            controller, spec["goal"], object_label=label, reference_label=spec["label"]
        )
        self.initial_effect = self.goal.evaluate()

    def observe(self, *, holding, collision):
        effect = self.goal.evaluate()
        outcome = primitive_outcome(
            self.primitive,
            dict(
                source="native_executed_measurements",
                hard_failure=False,
                forbidden_collision=collision,
                interaction_formed=None,
                geometric_effect_reached=effect,
                geometric_effect_delta=float(effect) - float(self.initial_effect),
            ),
        )
        outcome["measurement"] = dict(
            source="native_geometric_effect",
            predicates=self.goal.trace,
            unsupported=["release", "support", "particle_contact"],
        )
        return outcome


class NativePlacementGoal:
    """Actual release, support, settling and instruction-bound placement."""

    history_fields = ("control_established", "released", "settled_since", "last_time")

    def __init__(self, controller, label, side, primitive, spec):
        from awam.adapters.robodojo.native_goals import NativeGeometryGoal

        if primitive not in PLACEMENT_PRIMITIVES:
            raise ValueError("Native placement operation required")
        self.controller, self.label, self.side, self.primitive = (
            controller,
            label,
            side,
            primitive,
        )
        self.goal = NativeGeometryGoal(
            controller, spec["goal"], object_label=label, reference_label=spec["label"]
        )
        if (
            primitive == "place_precise"
            and spec.get("precision_in_goal") is not True
            and not spec.get("coarse_placement")
        ):
            raise ValueError(
                "Precise placement requires an explicitly calibrated full geometry goal"
            )
        self.control_established = (
            getattr(controller, "initial_interactions", {})
            .get(side, {})
            .get(label, {})
            .get("retained")
            is True
        )
        self.coarse_placement = spec.get("coarse_placement") is True
        self.released = False
        self.settled_since = None
        self.support_label = spec.get("support_label", spec["label"])
        self.support_roots = spec.get("support_roots")
        self.support_groups = spec.get("support_groups", [])
        self.contact = None
        self.last_time = None

    def observe(self, *, holding, collision):
        if type(collision) is not bool:
            raise ValueError("Measured collision required")
        self.control_established = self.control_established or holding["retained"]
        touching = any(force > 1e-6 for force in holding["finger_contact_forces"])
        released = False
        if self.control_established and not touching:
            released = finger_clearance(self.controller, self.label, self.side)
        self.released = released
        if self.contact is None:
            self.contact = NativeBodyContact(
                self.controller,
                self.label,
                getattr(self, "support_label", None),
                target_roots=getattr(self, "support_roots", None),
            )
        support = self.contact.observe()
        supported = support["upward_force_N"] > 1e-6
        if getattr(self, "support_groups", None):
            layout = self.controller.env.scene_manager.layout_manager
            forces = np.asarray(support["forces_N"])
            for labels in self.support_groups:
                roots = [
                    str(
                        layout.get_scene_object(
                            0, layout.get_instance_name(0, label)
                        ).prim_path
                    )
                    for label in labels
                ]
                indices = [
                    i
                    for i, path in enumerate(support["target_colliders"])
                    if any(
                        path == root or path.startswith(root + "/") for root in roots
                    )
                ]
                supported = (
                    supported
                    and bool(indices)
                    and float(np.maximum(forces[:, indices, 2], 0.0).sum()) > 1e-6
                )
        registry = self.controller.native_body_registry
        layout = self.controller.env.scene_manager.layout_manager
        obj = layout.get_scene_object(0, layout.get_instance_name(0, self.label))
        velocities = registry.velocities()
        values = np.array([velocities[path] for path in native_object_bodies(obj)])
        slow = bool(
            (np.linalg.norm(values[:, :3], axis=1) <= 0.01).all()
            and (np.linalg.norm(values[:, 3:], axis=1) <= 0.1).all()
        )
        now = float(self.controller.env.sim.sim.current_time)
        if self.last_time is not None and now < self.last_time:
            raise ValueError("Placement monitor cannot cross a native reset")
        if not (self.released and supported and slow):
            self.settled_since = None
        elif self.settled_since is None:
            self.settled_since = now
        self.last_time = now
        settled = self.settled_since is not None and now - self.settled_since >= 0.12
        destination = self.goal.evaluate()
        facts = dict(
            source="native_executed_measurements",
            hard_failure=False,
            forbidden_collision=collision,
            interaction_formed=supported and destination,
            released=self.released,
            supported=supported,
            settled=bool(settled),
            at_destination=destination,
        )
        if self.primitive == "place_precise":
            facts["aligned"] = (
                None if getattr(self, "coarse_placement", False) else destination
            )
            if getattr(self, "coarse_placement", False):
                facts["coarse_placement"] = True
        outcome = primitive_outcome(self.primitive, facts)
        outcome["measurement"] = dict(
            source="native_physx_placement",
            label=self.label,
            support=support,
            predicates=self.goal.trace,
            physics_time_s=now,
            settling=dict(
                linear_speed_max_m_s=0.01, angular_speed_max_rad_s=0.1, duration_s=0.12
            ),
        )
        return outcome


class NativeScheduledGoal:
    """Pour contents or Twist engagement/rotation, plus the released call limit.

    A schedule is never evidence of flow, rotation or torque. Twist regrips do
    not require continuous fingertip retention while engagement remains valid.
    """

    history_fields = ("effect_observed", "signed_rotation", "previous", "last_time")

    def __init__(self, controller, label, side, operation, spec, call_limit):
        from awam.adapters.robodojo.native_goals import NativeGeometryGoal

        self.controller, self.label, self.side = controller, label, side
        self.primitive = operation["primitive"]
        self.call_limit = call_limit
        if (
            self.primitive not in SCHEDULED_PRIMITIVES
            or type(call_limit) is not int
            or call_limit < 1
        ):
            raise ValueError(
                "Scheduled native operation and released positive call limit required"
            )
        expression = (
            spec.get("engagement_goal", spec["goal"])
            if self.primitive == "Twist"
            else spec["goal"]
        )
        self.goal = NativeGeometryGoal(
            controller, expression, object_label=label, reference_label=spec["label"]
        )
        self.effect_observed = False
        self.signed_rotation = 0.0
        self.previous = None
        self.last_time = None
        self.reference = spec["label"]
        self.direction = operation.get("direction")
        self.axis = np.asarray(spec.get("reference_axis", [0, 0, 1]), dtype=float)
        self.axis /= np.linalg.norm(self.axis)
        if self.primitive == "Twist":
            self.previous = self.relative_orientation()

    def relative_orientation(self):
        a = pose_matrix(
            np.concatenate(self.goal.layout.get_instance_pose(0, label=self.label))
        )
        b = pose_matrix(
            np.concatenate(self.goal.layout.get_instance_pose(0, label=self.reference))
        )
        return b[:3, :3].T @ a[:3, :3]

    @property
    def complete(self):
        return self.controller.operation_calls[self.side] >= self.call_limit

    def observe(self, *, holding, collision):
        goal = self.goal.evaluate()
        facts = dict(
            source="native_executed_measurements",
            forbidden_collision=bool(collision),
            operation_schedule_complete=self.complete,
            hard_failure=False,
        )
        now = float(self.controller.env.sim.sim.current_time)
        if self.last_time is not None and now < self.last_time:
            raise ValueError("Scheduled operation cannot cross a native reset")
        if self.primitive == "Pour":
            self.effect_observed = self.effect_observed or goal
            facts.update(
                source_control_valid=holding["retained"],
                transfer_observed=self.effect_observed,
                interaction_formed=self.effect_observed,
            )
            achieved = holding["retained"] and self.effect_observed
        else:
            from scipy.spatial.transform import Rotation

            current = self.relative_orientation()
            if self.previous is not None and (
                self.last_time is None or now > self.last_time
            ):
                delta = Rotation.from_matrix(current @ self.previous.T).as_rotvec()
                sign = -1.0 if self.direction == "clockwise" else 1.0
                if goal and any(
                    force > 1e-6 for force in holding["finger_contact_forces"]
                ):
                    self.signed_rotation += sign * float(np.dot(delta, self.axis))
            self.previous = current
            self.last_time = now
            rotated = self.signed_rotation > 1e-6
            facts.update(
                engagement_valid=goal,
                directed_rotation_observed=rotated,
                interaction_formed=goal,
            )
            achieved = goal and rotated
        self.last_time = now
        # An exhausted, observed unsuccessful attempt is failure, not infinite
        # intermediate progress. Source schedule length never creates success.
        facts["hard_failure"] = bool(self.complete and not achieved)
        outcome = primitive_outcome(self.primitive, facts)
        outcome["measurement"] = dict(
            source="native_scheduled_effect",
            predicates=self.goal.trace,
            signed_rotation_rad=self.signed_rotation,
            physics_time_s=now,
            completed_calls=self.controller.operation_calls[self.side],
            call_limit=self.call_limit,
        )
        return outcome


class NativeToolGoal:
    """Measured tool/target contact with an instruction-bound physical effect."""

    history_fields = ("interacted", "impact_height", "previous_height", "last_time")

    def __init__(self, controller, label, side, operation, spec):
        from awam.adapters.robodojo.native_goals import NativeGeometryGoal

        self.controller, self.label, self.side = controller, label, side
        self.primitive = operation["primitive"]
        if self.primitive not in TOOL_PRIMITIVES:
            raise ValueError("Native tool operation required")
        layout = controller.env.scene_manager.layout_manager
        from awam.adapters.robodojo.native_bindings import native_group_labels

        self.targets = (
            native_group_labels(layout, spec["target_prefixes"])
            if spec.get("target_prefixes")
            else [spec["label"]]
        )
        if not self.targets:
            raise ValueError("Measured tool-effect targets required")
        self.goal = NativeGeometryGoal(
            controller,
            spec["goal"],
            object_label=label,
            reference_label=spec["label"],
            targets=self.targets,
        )
        self.contacts = None
        self.interacted = False
        self.impact_height = None
        self.last_time = None
        self.return_height = spec.get("return_height_m")
        if self.primitive == "Strike" and (
            not isinstance(self.return_height, (int, float))
            or not np.isfinite(self.return_height)
            or self.return_height <= 0
        ):
            raise ValueError("Task-bound measured strike return required")
        obj = layout.get_scene_object(0, layout.get_instance_name(0, label))
        self.obj = obj
        self.previous_height = float(
            controller.native_body_registry.object_pose(obj)[2]
        )

    def observe(self, *, holding, collision):
        if self.contacts is None:
            self.contacts = [
                NativeBodyContact(self.controller, self.label, target)
                for target in self.targets
            ]
        readings = [monitor.observe() for monitor in self.contacts]
        contact = any(reading["contact"] for reading in readings)
        goal = self.goal.evaluate()
        now = float(self.controller.env.sim.sim.current_time)
        if self.last_time is not None and now < self.last_time:
            raise ValueError("Tool monitor cannot cross a native reset")
        height = float(self.controller.native_body_registry.object_pose(self.obj)[2])
        fresh = self.last_time is None or now > self.last_time
        if fresh:
            if self.primitive == "Strike":
                if (
                    contact
                    and goal
                    and height < self.previous_height - 1e-6
                    and self.impact_height is None
                ):
                    self.impact_height = height
                    self.interacted = True
            else:
                self.interacted = self.interacted or contact
            self.previous_height = height
            self.last_time = now
        facts = dict(
            source="native_executed_measurements",
            tool_control_valid=holding["retained"],
            hard_failure=False,
            forbidden_collision=bool(collision),
            interaction_formed=self.interacted,
        )
        if self.primitive == "Strike":
            facts.update(
                target_impact_observed=self.interacted,
                strike_goal_reached=self.impact_height is not None
                and height >= self.impact_height + self.return_height,
            )
        else:
            facts.update(
                target_interaction_observed=self.interacted, tool_effect_reached=goal
            )
        outcome = primitive_outcome(self.primitive, facts)
        outcome["measurement"] = dict(
            source="native_physx_tool_effect",
            contacts=readings,
            predicates=self.goal.trace,
            impact_height_m=self.impact_height,
            physics_time_s=now,
        )
        return outcome


def restore_goal_history(monitor, previous):
    """Carry measured history only within one unchanged physical target."""
    if not isinstance(previous, type(monitor)):
        return
    if hasattr(monitor, "label") and monitor.label != previous.label:
        raise ValueError(
            "Physical target identity changed within the unchanged Primitive"
        )
    for field in monitor.history_fields:
        setattr(monitor, field, getattr(previous, field))
    if (
        isinstance(monitor, NativeJointGoal)
        and getattr(monitor, "primitive", None) == "Press"
    ):
        if previous.cycles >= monitor.spec["cycles"]:
            monitor.cycles = 0
            monitor.contact = False
    if (
        isinstance(monitor, NativeToolGoal)
        and getattr(monitor, "primitive", None) == "Strike"
    ):
        if (
            previous.impact_height is not None
            and previous.previous_height
            >= previous.impact_height + previous.return_height
        ):
            monitor.interacted = False
            monitor.impact_height = None
