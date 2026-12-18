"""Audit forbidden contacts sampled at simulator action endpoints.

Execution captures once before the action sequence and after each take_action.
A RoboTwin action can contain multiple physics substeps; endpoint samples cannot
establish that no transient contact occurred between captures. Historical
provider and schema identifiers are preserved for existing evidence consumers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any
from awam.simulation.physics import contact_entities, entity_name

POLICY_ID = "robotwin-allowed-forbidden-contact-v4"
PROVIDER_ID = "simulator-substep-forbidden-contact/v1"
ROLE_MAPPING_ID = "robotwin-dual-arm-external-entities-v4"
ALLOWED = frozenset({frozenset(("gripper", "target")),
                     frozenset(("target", "support")),
                     frozenset(("gripper", "gripper"))})
FORBIDDEN = frozenset({frozenset(("robot_link", "target")),
                       frozenset(("robot_link", "support")),
                       frozenset(("robot_link", "clutter")),
                       frozenset(("gripper", "support")),
                       frozenset(("gripper", "clutter"))})


def _point(point: Any) -> dict[str, Any]:
    def vector(name):
        value = getattr(point, name, None)
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError):
            return None
    impulse = vector("impulse")
    separation = getattr(point, "separation", None)
    separation = float(separation) if separation is not None else None
    effective = ((impulse is not None and
                  math.sqrt(sum(v * v for v in impulse)) > 1e-9) or
                 (separation is not None and separation <= 0.0))
    return {"position": vector("position"), "normal": vector("normal"),
            "impulse_n_s": impulse, "separation_m": separation,
            "effective": effective}


@dataclass
class ForbiddenContactRecorder:
    env: Any
    manipulated: dict[str, Any]
    target: Any | None = None

    def __post_init__(self):
        self.roles = {}
        self.robot_entities = set()
        self.monitored = set()
        self.frames = 0
        self.rows = []
        self._bind_robot()
        for actor in self.manipulated.values():
            for entity in contact_entities(actor):
                self.roles[entity] = "target"
                self.monitored.add(entity)
        if self.target is not None:
            values = self.target.values() if isinstance(self.target, dict) else (self.target,)
            for actor in values:
                for entity in contact_entities(actor):
                    self.roles.setdefault(entity, "support")
                    # Reference supports classify contacts involving the
                    # manipulator or manipulated object. They are not moving
                    # subjects: monitoring them also records pre-existing
                    # pad/table contacts outside the declared audit scope.
        for actor in self.env.scene.get_all_actors():
            if actor is None:
                continue
            entity = getattr(actor, "entity", actor)
            name = entity_name(entity).lower()
            role = "support" if any(token in name for token in
                                    ("table", "ground", "wall")) else "clutter"
            self.roles.setdefault(entity, role)

    def _bind_robot(self):
        robot = self.env.robot
        names = set(getattr(robot, "gripper_name", ()))
        articulations = {}
        for side in ("left", "right"):
            articulation = getattr(robot, f"{side}_entity")
            articulations[id(articulation)] = articulation
            names.update(getattr(robot, f"{side}_fix_gripper_name", ()))
            names.update(joint[0].child_link.get_name()
                         for joint in getattr(robot, f"{side}_gripper"))
        for articulation in articulations.values():
            for link in articulation.get_links():
                entity = getattr(link, "entity", link)
                self.robot_entities.add(entity)
                name = link.get_name()
                if name in names:
                    self.roles[entity] = "gripper"
                    self.monitored.add(entity)
                elif not re.search(
                        r"(^|_)(wheel|castor|base)(_|$)|footprint|inertial|box\d", name):
                    self.roles[entity] = "robot_link"
                    self.monitored.add(entity)

    def capture(self, *, step: int):
        self.frames += 1
        for contact in self.env.scene.get_contacts():
            bodies = [body.entity for body in contact.bodies]
            if len(bodies) != 2 or not any(body in self.monitored for body in bodies):
                continue
            if all(body in self.robot_entities for body in bodies):
                continue
            points = [_point(point) for point in contact.points]
            if points and not any(point["effective"] for point in points):
                continue
            self.rows.append({"step": int(step), "bodies": [entity_name(body) for body in bodies],
                              "roles": [self.roles.get(body, "unknown") for body in bodies],
                              "points": points})

    def audit(self) -> dict[str, Any]:
        forbidden, unknown, allowed = [], [], []
        for row in self.rows:
            pair = frozenset(row["roles"])
            target = forbidden if pair in FORBIDDEN else allowed if pair in ALLOWED else unknown
            target.append(row)
        collision = bool(forbidden) if not unknown or forbidden else None
        return {"schema": "primitive-forbidden-contact-audit-v1",
                "provider": PROVIDER_ID, "policy_id": POLICY_ID,
                "role_mapping_id": ROLE_MAPPING_ID, "collision": collision,
                "mask": collision is not None, "frames": self.frames,
                "observed_contact_rows": len(self.rows),
                "forbidden_events": forbidden, "allowed_events": allowed,
                "unknown_events": unknown,
                "scope": "all manipulator/manipulated-object external contacts per simulator action step"}
