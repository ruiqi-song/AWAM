"""Stable simulator-entity capture for replay physical evidence."""
from __future__ import annotations

from typing import Any
import hashlib
import math
import json

import numpy as np


def entity_name(entity: Any) -> str:
    getter = getattr(entity, "get_name", None)
    value = getter() if callable(getter) else getattr(entity, "name", None)
    return str(value) if value else type(entity).__name__


def _vector(value: Any) -> list[float]:
    return np.asarray(value, dtype=np.float64).reshape(-1).tolist()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return repr(value)


def _call(value: Any, name: str, default=None):
    method = getattr(value, name, None)
    try:
        return method() if callable(method) else default
    except Exception:
        return default


def _identity_owner(value: Any) -> Any:
    """Map PhysX components/links to their owning SAPIEN Entity."""
    owner = getattr(value, "entity", None)
    return owner if owner is not None else value


def entity_key(entity: Any) -> tuple[str, int]:
    """Return SAPIEN's stable entity ID, never a transient Python wrapper ID."""
    entity = _identity_owner(entity)
    for label, attribute, getter_name in (
        ("scene", "per_scene_id", "get_per_scene_id"),
        ("global", "global_id", "get_global_id"),
    ):
        value = getattr(entity, attribute, None)
        if value is None:
            getter = getattr(entity, getter_name, None)
            value = getter() if callable(getter) else None
        if value is not None:
            return label, int(value)
    raise ValueError(f"simulator entity has no stable SAPIEN ID: {entity_name(entity)}")


def build_entity_registry(scene: Any) -> dict[tuple[str, int], str]:
    registry: dict[tuple[str, int], str] = {}
    for index, actor in enumerate(scene.get_all_actors()):
        if actor is not None:
            registry[entity_key(actor)] = f"{entity_name(actor)}@actor{index}"
    articulations = getattr(scene, "get_all_articulations", lambda: [])()
    for articulation_index, articulation in enumerate(articulations):
        for link_index, link in enumerate(articulation.get_links()):
            registry[entity_key(link)] = (
                f"{entity_name(link)}@articulation{articulation_index}:link{link_index}")
    if len(registry) != (sum(actor is not None for actor in scene.get_all_actors()) +
                         sum(len(value.get_links()) for value in articulations)):
        raise ValueError("SAPIEN stable entity IDs collide inside the scene")
    return registry


def resolved_entity_name(entity: Any,
                         registry: dict[tuple[str, int], str] | None) -> str:
    return (registry or {}).get(entity_key(entity), entity_name(entity))


def capture_contacts(scene: Any,
                     registry: dict[tuple[str, int], str] | None = None) -> list[dict]:
    rows = []
    for contact in scene.get_contacts():
        names = sorted(resolved_entity_name(body.entity, registry)
                       for body in contact.bodies)
        points = [{
            "position": _vector(point.position),
            "normal": _vector(point.normal),
            "impulse": _vector(point.impulse),
            "separation_m": float(point.separation),
        } for point in contact.points]
        rows.append({"entities": names, "point_count": len(points), "points": points})
    return sorted(rows, key=lambda row: (row["entities"], row["point_count"]))


def capture_actors(scene: Any,
                   registry: dict[tuple[str, int], str] | None = None) -> dict[str, dict]:
    rows = {}
    for index, actor in enumerate(scene.get_all_actors()):
        if actor is None:
            continue
        name = (registry or {}).get(entity_key(actor), f"{entity_name(actor)}@actor{index}")
        pose = actor.get_pose()
        components = list(_call(actor, "get_components", []) or [])
        rigid = next((value for value in components
                      if callable(getattr(value, "get_collision_shapes", None))), None)
        dynamic = (rigid if rigid is not None and
                   callable(getattr(rigid, "get_linear_velocity", None)) else None)
        aabb = _call(rigid, "get_global_aabb_fast") if rigid is not None else None
        visual_colors = []
        for component in components:
            for shape in list(getattr(component, "render_shapes", []) or []):
                try:
                    material = getattr(shape, "material", None)
                except RuntimeError as error:
                    if "multiple parts with different materials" not in str(error):
                        raise
                    # Multi-material triangle meshes have no single material.
                    # Color is auxiliary evidence; preserve the actor and all
                    # physical fields while leaving this optional list empty.
                    continue
                color = getattr(material, "base_color", None)
                if color is not None:
                    visual_colors.append(_vector(color))
        row = {
            "entity_id": list(entity_key(actor)),
            "p": np.asarray(pose.p, dtype=np.float64).reshape(-1).tolist(),
            "q": np.asarray(pose.q, dtype=np.float64).reshape(-1).tolist(),
            "body_type": ("dynamic" if dynamic is not None else
                          "static" if rigid is not None else "non_physics"),
            "linear_velocity_m_s": (_vector(_call(dynamic, "get_linear_velocity"))
                                    if dynamic is not None else [0.0, 0.0, 0.0]),
            "angular_velocity_rad_s": (_vector(_call(dynamic, "get_angular_velocity"))
                                       if dynamic is not None else [0.0, 0.0, 0.0]),
            "mass_kg": (float(_call(rigid, "get_mass"))
                        if callable(getattr(rigid, "get_mass", None)) else None),
            "inertia_kg_m2": (_vector(_call(rigid, "get_inertia"))
                              if callable(getattr(rigid, "get_inertia", None)) else None),
            "collision_shape_count": len(_call(rigid, "get_collision_shapes", []) or []),
            "aabb_world": (_vector(aabb) if aabb is not None else None),
            "visual_base_colors_rgba": visual_colors,
        }
        rows[name] = row
    return dict(sorted(rows.items()))


def capture_articulations(scene: Any,
                          registry: dict[tuple[str, int], str]) -> list[dict]:
    rows = []
    for articulation_index, articulation in enumerate(
            _call(scene, "get_all_articulations", []) or []):
        links = []
        for link_index, link in enumerate(articulation.get_links()):
            pose = link.get_pose()
            collision_shapes = list(link.get_collision_shapes())
            aabb = (_call(link, "get_global_aabb_fast") if collision_shapes else None)
            links.append({
                "name": registry[entity_key(link)], "link_index": link_index,
                "entity_id": list(entity_key(link)), "p": _vector(pose.p),
                "q": _vector(pose.q),
                "linear_velocity_m_s": _vector(link.get_linear_velocity()),
                "angular_velocity_rad_s": _vector(link.get_angular_velocity()),
                "mass_kg": float(link.get_mass()), "inertia_kg_m2": _vector(link.get_inertia()),
                "collision_shape_count": len(collision_shapes),
                "aabb_world": _vector(aabb) if aabb is not None else None,
                "aabb_status": ("OBSERVED" if aabb is not None else
                                "NOT_APPLICABLE_NO_COLLISION_SHAPE"),
            })
        joints = []
        for joint_index, joint in enumerate(articulation.get_joints()):
            dof = int(joint.get_dof())
            joint_pose = joint.get_global_pose()
            applicable = dof > 0
            joints.append({
                "name": str(joint.get_name()), "joint_index": joint_index,
                "type": str(joint.get_type()), "dof": dof,
                "global_pose": {"p": _vector(joint_pose.p), "q": _vector(joint_pose.q)},
                "parent_link": (registry[entity_key(joint.get_parent_link())]
                                if joint.get_parent_link() is not None else None),
                "child_link": registry[entity_key(joint.get_child_link())],
                "limits": (_vector(joint.get_limits()) if applicable else None),
                "drive_target": (_vector(joint.get_drive_target()) if applicable else None),
                "drive_velocity_target": (_vector(joint.get_drive_velocity_target())
                                          if applicable else None),
                "force_limit": (float(joint.get_force_limit()) if applicable else None),
                "friction": (float(joint.get_friction()) if applicable else None),
                "damping": (float(joint.get_damping()) if applicable else None),
                "stiffness": (float(joint.get_stiffness()) if applicable else None),
                "drive_status": ("OBSERVED" if applicable else
                                 "NOT_APPLICABLE_FIXED_JOINT"),
            })
        rows.append({
            "name": str(articulation.get_name()), "articulation_index": articulation_index,
            "dof": int(articulation.get_dof()), "qpos": _vector(articulation.get_qpos()),
            "qvel": _vector(articulation.get_qvel()), "qacc": _vector(articulation.get_qacc()),
            "qf": _vector(articulation.get_qf()), "qlimits": _vector(articulation.get_qlimits()),
            "root_linear_velocity_m_s": _vector(articulation.get_root_linear_velocity()),
            "root_angular_velocity_rad_s": _vector(articulation.get_root_angular_velocity()),
            "root_pose": {"p": _vector(articulation.get_root_pose().p),
                          "q": _vector(articulation.get_root_pose().q)},
            "links": links, "joints": joints,
        })
    return rows


def _runtime_object_bindings(env: Any, registry: dict[tuple[str, int], str]) -> list[dict]:
    bindings = []
    seen = set()

    def add(attribute: str, value: Any, list_index: int | None = None):
        wrapped = getattr(value, "actor", None)
        entities = []
        if wrapped is not None and callable(getattr(wrapped, "get_links", None)):
            entities = [link for link in wrapped.get_links()]
        elif wrapped is not None:
            entities = [wrapped]
        if not entities:
            return
        keys = tuple(entity_key(entity) for entity in entities)
        identity = (attribute, list_index, keys)
        if identity in seen:
            return
        seen.add(identity)
        config = _jsonable(getattr(value, "config", None))
        encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        bindings.append({
            "runtime_attribute": attribute, "list_index": list_index,
            "wrapper_type": type(value).__name__,
            "simulator_entities": [registry[key] for key in keys],
            "model_name": str(value.get_name()), "config": config,
            "config_sha256": hashlib.sha256(encoded).hexdigest(),
        })

    for attribute, value in sorted(vars(env).items()):
        add(attribute, value)
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                add(attribute, item, index)
    return bindings


def build_physics_catalog(env: Any,
                          registry: dict[tuple[str, int], str]) -> dict:
    robot = env.robot
    grippers = {}
    for side in ("left", "right"):
        articulation = getattr(robot, f"{side}_entity")
        configured = list(getattr(robot, f"{side}_fix_gripper_name", []))
        configured += [joint[0].child_link.get_name()
                       for joint in getattr(robot, f"{side}_gripper")]
        grippers[side] = {
            "articulation_name": str(articulation.get_name()),
            "link_names": sorted(set(map(str, configured))),
            "entity_ids": [list(entity_key(link)) for link in articulation.get_links()
                           if link.get_name() in configured],
        }
    return {
        "schema": "primitive-replay-physics-catalog-v1",
        "identity_provider": "sapien_entity_per_scene_id_fallback_global_id",
        "units": {"position": "m", "linear_velocity": "m/s",
                  "angular_velocity": "rad/s", "mass": "kg",
                  "inertia": "kg*m^2", "impulse": "N*s", "separation": "m"},
        "entity_registry": [{"entity_id": list(key), "name": value}
                            for key, value in sorted(registry.items())],
        "task_object_bindings": _runtime_object_bindings(env, registry),
        "gripper_link_mapping": grippers,
        "semantic_roles": "NOT_INFERRED",
        "ownership": "NOT_DERIVED",
        "support_relations": "NOT_DERIVED",
    }


def actor_entity(actor):
    if isinstance(actor, tuple):
        actor = actor[0]
    return getattr(actor, "actor", actor)

def contact_entities(actor) -> set[Any]:
    """Return every contact-bearing entity for rigid and articulated actors."""
    entity = actor_entity(actor)
    get_links = getattr(entity, "get_links", None)
    if callable(get_links):
        links = list(get_links())
        if links:
            return {getattr(link, "entity", link) for link in links}
    return {getattr(entity, "entity", entity)}

def _xyz(actor) -> list[float]:
    if isinstance(actor, tuple):
        actor, functional_point = actor
        value = actor.get_functional_point(functional_point, "pose")
        pose = value if hasattr(value, "p") else None
        coordinates = pose.p if pose is not None else value
        return [float(item) for item in coordinates[:3]]
    return [float(value) for value in actor.get_pose().p[:3]]

def _quaternion(actor) -> list[float]:
    actor = actor[0] if isinstance(actor, tuple) else actor
    return [float(value) for value in actor.get_pose().q[:4]]

def _qpos(actor) -> list[float]:
    actor = actor[0] if isinstance(actor, tuple) else actor
    getter = getattr(actor, "get_qpos", None)
    return [float(value) for value in getter()] if callable(getter) else []

def _qlimits(actor) -> list[list[float | None]]:
    actor = actor[0] if isinstance(actor, tuple) else actor
    getter = getattr(actor, "get_qlimits", None)
    if not callable(getter):
        return []
    # SAPIEN represents unbounded articulation axes with +/-inf.  Those are
    # unavailable bounds, not JSON numbers and not valid target evidence.
    # Preserve their position explicitly as null so manifests stay strict and
    # an evaluator that requests that exact axis can fail closed.
    return [[value if math.isfinite(value := float(item)) else None
             for item in row] for row in getter()]

def _gripper_entities(robot, side: str) -> set[Any]:
    fixed = list(getattr(robot, f"{side}_fix_gripper_name", []))
    joints = getattr(robot, f"{side}_gripper")
    names = set(fixed + [joint[0].child_link.get_name() for joint in joints])
    articulation = getattr(robot, f"{side}actor_entity")
    return {link.entity for link in articulation.get_links() if link.get_name() in names}

def _contacts(env, objects: dict[str, Any], target: Any | None = None) -> dict[str, Any]:
    left, right = (_gripper_entities(env.robot, side) for side in ("left", "right"))
    entities = {entity: name for name, actor in objects.items() for entity in contact_entities(actor)}
    if isinstance(target, dict):
        target_entities = {entity for actor in target.values() for entity in contact_entities(actor)}
    else:
        target_entities = contact_entities(target) if target is not None else set()
    facts = {name: {"left_gripper": False, "right_gripper": False,
                    "table_support": False, "target_contact": False,
                    "target_contacts": {key: False for key in target} if isinstance(target, dict) else {},
                    "contact_count": 0} for name in objects}
    for contact in env.scene.get_contacts():
        bodies = [body.entity for body in contact.bodies]
        for index, body in enumerate(bodies):
            name = entities.get(body)
            if name is None:
                continue
            other = bodies[1 - index]
            row = facts[name]
            row["contact_count"] += len(contact.points)
            row["left_gripper"] |= other in left
            row["right_gripper"] |= other in right
            row["table_support"] |= str(getattr(other, "name", "")) == "table"
            row["target_contact"] |= other in target_entities
            if isinstance(target, dict):
                for key, actor in target.items():
                    row["target_contacts"][key] |= other in contact_entities(actor)
    return facts

def capture_primitive_facts(env, *, objects: dict[str, Any], target: Any | None = None,
                            target_xyz: list[float] | dict[str, list[float]] | None = None
                            ) -> dict[str, Any]:
    """Capture private physical observations for Primitive completion predicates."""
    contacts = _contacts(env, objects, target)
    positions = {name: _xyz(actor) for name, actor in objects.items()}
    if isinstance(target_xyz, dict):
        destination = {str(name): list(map(float, xyz)) for name, xyz in target_xyz.items()}
    elif target_xyz is not None:
        destination = list(map(float, target_xyz))
    else:
        destination = _xyz(target) if target is not None else None
    return {
        "objects": {name: {"xyz": positions[name], "quaternion": _quaternion(objects[name]),
                            "qpos": _qpos(objects[name]), "qlimits": _qlimits(objects[name]),
                            "contacts": contacts[name]}
                    for name in sorted(objects)},
        "grippers": {
            side: {"closed": bool(getattr(env, f"is_{side}_gripper_close")()),
                   "open": bool(getattr(env, f"is_{side}_gripper_open")()),
                   "value": float(getattr(env.robot, f"get_{side}_gripper_val")())}
            for side in ("left", "right")
        },
        "target_xyz": destination,
        "target_quaternion": (_quaternion(target) if target is not None and
                              not isinstance(target, dict) else None),
        "action_step": int(getattr(env, "take_action_cnt", 0)),
    }
