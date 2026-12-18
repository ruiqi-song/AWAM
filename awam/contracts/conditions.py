"""Natural current-step language, separate from complete execution contracts."""

# Source-renderer argument contracts; reserved operations stay non-executable.
PRIMITIVE_ARGUMENTS = {
    "Grasp": ("target", "controller"),
    "Lift": ("target", "support", "clearance_goal"),
    "Carry": ("target", "destination", "position_goal"),
    "Place": ("target", "destination", "placement_relation"),
    "Reorient": ("target", "orientation_goal", "reference_frame"),
    "Align": ("target", "reference", "alignment_goal"),
    "Push": ("target", "effector", "push_goal"),
    "Pull": ("target", "effector", "pull_goal"),
    "Press": ("target_part", "effector", "press_goal"),
    "Pour": ("source", "receiver_container", "contents", "transfer_goal"),
    "Handover": ("target", "giver_arm", "receiver_arm", "transfer_id"),
    "Hold": ("target", "hold_relation", "hold_interval"),
    "Shake": ("target", "oscillation_goal"),
    "Strike": ("target", "tool", "impact_goal"),
    "Insert": ("target", "receptacle", "insertion_goal"),
    "Rotate": ("target_part", "axis_reference", "rotation_goal"),
    "ToolManipulate": ("tool", "target", "effect", "effect_goal"),
}
ACTIVE_PRIMITIVES = frozenset(PRIMITIVE_ARGUMENTS) - {
    "Rotate",
    "ToolManipulate",
    "Insert",
}

LANGUAGE_ARGUMENTS = {
    "Grasp": ("target", "controller"),
    "Lift": ("target", "support"),
    "Carry": ("target", "destination"),
    "Place": ("target", "destination"),
    "Reorient": ("target", "orientation_goal", "reference_frame"),
    "Align": ("target", "reference"),
    "Push": ("target", "effector", "effect_description"),
    "Pull": ("target", "effector", "effect_description"),
    "Press": ("target_part", "effector"),
    "Pour": ("source", "receiver_container"),
    "Handover": ("target", "giver_arm", "receiver_arm"),
    "Hold": ("target",),
    "Shake": ("target", "effect_description"),
    "Strike": ("target", "tool"),
}
GOAL_FIELDS = {
    "Lift": "clearance_goal",
    "Carry": "position_goal",
    "Place": "placement_relation",
    "Reorient": "orientation_goal",
    "Align": "alignment_goal",
    "Push": "push_goal",
    "Pull": "pull_goal",
    "Press": "press_goal",
    "Pour": "transfer_goal",
    "Hold": "hold_relation",
    "Shake": "oscillation_goal",
    "Strike": "impact_goal",
}
DEPENDENCY_TEMPLATES = {
    "parallel": "{left} and {right}.",
    "synchronous": "Coordinate both arms to {lower_left} and {right}, finishing both actions at the same time.",
    "asymmetric": "{left} while you {right}.",
    "coupled": "Coordinate both arms to {lower_left} and {right}, maintaining their shared control and relative pose.",
    "handover": "{left} while you {right}.",
}
RENDERER_CONTRACT = "primitivewam-v4-projected-goal-role-renderer/v8"
LEGACY_RENDERER_CONTRACT = "primitivewam-v4-shared-renderer/v3"
INSTRUCTION_VARIANTS = ("canonical", "arm_first", "compact_dependency")


def roles(lane, arm):
    """Adapt existing field roles without inventing destinations or effect goals."""
    reference = lane.get("reference")
    result = dict(lane)
    for key, value in {
        "controller": arm,
        "effector": arm,
        "destination": reference,
        "support": reference,
    }.items():
        result.setdefault(key, value)
    mappings = {
        "position_goal": "goal_relation",
        "placement_relation": "goal_relation",
        "alignment_goal": "goal_relation",
        "push_goal": "goal_relation",
        "pull_goal": "goal_relation",
        "press_goal": "goal_relation",
        "hold_relation": "hold_state",
    }
    for target, source in mappings.items():
        result.setdefault(target, lane.get(source))
    if lane.get("primitive") == "Pour":
        result.setdefault("source", lane.get("target"))
        result.setdefault("receiver_container", lane.get("receiver") or reference)
    transfer = lane.get("transfer") or {}
    if transfer:
        for key, value in {
            "giver_arm": transfer.get("giver"),
            "receiver_arm": transfer.get("receiver"),
            "transfer_id": transfer.get("transfer_id"),
        }.items():
            result.setdefault(key, value)
    return result


def expression(value):
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        return expression(
            value.get("spatial_expression")
            or value.get("referring_expression")
            or value.get("instruction")
        )
    return None


def language_arguments(lane, arm):
    """Adapt explicit legacy roles only; never read Skill text or physical outcomes."""
    args = roles(lane, arm)
    if lane.get("handover_role") in {"give", "receive"} and not lane.get("transfer"):
        other = "right" if arm == "left" else "left"
        args["giver_arm"], args["receiver_arm"] = (
            (arm, other) if lane["handover_role"] == "give" else (other, arm)
        )
    # Legacy tool-centered Push stores tool as target, affected object as reference.
    if lane.get("primitive") == "Push" and lane.get("tool_receiver"):
        args.update(
            tool=lane.get("target"),
            target=lane.get("reference"),
            receiver=lane["tool_receiver"],
        )
    goal = args.get(GOAL_FIELDS.get(lane.get("primitive")))
    args["effect_description"] = (
        goal or lane.get("motion_modifier") or lane.get("push_relation")
    )
    if args.get("receiver"):
        args["effect_description"] = args["receiver"]
    return args


def _issues(step, *, contract):
    """Explain rendering failures separately from physical/goal verification gaps."""
    issues = []
    active = [(arm, step.get(arm)) for arm in ("left", "right") if step.get(arm)]
    dependency = step.get("dependency")
    if not active:
        issues.append({"code": "BOTH_LANES_EMPTY"})
    if dependency not in {"none", *DEPENDENCY_TEMPLATES}:
        issues.append({"code": "DEPENDENCY_UNRESOLVED", "value": dependency})
    if (len(active) == 1) != (dependency == "none"):
        issues.append({"code": "DEPENDENCY_LANE_COUNT_MISMATCH"})
    for arm, lane in active:
        name = lane.get("primitive")
        if name not in ACTIVE_PRIMITIVES:
            issues.append(
                {"code": "PRIMITIVE_NOT_ACTIVE", "arm": arm, "primitive": name}
            )
            continue
        args = roles(lane, arm) if contract else language_arguments(lane, arm)
        required = PRIMITIVE_ARGUMENTS[name] if contract else LANGUAGE_ARGUMENTS[name]
        missing = [k for k in required if args.get(k) is None]
        checked = set(required)
        if not contract:
            checked.update(
                k
                for k in (
                    GOAL_FIELDS.get(name),
                    "hold_interval",
                    "contents",
                    "orientation_goal",
                    "motion_modifier",
                )
                if k and args.get(k) is not None
            )
        unreadable = [
            k
            for k in sorted(checked)
            if k not in missing and k != "transfer_id" and not expression(args[k])
        ]
        for code, fields in [
            ("MISSING_ARGUMENTS", missing),
            ("ARGUMENT_TEXT_MISSING", unreadable),
        ]:
            if fields:
                issues.append(
                    {"code": code, "arm": arm, "primitive": name, "fields": fields}
                )
        if name == "Grasp" and args.get("controller") != arm:
            issues.append({"code": "CONTROLLER_LANE_MISMATCH", "arm": arm})
        if name == "Handover" and {
            expression(args.get("giver_arm")),
            expression(args.get("receiver_arm")),
        } != {"left", "right"}:
            issues.append({"code": "HANDOVER_DIRECTION_UNRESOLVED", "arm": arm})
        if args.get("tool") is not None and not expression(args["tool"]):
            issues.append(
                {
                    "code": "ARGUMENT_TEXT_MISSING",
                    "arm": arm,
                    "primitive": name,
                    "fields": ["tool"],
                }
            )
    handovers = [
        (arm, language_arguments(lane, arm))
        for arm, lane in active
        if lane.get("primitive") == "Handover"
    ]
    if len(handovers) == 2:
        first, second = (args for _, args in handovers)

        def identity(args):
            target = args.get("target") or {}
            if isinstance(target, dict):
                resolved = target.get("instance_uid") or target.get("instance_id")
                if resolved:
                    return resolved
            # Rendering checks whether both lanes describe one shared command.
            # A strict execution contract still requires instance identity, but
            # native sources without projection evidence may bind the shared
            # handover subject by the same non-empty referring expression.
            return None if contract else expression(target)

        if (
            not identity(first)
            or identity(first) != identity(second)
            or any(
                first.get(k) != second.get(k)
                for k in ("giver_arm", "receiver_arm", "transfer_id")
            )
        ):
            issues.append({"code": "HANDOVER_PAIR_MISMATCH"})
    return issues


def instruction_issues(step):
    return _issues(step, contract=False)


def contract_issues(step):
    return _issues(step, contract=True)


def _phrase(lane, arm, variant="canonical"):
    args = language_arguments(lane, arm)

    def label(key):
        return expression(args.get(key))

    name = lane["primitive"]
    target, reference = label("target"), label("reference")
    relation = lane.get("reference_relation")
    tool = f' using {label("tool")}' if args.get("tool") else ""
    if name == "Handover":
        return f'Pass {target} from the {label("giver_arm")} arm to the {label("receiver_arm")} arm'
    if name == "Grasp":
        # Keep the ontology label ``Grasp`` in structured data, but use the
        # BiCoord/WAM action wording consistently in model-visible text.
        text = f"Pick up {target} with the {arm} arm"
    elif name == "Lift":
        text = f'Lift {target} clear of {label("support")} with the {arm} arm'
    elif name == "Carry":
        text = f'Move {target} {relation or "toward"} {label("destination")} with the {arm} arm'
    elif name == "Place":
        text = f'Place {target} {relation or "at"} {label("destination")} with the {arm} arm'
    elif name == "Pour":
        contents = label("contents")
        subject = (
            f'{contents} from {label("source")}'
            if contents
            else f'the contents of {label("source")}'
        )
        text = f'Pour {subject} {relation or "into"} {label("receiver_container")} with the {arm} arm'
    elif name == "Reorient":
        text = f'Reorient {target} relative to {label("reference_frame")} with the {arm} arm'
    elif name == "Align":
        text = f"Align {target} with {reference} using the {arm} arm"
    elif name == "Hold":
        text = f"Hold {target} with the {arm} arm"
    else:
        effector = label("effector") or arm
        effector = f"the {effector} arm" if effector in ("left", "right") else effector
        if name == "Push" and args.get("receiver"):
            text = f'Push {target} into {label("receiver")}{tool} with {effector}'
        else:
            direction = (
                f' {lane["push_relation"]}'
                if name == "Push" and lane.get("push_relation")
                else ""
            )
            text = f'{name} {label("target_part") if name == "Press" else target}{direction}{tool} with {effector}'
    goal = label(GOAL_FIELDS.get(name))
    if name == "Hold" and goal and (label("hold_interval") or "").startswith("until "):
        repeated = " while " + label("hold_interval")[6:].rstrip(".")
        if goal.rstrip(".").endswith(repeated):
            goal = goal.rstrip(".")[: -len(repeated)]
    if goal in {
        "raise it clear of its support",
        "reach the placement position",
        "transfer the stated contents to the receiver",
    }:
        goal = None
    # These execution/termination fields remain structured.  They are not
    # protocol prose to append to the natural current-Primitive command.
    if name in {"Carry", "Align", "Hold", "Pour"}:
        goal = None
    if name == "Shake" and goal == expression(lane.get("motion_modifier")):
        goal = None
    if goal and goal.lower().rstrip(".") in text.lower().rstrip("."):
        goal = None
    if (
        name in ("Carry", "Place")
        and goal
        == f'{relation or ("at" if name == "Place" else "toward")} {label("destination")}'
    ):
        goal = None  # The base clause already states this exact relation.
    if goal:
        if name in ("Carry", "Place") and goal.startswith(
            ("on ", "inside ", "to the ", "above ", "below ", "across ")
        ):
            verb = "Move" if name == "Carry" else "Place"
            text = f'{verb} {target} {goal.rstrip(".")} with the {arm} arm'
        elif name in ("Push", "Pull") and goal.startswith(
            ("into ", "to ", "toward ", "away from ", "out from ", "under ", "above ")
        ):
            effector = label("effector") or arm
            effector = (
                f"the {effector} arm" if effector in ("left", "right") else effector
            )
            text = f'{name} {target} {goal.rstrip(".")}{tool} with {effector}'
        else:
            text += " and " + goal.rstrip(".")
    if name == "Place" and label("orientation_goal"):
        orientation = label("orientation_goal").rstrip(".")
        text += (" " if orientation.startswith("with ") else " and ") + orientation
    if lane.get("motion_modifier"):
        modifier = expression(lane["motion_modifier"]).rstrip(".")
        text += " " + modifier
    if variant in {"arm_first", "compact_dependency"} and name != "Handover":
        for marker in (f" with the {arm} arm", f" using the {arm} arm"):
            if marker in text:
                text = text.replace(marker, "", 1)
                text = f"Using the {arm} arm, {text[0].lower() + text[1:]}"
                break
    return text


def compose(step, variant="canonical"):
    if variant not in INSTRUCTION_VARIANTS:
        raise ValueError(f"unknown instruction variant: {variant}")
    if instruction_issues(step):
        return None
    phrases = []
    for arm in ("left", "right"):
        lane = step.get(arm)
        if not lane:
            continue
        phrase = _phrase(lane, arm, variant)
        if phrase not in phrases:
            phrases.append(phrase)
    if len(phrases) == 1:
        return phrases[0] + "."
    left, right = phrases
    if step["dependency"] == "coupled":
        first_arm, first_lane = next(
            (arm, step[arm]) for arm in ("left", "right") if step.get(arm)
        )
        targets = {
            expression(
                (step[arm] or {}).get("target") or (step[arm] or {}).get("source")
            )
            for arm in ("left", "right")
            if step.get(arm)
        }
        primitives = {
            (step[arm] or {}).get("primitive")
            for arm in ("left", "right")
            if step.get(arm)
        }
        if len(targets) == len(primitives) == 1:
            shared = _phrase(first_lane, first_arm, variant)
            shared = shared.replace(f" with the {first_arm} arm", "", 1)
            return f"Use both arms to {shared[0].lower() + shared[1:]}."
        return f"Coordinate both arms to {left[0].lower() + left[1:]} and {right[0].lower() + right[1:]}."
    if variant == "compact_dependency":
        templates = {
            "parallel": "{left} and {lower_right}.",
            "synchronous": "{left} and {lower_right}, completing both actions at the same time.",
            "asymmetric": "While {lower_right}, {lower_left}.",
            "coupled": "{left} while {lower_right}, maintaining shared control and their relative pose.",
            "handover": "{left} while {lower_right}, keeping the object controlled until the receiving arm holds it.",
        }
        return templates[step["dependency"]].format(
            left=left,
            lower_left=left[0].lower() + left[1:],
            right=right,
            lower_right=right[0].lower() + right[1:],
        )
    return DEPENDENCY_TEMPLATES[step["dependency"]].format(
        left=left,
        lower_left=left[0].lower() + left[1:],
        right=right[0].lower() + right[1:],
    )


def local_goal_expression(value):
    """Return a model-visible current-stage goal, never an identifier.

    The goal is part of the grounded current step.  It may describe the
    physical result for which the step is being executed, but must not contain
    a Task ID, a future Primitive sequence, or simulator truth.
    """
    result = expression(value)
    if result:
        result = result.strip().rstrip(".")
    return result


def local_goal_issues(step):
    goal = local_goal_expression(step.get("local_execution_goal"))
    if not goal:
        return [{"code": "LOCAL_EXECUTION_GOAL_MISSING"}]
    lowered = goal.lower()
    forbidden = (
        "task id",
        "episode id",
        "primitive sequence",
        "future primitive",
        "simulator success",
        "ground truth",
    )
    if any(token in lowered for token in forbidden):
        return [{"code": "LOCAL_EXECUTION_GOAL_LEAKAGE", "value": goal}]
    return []


def compose_v7(step, variant="canonical"):
    """Render one concise current-step command.

    The structured step retains the local goal and evidence contract, while
    the model sentence answers only: action, grounded entity, desired local
    relation/state, and an execution-changing constraint.  Simulator-asset
    semantics identify the task-goal entity and a frozen initial-view spatial
    phrase disambiguates repeated instances; verbose Skill prose is never
    repeated in front of the lane command.
    """
    if local_goal_issues(step):
        return None
    base = compose(step, variant)
    if not base:
        return None
    command = base.rstrip(".")
    goal = local_goal_expression(step["local_execution_goal"])
    # A structured local goal that is never sent to the model cannot
    # disambiguate equal Primitive commands across tasks.  Keep only the
    # current-step result; the complete Skill/Task text remains internal.
    if goal.lower() not in command.lower():
        command += f", with the immediate result to {goal}"
    primitives = {
        lane["primitive"] for arm in ("left", "right") if (lane := step.get(arm))
    }
    # The v8 contract expresses Place completion as explicit projected
    # obligations below.  Keep the legacy v3 renderer's reviewed goal phrase
    # intact while avoiding a duplicate phrase in v8 output.
    if "Place" in primitives:
        command = command.replace(" and establish stable support and release it", "")
    # Legacy v3 intentionally retained repeated motion wording in its frozen
    # catalog.  V8 removes the duplicate without changing legacy rendering.
    for arm in ("left", "right"):
        lane = step.get(arm)
        modifier = expression(lane.get("motion_modifier")) if lane else None
        if modifier:
            modifier = modifier.rstrip(".")
            command = command.replace(f" {modifier} {modifier}", f" {modifier}")
    obligations = []
    carry_hold_with_explicit_boundary = primitives == {"Carry", "Hold"} and any(
        expression(lane.get("hold_interval"))
        not in {None, "throughout the accompanying manipulation"}
        for arm in ("left", "right")
        if (lane := step.get(arm)) and lane.get("primitive") == "Hold"
    )
    if "Carry" in primitives and (
        primitives != {"Carry", "Hold"} or carry_hold_with_explicit_boundary
    ):
        # This wording is part of the published v7 renderer contract.  Keep
        # the participial form used by every released v7 condition so runtime
        # reconstruction remains byte-identical to the training input.
        obligations.append("maintaining control throughout the move")
    # Place's projected goal already ends with "then release it" in the v7
    # release.  Do not append a second release obligation at inference.
    if obligations:
        command += ", " + ", and ".join(obligations)
    return command + "."


def variants(step):
    """Return the deduplicated, semantics-preserving renderer family."""
    return tuple(dict.fromkeys(compose(step, name) for name in INSTRUCTION_VARIANTS))
