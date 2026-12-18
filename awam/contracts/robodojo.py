"""RoboDojo source Primitive contract and exact released instruction language.

This benchmark contract coexists with the BiCoord renderer in ``conditions``.
Source annotation boundaries are timing provenance, not verified completion.
"""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from awam.contracts.primitive import ExecutionBudget

TEMPLATE_CONTRACT = "robodojo-natural-language-templates/v1"
ONTOLOGY_CONTRACT = "robodojo-source-primitive-ontology/v1"

# Native task instruction, shared by Memory, freezing and inference. Only the
# known obsolete website sentence is corrected; explicit alternative goals stay intact.
CANONICAL_TASK_INSTRUCTIONS = {
    "organize_table": "Place the alarm clock on the drawer, put the figurine on the stand, place the mouse on the mouse pad, and push the keyboard into the frame.",
}
LEGACY_TASK_INSTRUCTIONS = {
    "organize_table": "Place the mouse on the mouse pad, push the keyboard into the frame, put the figurine on the stand, place the alarm clock on the drawer, then open the drawer and put all remaining miscellaneous items inside.",
}


def canonical_task_instruction(task, instruction):
    text = instruction.strip()
    if text == LEGACY_TASK_INSTRUCTIONS.get(task):
        return CANONICAL_TASK_INSTRUCTIONS[task]
    return text


QUIET = {"Reset", "inactive", "Observe"}
HOLD = {
    "keep clear while the other T-shaped block is moved": "clear",
    "keep the opening on the table facing the blocks": "with its opening on the table facing the blocks",
    "keep ready while the dustpan is positioned": "ready",
    "keep it stable while the pens are placed into it": "steady",
    "keeping it clear while the other block is repositioned": "clear",
    "keeping it ready for sweeping": "ready for sweeping",
    "keeping it positioned to collect the blocks": "in position to receive the blocks",
    "keep it clear while the other block is picked up": "clear",
    "keep it clear while the red block is placed": "clear",
    "keep its opening toward the blocks": "with its opening facing the blocks",
    "keep it ready while the dustpan is positioned": "ready",
}
REQUIRED = {
    "Grasp": ["target"],
    "Carry": ["target", "destination"],
    "Close": ["target"],
    "Handover": ["target", "giver_arm", "receiver_arm"],
    "Hold": ["target"],
    "Place": ["target", "placement_relation"],
    "Pour": ["contents", "source", "receiver_container"],
    "Twist": ["target", "axis_reference", "direction"],
    "Press": ["target_part"],
    "Push": ["target", "push_goal"],
    "Strike": ["target", "tool"],
    "Insert": ["object", "target"],
    "Use_tool": ["tool", "effect", "target", "goal"],
    "operate_device": ["device", "control_action"],
}


def boolean(value):
    if type(value) is bool:
        return value
    if value in ("true", "false"):
        return value == "true"
    raise ValueError(f"invalid boolean: {value!r}")


def normalize(segment, arm):
    if arm not in ("left", "right"):
        raise ValueError(f"invalid arm: {arm}")
    n = segment["primitive"]
    a = dict(segment.get("arguments") or {})
    if n in QUIET:
        return a
    if n not in REQUIRED:
        raise ValueError(f"unknown primitive: {n}")
    for k in REQUIRED[n]:
        if not isinstance(a.get(k), str) or not a[k].strip():
            raise ValueError(f"{n}: missing {k}")
        a[k] = a[k].strip().rstrip(".")
    # New source annotations omit this flag for independent arm operations.
    # An absent flag never implies cooperation; explicit malformed values fail.
    a["collaborate"] = boolean(a.get("collaborate", False))
    if n != "Handover":
        a.setdefault("arm", arm)
        if a["arm"] not in (arm, "both"):
            raise ValueError("arm/lane conflict")
    else:
        if {a["giver_arm"], a["receiver_arm"]} != {"left", "right"}:
            raise ValueError("invalid handover direction")
        # New annotations include each lane's arm as metadata. Direction is
        # defined by giver/receiver; lane metadata must not make the pair differ.
        if a.get("arm", arm) not in (arm, "both"):
            raise ValueError("arm/lane conflict")
        a.pop("arm", None)
    if n == "Place":
        a["precise"] = boolean(a.get("precise", False))
    if n == "Hold" and a.get("hold_relation"):
        if a["hold_relation"] in HOLD:
            a["hold_relation"] = HOLD[a["hold_relation"]]
        else:
            # New annotation slots are authoritative, not an old phrase
            # whitelist. Preserve new wording; retain existing known aliases.
            if not isinstance(a["hold_relation"], str):
                raise ValueError("Hold relation must be a string")
            a["hold_relation"] = a["hold_relation"].strip().rstrip(".")
    if n == "Carry" and a["destination"] == "the handover position":
        a["destination"] = "to the handover position"
    if n == "Carry" and a["destination"] == "suspended in the air":
        a["destination"] = "to a position suspended in the air"
    if n == "Twist":
        if a["direction"] not in ("clockwise", "anticlockwise"):
            raise ValueError("invalid rotation direction")
        a.pop("goal_condition", None)
    if n == "Use_tool":
        if a["tool"] == "broom":
            a["tool"] = "the broom"
        if a["target"] == "blocks":
            a["target"] = "the blocks"
    if n == "operate_device" and (a["device"], a["control_action"]) != (
        "the toaster",
        "pressing the lever",
    ):
        raise ValueError("unsupported device operation")
    return a


def phrase(n, a, arm=None):
    """A complete verb phrase without sentence punctuation; shared uses no arm."""
    suffix = f" with the {arm} arm" if arm else ""
    t = a.get("target")
    if n == "Grasp":
        return f"grasp {t}{suffix}"
    if n == "Carry":
        return f'move {t} {a["destination"]}{suffix}'
    if n == "Close":
        return f"close {t} completely{suffix}"
    if n == "Hold":
        return (
            f"hold {t}"
            + (f' {a["hold_relation"]}' if a.get("hold_relation") else "")
            + suffix
        )
    if n == "Place":
        return (
            "precisely place " if a["precise"] else "place "
        ) + f'{t} {a["placement_relation"]}{suffix}'
    if n == "Handover":
        return f'pass {t} from the {a["giver_arm"]} arm to the {a["receiver_arm"]} arm, releasing it only after the receiving arm holds it'
    if n == "Pour":
        return f'pour {a["contents"]} from {a["source"]} into {a["receiver_container"]}{suffix}'
    if n == "Twist":
        return f'twist {t} {a["direction"]} around the axis of {a["axis_reference"]}{suffix}'
    if n == "Press":
        goal = a.get("press_goal", "").strip()
        return (
            f'press {a["target_part"]}'
            + (" once" if goal == "once" else "")
            + suffix
            + (f' to {goal.removeprefix("to ")}' if goal and goal != "once" else "")
        )
    if n == "Push":
        goal = a["push_goal"]
        parts = re.split(r" so (?:that )?", goal, maxsplit=1)
        return f"push {t} {parts[0]}{suffix}" + (
            f" so that {parts[1]}" if len(parts) == 2 else ""
        )
    if n == "Insert":
        return f'insert {a["object"]} into {t}{suffix}'
    if n == "Strike":
        return (
            f'use the {arm} arm to strike {t} with {a["tool"]}'
            if arm
            else f'strike {t} with {a["tool"]}'
        )
    if n == "Use_tool":
        return f'use {a["tool"]}{suffix} to {a["effect"]} {t} {a["goal"]}'
    if n == "operate_device":
        return f'operate {a["device"]}{suffix} by {a["control_action"]}' + (
            f' until {a["device_goal_state"]}' if a.get("device_goal_state") else ""
        )
    raise ValueError(n)


def composition(left, right):
    original = {
        arm: value if value is not None else {"primitive": "inactive"}
        for arm, value in (("left", left), ("right", right))
    }
    lanes = {
        arm: {"primitive": s["primitive"], "arguments": normalize(s, arm)}
        for arm, s in original.items()
    }
    active = [(arm, s) for arm, s in lanes.items() if s["primitive"] not in QUIET]
    if not active:
        return None, lanes, "NO_MANIPULATION"
    if len(active) == 2 and any(s["arguments"]["collaborate"] for _, s in active):
        lane, r = [s for _, s in active]
        roles = [
            {k: v for k, v in s["arguments"].items() if k not in ("arm", "collaborate")}
            for s in (lane, r)
        ]
        if lane["primitive"] != r["primitive"] or roles[0] != roles[1]:
            raise ValueError("shared action has conflicting operations or roles")
        # Either source lane may declare cooperation for the same operation.
        explicit_both = any(s["arguments"].get("arm") == "both" for _, s in active)
        for _, s in active:
            s["arguments"]["collaborate"] = True
            if explicit_both and s["primitive"] != "Handover":
                s["arguments"]["arm"] = "both"
    if any(s["primitive"] == "Handover" for _, s in active):
        if (
            len(active) != 2
            or any(s["primitive"] != "Handover" for _, s in active)
            or active[0][1] != active[1][1]
            or not active[0][1]["arguments"]["collaborate"]
        ):
            raise ValueError("handover pair conflict")
        text = phrase("Handover", active[0][1]["arguments"])
        mode = "handover"
    elif len(active) == 2:
        lane, r = [s for _, s in active]
        la, ra = lane["arguments"], r["arguments"]
        both = la.get("arm") == "both" or ra.get("arm") == "both"
        eq = {k: v for k, v in la.items() if k != "arm"} == {
            k: v for k, v in ra.items() if k != "arm"
        }
        shared = (
            lane["primitive"] == r["primitive"]
            and eq
            and la["collaborate"]
            and ra["collaborate"]
        )
        if both and (not shared or la.get("arm") != "both" or ra.get("arm") != "both"):
            raise ValueError("both arm conflict")
        if shared:
            text = "use both arms to " + phrase(lane["primitive"], la)
            mode = "annotation_shared_action"
        else:
            text = ", and ".join(
                phrase(s["primitive"], s["arguments"], arm) for arm, s in active
            )
            mode = "parallel_roles"
    else:
        arm, s = active[0]
        if s["arguments"].get("arm") == "both":
            raise ValueError("both arm conflict")
        text = phrase(s["primitive"], s["arguments"], arm)
        mode = "single"
    return text[0].upper() + text[1:] + ".", lanes, mode


@dataclass(frozen=True)
class RoboDojoConditionStep:
    """Released semantic lanes without simulated physical truth."""

    step_id: str
    left: dict[str, Any] | None
    right: dict[str, Any] | None
    local_execution_goal: str
    benchmark: str = "robodojo"
    template_contract: str = TEMPLATE_CONTRACT
    execution_budget: ExecutionBudget = ExecutionBudget(
        max_wam_calls=1, max_action_steps=28, termination_stable_steps=1
    )

    def validate(self) -> None:
        if (
            not self.step_id
            or self.benchmark != "robodojo"
            or self.template_contract != TEMPLATE_CONTRACT
        ):
            raise ValueError("invalid RoboDojo condition identity")
        instruction, _, _ = composition(self.left, self.right)
        if not instruction or instruction != self.local_execution_goal:
            raise ValueError(
                "RoboDojo condition does not match its complete source lanes"
            )
        self.execution_budget.validate()


@dataclass(frozen=True)
class RoboDojoPlannedCondition:
    step: RoboDojoConditionStep
    condition: str
    released_step_id: str
    arm: str
    source_step_id: str
    record_index: int = 0
    source_provenance: tuple[dict[str, Any], ...] = ()


def load_released_conditions(
    dataset_root: str | Path,
    task: str,
    *,
    split: str = "all",
) -> list[RoboDojoPlannedCondition]:
    """Load a hash-bound task catalog, never demonstration frame cursors.

    Window-eligible compositions across all published episodes contribute by default.
    An explicit split optionally restricts provenance; dataset files are unchanged.
    Only INCLUDED compositions contribute
    capabilities. Every canonical command
    is re-rendered from its released semantic arguments before acceptance.
    This checks the language contract, not robot grounding or physical success.
    """
    root = Path(dataset_root)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    if manifest.get("schema") != "robodojo-primitive-release/v1":
        raise ValueError("unsupported RoboDojo Primitive release schema")
    if manifest.get("template_contract") != TEMPLATE_CONTRACT:
        raise ValueError("unsupported RoboDojo instruction template contract")
    minimum = manifest.get("action_contract", {}).get("min_valid_steps")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("RoboDojo release lacks a valid minimum-window policy")
    artifacts = manifest.get("artifacts_sha256", {})
    for name in (
        "compositions.jsonl",
        "ontology_contract.json",
        "instruction_templates.md",
    ):
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if artifacts.get(name) != actual:
            raise ValueError(f"RoboDojo release hash mismatch: {name}")
    ontology = json.loads((root / "ontology_contract.json").read_text())
    expected = {name: fields for name, fields in REQUIRED.items()}
    actual = {
        name: row.get("required_slots")
        for name, row in ontology.get("primitives", {}).items()
    }
    legacy = {**expected, "Twist": expected["Twist"] + ["goal_condition"]}
    if ontology.get("schema") != ONTOLOGY_CONTRACT or (
        actual != expected and actual != legacy
    ):
        raise ValueError(
            "RoboDojo release ontology does not match the runtime contract"
        )
    if split not in {"all", "train", "development", "confirmation"}:
        raise ValueError(f"unsupported release split: {split}")
    entries: dict[str, dict[str, Any]] = {}
    with (root / "compositions.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if (
                row.get("task") != task
                or (split != "all" and row.get("split") != split)
                or row.get("status") != "INCLUDED"
            ):
                continue
            # The release's inclusive endpoints provide end-start native
            # next-state transitions. A shorter composition has no source
            # training windows, despite its annotation status being INCLUDED.
            start, end = row["interval"]
            if end - start < minimum:
                continue
            lanes = row["normalized_lanes"]
            instruction, normalized, mode = composition(
                lanes.get("left"), lanes.get("right")
            )
            if (
                instruction != row["instruction"]
                or mode != row["mode"]
                or normalized != lanes
            ):
                raise ValueError(
                    f'RoboDojo released instruction mismatch: {task}/{row["episode"]}/{row["card"]}'
                )
            active = {
                side: lane if lane["primitive"] not in QUIET else None
                for side, lane in normalized.items()
            }
            canonical = dict(
                task=task,
                step=active,
                instruction=instruction,
                template_contract=TEMPLATE_CONTRACT,
            )
            condition_id = (
                "robodojo:"
                + hashlib.sha256(
                    json.dumps(
                        canonical,
                        sort_keys=True,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest()
            )
            entry = entries.setdefault(
                condition_id, dict(instruction=instruction, lanes=active, sources=[])
            )
            entry["sources"].append(
                {
                    key: row[key]
                    for key in (
                        "task",
                        "episode",
                        "split",
                        "card",
                        "interval",
                        "annotation_sha256",
                    )
                }
            )
    if not entries:
        raise ValueError(
            f"no released RoboDojo Primitive conditions for {task}/{split}"
        )
    result = []
    for condition_id, entry in entries.items():
        active = [side for side, lane in entry["lanes"].items() if lane is not None]
        step = RoboDojoConditionStep(
            step_id=condition_id,
            local_execution_goal=entry["instruction"],
            **entry["lanes"],
        )
        step.validate()
        result.append(
            RoboDojoPlannedCondition(
                step=step,
                condition=entry["instruction"],
                released_step_id=condition_id,
                arm="both" if len(active) == 2 else active[0],
                source_step_id=condition_id,
                source_provenance=tuple(entry["sources"]),
            )
        )
    return result


__all__ = [
    "TEMPLATE_CONTRACT",
    "ONTOLOGY_CONTRACT",
    "QUIET",
    "HOLD",
    "REQUIRED",
    "boolean",
    "normalize",
    "phrase",
    "composition",
    "RoboDojoConditionStep",
    "RoboDojoPlannedCondition",
    "load_released_conditions",
]
