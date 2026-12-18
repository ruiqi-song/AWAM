"""Real-robot task, authored specification and instruction contracts."""

from copy import deepcopy
import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
import re

from awam.contracts.robodojo import QUIET, composition, phrase, RoboDojoPlannedCondition
from awam.contracts.primitive import ExecutionBudget
from awam.memory.layered import LayeredPlannerMemory

TASKS = json.loads(Path(__file__).with_name("real_tasks.json").read_text())

TASK_NAMES = {
    alias: name
    for name, item in TASKS.items()
    for alias in (name, *item["source_tasks"])
}


def task_definition(task):
    return TASKS[TASK_NAMES[task]]


def canonical_task(task):
    return TASK_NAMES[task]


def project_episode(record):
    """Rename task-level metadata without changing Primitive instructions/actions."""
    source = record.get("source_task", record["task"])
    name = canonical_task(source)
    return dict(
        record,
        task=name,
        source_task=source,
        source_instruction=record.get("source_instruction", record.get("instruction")),
        instruction=TASKS[name]["instruction"],
    )


DEFAULT_SPEC = Path(__file__).with_name("real_primitive_spec.md")


def load_spec(path=DEFAULT_SPEC):
    text = Path(path).read_text()
    goals = {}
    allowed = {}
    task = None
    in_primitives = False
    block = None
    for raw in text.splitlines():
        line = re.sub(r"\\([.\-])", r"\1", raw.strip())
        if line.startswith("## 分任务"):
            in_primitives = True
        heading = re.fullmatch(r"### `([^`]+)`", line)
        if heading:
            task = heading[1]
            allowed.setdefault(task, set())
            continue
        if line.startswith("```"):
            if block is None:
                block = []
            else:
                if task and block:
                    allowed[task].add("\n".join(block))
                block = None
            continue
        if block is not None:
            if line:
                block.append(line)
            continue
        if not task or not line.startswith("- "):
            continue
        sentence = line[2:]
        if not in_primitives:
            goals.setdefault(task, sentence)
        elif sentence.startswith(("Grasp ", "Place ", "Push ")) and sentence.endswith(
            "."
        ):
            allowed[task].add(sentence)
    return goals, allowed


def instruction_in_spec(task, instruction, path=DEFAULT_SPEC):
    _, allowed = load_spec(path)
    if instruction in allowed.get(task, set()):
        return True
    if "\n" in instruction:
        return False

    # Preserve the observed arm; the document's left/right examples share wording.
    def normalize(s):
        return re.sub(r"with the (left|right) arm\.", "with the arm.", s)

    return normalize(instruction) in {normalize(s) for s in allowed.get(task, set())}


LEGACY_CONTRACT = "piper-real-standard-instructions/v1"

CONTRACT = "piper-real-standard-instructions/v2"


def validate_explicit_event_semantics(document):
    """Reject contradictions where the source supplies explicit task evidence."""
    task = canonical_task(document["task"])
    for event in document.get("review_events", []):
        if (
            task == "complete_openspace"
            and event.get("letter")
            and event.get("position")
        ):
            position = int(event["position"])
            if not 1 <= position <= 9 or "OPENSPACE"[position - 1] != event["letter"]:
                raise ValueError("source letter/word position contradiction")
        if task != "complete_equation":
            continue
        match = re.fullmatch(
            r"(\d+)\s*([+\-−×*÷/])\s*(\d+)\s*=\s*(\d+)", event.get("equation", "")
        )
        if not match:
            continue
        a, op, b, answer = match.groups()
        a, b, answer = int(a), int(b), int(answer)
        if op in {"÷", "/"} and b == 0:
            raise ValueError("source equation divides by zero")
        result = {
            "+": lambda: a + b,
            "-": lambda: a - b,
            "−": lambda: a - b,
            "×": lambda: a * b,
            "*": lambda: a * b,
            "÷": lambda: a / b,
            "/": lambda: a / b,
        }[op]()
        if answer != result:
            raise ValueError("source equation arithmetic contradiction")
        target = event.get("target", "")
        number = re.search(r"(\d+)$", target)
        if number and ("incorrect number" in target) == (int(number[1]) == result):
            raise ValueError(
                "source incorrect-answer role contradicts current equation"
            )


def project_document(document, *, contract=CONTRACT):
    """Canonicalize names consistently within an episode, preserving geometry.

    Guard names are indefinite roles: the source Place destination binds left
    versus right for the whole episode. This never changes the source timeline.
    """
    validate_explicit_event_semantics(document)
    result = deepcopy(document)
    task = canonical_task(document["task"])
    aliases = {}
    if task == "arrange_numbers":
        aliases = {f"square {i}": f"the square {i}" for i in (1, 2, 3)}
    elif task == "stack_block" and contract == CONTRACT:
        aliases = {"red block": "the red block"}
    elif task == "arrange_chess":
        aliases = {"king": "the king", "the king": "the king"}
        sides = {}
        for lane in document["lanes"].values():
            for segment in lane:
                args = segment.get("arguments") or {}
                target = args.get("target")
                if segment["primitive"] != "Place" or target not in {
                    "a guard",
                    "another guard",
                }:
                    continue
                reference = args.get("placement_relation", "")
                side = (
                    "left"
                    if "left" in reference
                    else "right" if "right" in reference else None
                )
                if side is None or (target in sides and sides[target] != side):
                    raise ValueError("ambiguous source guard placement role")
                sides[target] = side
        if len(sides) == 2 and len(set(sides.values())) != 2:
            raise ValueError("distinct guards have conflicting canonical destinations")
        if contract == LEGACY_CONTRACT:
            aliases.update(
                {
                    target: "a guard" if side == "left" else "another guard"
                    for target, side in sides.items()
                }
            )
    for lane in result["lanes"].values():
        for segment in lane:
            if segment["primitive"] in QUIET:
                continue
            args = segment.get("arguments") or {}
            target = args.get("target")
            if (
                contract == LEGACY_CONTRACT
                and task == "arrange_chess"
                and target in {"a guard", "another guard"}
                and target not in aliases
            ):
                raise ValueError("guard lacks source-bound left/right role")
            args["target"] = aliases.get(target, target)
            # Source access hints remain in source_lanes, outside the public Grasp schema.
            if segment["primitive"] == "Grasp":
                args.pop("source", None)
            if segment["primitive"] == "Place":
                if task == "arrange_numbers":
                    args["placement_relation"] = re.sub(
                        r"(?<!the )\bsquare ([123])\b",
                        r"the square \1",
                        args["placement_relation"],
                    )
                elif task == "arrange_chess" and contract == CONTRACT:
                    reference = args["placement_relation"]
                    if args["target"] == "the king":
                        args["placement_relation"] = (
                            "at the middle of the bottom of the rice grid"
                        )
                    elif "left" in reference:
                        args["placement_relation"] = (
                            "at the bottom-left of the rice grid"
                        )
                    elif "right" in reference:
                        args["placement_relation"] = (
                            "at the bottom-right of the rice grid"
                        )
                    else:
                        raise ValueError(
                            "guard destination lacks source left/right evidence"
                        )
                elif task == "spell_robotics" and contract == CONTRACT:
                    reference = args["placement_relation"]
                    positions = {
                        "on the leftmost side": 1,
                        "to the right of the letter R": 2,
                        "to the right of the letter O next to the letter R": 3,
                        "to the right of the letter B": 4,
                        "to the right of the letter O next to the letter B": 5,
                        "to the right of the letter T": 6,
                        "to the right of the letter I": 7,
                        "to the right of the letter C": 8,
                    }
                    if reference in positions:
                        args["placement_relation"] = (
                            f"in position {positions[reference]} of the word ROBOTICS"
                        )
                elif task == "arrange_chess":
                    args["placement_relation"] = {
                        "the king": "at the middle of the bottom of the rice grid",
                        "a guard": "at the bottom-left of the rice grid",
                        "another guard": "to the right of the king",
                    }[args["target"]]
            segment["arguments"] = args
    return result, {k: v for k, v in aliases.items() if k != v}


def render_composition(left, right, *, task, contract=CONTRACT):
    """Render exact standardized sentences; precise source metadata is retained."""
    _, lanes, mode = composition(left, right)
    sentences = []
    for arm, lane in lanes.items():
        name = lane["primitive"]
        if name in QUIET:
            continue
        args = lane["arguments"]
        if args.get("collaborate"):
            raise ValueError("no real shared-operation instruction standard supplied")
        if name == "Grasp":
            access = ""
            if contract == CONTRACT:
                if canonical_task(task) == "complete_openspace":
                    access = " from the given options"
                elif canonical_task(task) == "complete_equation" and args[
                    "target"
                ].startswith("the incorrect number "):
                    access = " from the right of the equals sign"
            text = f"Grasp {args['target']}{access} with the {arm} arm."
        elif name == "Place":
            word = {
                "spell_robotics": "ROBOTICS",
                "complete_openspace": "OPENSPACE",
            }.get(canonical_task(task))
            position = (
                re.fullmatch(
                    r"in position (\d+) of the word " + word, args["placement_relation"]
                )
                if word
                else None
            )
            if position and (
                not 1 <= int(position[1]) <= len(word)
                or args["target"].rsplit(" ", 1)[-1] != word[int(position[1]) - 1]
            ):
                raise ValueError(
                    "Primitive letter does not match requested word position"
                )
            text = f"Place {args['target']} {args['placement_relation']} with the {arm} arm."
        elif (
            task_definition(task).get("primitive_instruction_source")
            == "source_annotations"
        ):
            source_text = phrase(name, args, arm)
            text = source_text[0].upper() + source_text[1:] + "."
        else:
            raise ValueError(f"no real instruction standard supplied for {name}")
        standards = task_definition(task).get("primitive_instructions", [])
        if (
            standards
            and text.replace("with the left arm.", "with the right arm.")
            not in standards
        ):
            raise ValueError(f"instruction absent from user standard: {text}")
        sentences.append(text)
    if (
        contract == CONTRACT
        and canonical_task(task) == "spell_robotics"
        and lanes["left"]["primitive"] == "Reset"
        and lanes["right"]["primitive"] == "Grasp"
        and lanes["right"]["arguments"]["target"] == "the letter T"
    ):
        return (
            "Perform both actions simultaneously:\nReturn the left arm to its rest position.\nGrasp the letter T with the right arm.",
            lanes,
            mode,
        )
    return " ".join(sentences) or None, lanes, mode


PUBLIC_ACTION_CONTRACT = "piper-real-place/v2"


def public_action(action):
    """Authorized real-only public rename; retain references and source metadata."""
    result = deepcopy(action)
    if isinstance(result, dict):
        for lane in result.values():
            if isinstance(lane, dict) and lane.get("primitive") == "place_precise":
                lane["primitive"] = "Place"
    return result


@dataclass(frozen=True)
class RealConditionStep:
    step_id: str
    left: dict | None
    right: dict | None
    local_execution_goal: str
    benchmark: str = "real_robot"
    task: str | None = None
    instruction_contract: str | None = None
    execution_budget: ExecutionBudget = ExecutionBudget(
        max_wam_calls=1, max_action_steps=28, termination_stable_steps=1
    )

    @property
    def required_reset_arms(self):
        return (
            ("left",)
            if self.local_execution_goal.startswith(
                "Perform both actions simultaneously:"
            )
            else ()
        )

    def validate(self):
        if self.instruction_contract in {
            "piper-real-standard-instructions/v1",
            "piper-real-standard-instructions/v2",
        }:
            text, _, _ = render_composition(
                self.left,
                self.right,
                task=self.task,
                contract=self.instruction_contract,
            )
        else:
            text, _, _ = composition(self.left, self.right)
        if not self.step_id or text != self.local_execution_goal:
            raise ValueError("real condition differs from its full source instruction")
        for lane in (self.left, self.right):
            if lane and lane["primitive"] not in {
                "Grasp",
                "Place",
                "Push",
                "Reset",
                "inactive",
            }:
                raise ValueError("unsupported real-robot operation")
        self.execution_budget.validate()


def load_real_conditions(root: Path, task: str):
    memory = LayeredPlannerMemory(root, benchmark="real_robot")
    memory.verify_integrity()
    memory.require_task(task)
    records = [
        json.loads(line)
        for line in (Path(root) / "lineage/expert_task_records.jsonl")
        .read_text()
        .splitlines()
    ]
    entries = {}
    for record in records:
        if record["task"] != task:
            continue
        if record["split"] != "train":
            raise ValueError("real Memory may contain only training priors")
        for part in record["compositions"]:
            if (
                part.get("executable") is False
                or part.get("training_eligible") is False
                or not part["instruction"]
                or part["interval"][1] - part["interval"][0]
                < memory.manifest.get("minimum_valid_steps", 8)
            ):
                continue
            identity = hashlib.sha256(
                json.dumps(
                    [task, part["lanes"], part["instruction"]], sort_keys=True
                ).encode()
            ).hexdigest()
            if identity in entries:
                continue
            step = RealConditionStep(
                identity,
                part["lanes"]["left"],
                part["lanes"]["right"],
                part["instruction"],
                task=task,
                instruction_contract=memory.manifest.get("instruction_contract"),
            )
            step.validate()
            active = [
                a
                for a in ("left", "right")
                if part["lanes"][a]["primitive"] not in {"inactive", "Reset"}
            ]
            entries[identity] = RoboDojoPlannedCondition(
                step,
                part["instruction"],
                identity,
                active[0] if len(active) == 1 else "both",
                identity,
                source_provenance=(
                    dict(
                        task=task,
                        source_task=record.get("source_task", task),
                        episode=record["episode"],
                        split="train",
                    ),
                ),
            )
    if not entries:
        raise ValueError("no train-supported real conditions")
    return list(entries.values())
