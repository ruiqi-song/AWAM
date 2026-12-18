"""Source annotation coverage, composition cuts and task slot validation."""

import re
from pathlib import Path
from awam.contracts.robodojo import REQUIRED, QUIET

FIXED = {"arm", "effector", "giver_arm", "receiver_arm", "precise", "collaborate"}


def text_key(value):
    return " ".join(value.split())


def parse_whitelist(path: Path):
    tasks = {}
    task = kind = action = slot = None
    notes = False
    buffer = []

    def flush():
        if task and action and slot:
            # Accept the source document's reversed curly quote typography as well.
            values = re.findall(r'[“”"]([^“”"]*)[“”"]', "\n".join(buffer))
            if not values:
                plain = "\n".join(buffer).replace("**", "").strip()
                if plain:
                    values = [plain]
            target = (
                tasks[task]
                .setdefault(kind, {})
                .setdefault(action, {})
                .setdefault(slot, [])
            )
            for value in values:
                if value.strip() and value not in target:
                    target.append(value)
        buffer.clear()

    for raw in path.read_text().splitlines():
        line = re.sub(r"\\(.)", r"\1", raw)
        match = re.fullmatch(r"#\s+\d+\s+(\w+)\s*", line)
        if match:
            flush()
            task = match[1]
            tasks[task] = {}
            kind = action = slot = None
            notes = False
            continue
        if line.startswith("## "):
            flush()
            slot = action = None
            section = line[3:].strip()
            notes = section not in ("Primitive", "Skill")
            kind = section
            continue
        if line.startswith("### ") and task and not notes:
            flush()
            action = line[4:].strip()
            slot = None
            # A few Skill entries are under a Primitive heading in the source.
            kind = "Primitive" if action in REQUIRED or action in QUIET else "Skill"
            continue
        if notes or not task or not action:
            continue
        match = re.match(r"\*\*\s*(\w+)\s*:\s*(.*)", line)
        if match:
            flush()
            slot = match[1]
            buffer.append(match[2])
            continue
        if slot:
            buffer.append(line)
    flush()
    return {
        "schema": "robodojo-task-slot-whitelist/v1",
        "fixed_slots_excluded": sorted(FIXED),
        "tasks": tasks,
        "matching": "Markdown escapes decoded; whitespace normalized for membership only; no case/article/spelling aliases; review notes excluded",
    }


def slot_issues(document, whitelist):
    result = []
    for kind, segments in [
        (
            "Primitive",
            [(side, s) for side, lane in document["lanes"].items() for s in lane],
        ),
        ("Skill", [("skill", s) for s in document["skills"]]),
    ]:
        for side, s in segments:
            action = s.get("primitive", s.get("skill_name"))
            args = s.get("arguments") or {}
            if action in QUIET or str(action).lower() == "reset":
                continue
            allowed = (
                whitelist["tasks"]
                .get(document["task"], {})
                .get(kind, {})
                .get(action, {})
            )
            for key, value in args.items():
                if key in FIXED or not isinstance(value, str) or not value.strip():
                    continue
                if text_key(value) not in {text_key(v) for v in allowed.get(key, [])}:
                    result.append(
                        {
                            "task": document["task"],
                            "episode": document["episode"],
                            "lane": side,
                            "kind": kind,
                            "action": action,
                            "slot": key,
                            "value": value,
                            "interval": [s["start_frame"], s["end_frame"]],
                            "reason": "VALUE_NOT_IN_TASK_SLOT_WHITELIST",
                        }
                    )
    return result


def validate_lane(segments: list[dict], frames: int, label: str) -> None:
    if (
        not segments
        or segments[0]["start_frame"] != 0
        or segments[-1]["end_frame"] != frames - 1
    ):
        raise ValueError(f"{label}: incomplete coverage")
    for index, segment in enumerate(segments):
        if segment["start_frame"] > segment["end_frame"]:
            raise ValueError(f"{label}: reversed interval {index}")
        if index and segment["start_frame"] != segments[index - 1]["end_frame"] + 1:
            raise ValueError(f"{label}: gap or overlap at {index}")


def annotation_segments(data: dict) -> list[dict]:
    cuts = sorted(
        {0, data["total_frames"]}
        | {s["end_frame"] + 1 for lane in data["lanes"].values() for s in lane}
    )
    rows = []
    for index, (start, stop) in enumerate(zip(cuts, cuts[1:]), 1):
        lanes = {
            arm: next(
                s
                for s in data["lanes"][arm]
                if s["start_frame"] <= start <= s["end_frame"]
            )
            for arm in ("left", "right")
        }
        skill = next(
            (s for s in data["skills"] if s["start_frame"] <= start <= s["end_frame"]),
            None,
        )
        rows.append(
            {
                "card": index,
                "start": start,
                "end": stop - 1,
                "left": lanes["left"],
                "right": lanes["right"],
                "skill": skill,
            }
        )
    return rows
