"""Shared canonical V4 timeline geometry, retained during the review refactor."""

from pathlib import Path
from PIL import Image, ImageDraw

PRIMITIVE_COLORS = {
    "grasp": "#2563eb",
    "lift": "#06b6d4",
    "carry": "#16a34a",
    "place": "#f59e0b",
    "pour": "#9333ea",
    "hold": "#db2777",
    "handover": "#7c3aed",
    "inactive": "#d1d5db",
}
SAMPLE_COLORS = {
    "random_stride": "#16a34a",
    "coverage_boundary": "#7c3aed",
    "terminal_residual": "#0891b2",
    "ordinary_stride8": "#16a34a",
    "physical_event_context": "#f59e0b",
    "physical_event_anchor": "#dc2626",
    "primitive_boundary": "#7c3aed",
}


def _lane_value(segment: dict, lane: str) -> tuple[str, object]:
    """Return the exact visual label and physical identity for one arm lane."""
    name = segment.get(lane, "inactive") or "inactive"
    identity = segment.get(lane + "_identity", segment.get(lane))
    return str(name), identity


def merge_lane_segments(primitives: list[dict], lane: str) -> list[dict]:
    """Merge only adjacent segments that are identical in both label and identity."""
    merged: list[dict] = []
    for primitive in primitives:
        name, identity = _lane_value(primitive, lane)
        if merged:
            previous_name, previous_identity = _lane_value(merged[-1], lane)
        if (
            merged
            and merged[-1]["end_frame"] + 1 == primitive["start_frame"]
            and previous_name == name
            and previous_identity == identity
        ):
            merged[-1]["end_frame"] = primitive["end_frame"]
        else:
            merged.append(dict(primitive))
    validate_lane_segments(primitives, merged, lane)
    return merged


def validate_lane_segments(source: list[dict], merged: list[dict], lane: str) -> None:
    """Fail closed if a rendered lane would disagree with any source card interval."""
    for segment in source:
        name, identity = _lane_value(segment, lane)
        owners = [
            candidate
            for candidate in merged
            if candidate["start_frame"] <= segment["start_frame"]
            and candidate["end_frame"] >= segment["end_frame"]
        ]
        if len(owners) != 1 or _lane_value(owners[0], lane) != (name, identity):
            raise ValueError(
                f"TIMELINE_CARD_MISMATCH lane={lane} "
                f"interval={segment['start_frame']}-{segment['end_frame']} "
                f"primitive={name!r} identity={identity!r}"
            )


def skill_intervals(cards):
    """Render the exact active Skill set without collapsing concurrent goals."""
    intervals = []
    for index, card in enumerate(cards):
        if card.get("origin") == "rejected_template_annotation":
            continue
        active = card.get("active_skills") or []
        identifiers = tuple(skill["skill_id"] for skill in active)
        if not identifiers:
            continue  # An unbound composition is not a new Skill instance.
        names = tuple(skill["skill_name"] for skill in active)
        start, end = card["interval"]
        previous = intervals[-1] if intervals else None
        if (
            previous
            and previous["skill_ids"] == list(identifiers)
            and previous["end_frame"] + 1 == start
            and previous["composition_indices"][-1] + 1 == index
        ):
            previous["end_frame"] = end
            previous["composition_indices"].append(index)
        else:
            intervals.append(
                {
                    "skill_id": " + ".join(identifiers),
                    "skill_ids": list(identifiers),
                    "skill_name": " + ".join(names),
                    "skill_names": list(names),
                    "instruction": card.get("skill_instruction"),
                    "start_frame": start,
                    "end_frame": end,
                    "composition_indices": [index],
                    "status": "REFERENCE_INSTANCE",
                    "goal_completion": " / ".join(
                        skill.get("goal_completion", "UNKNOWN") for skill in active
                    ),
                    "boundary_evidence": None,
                    "binding_provider": "active lane skill_ref",
                    "unresolved": [],
                }
            )
    return intervals


def render_timeline(
    path: Path,
    title: str,
    frames: int,
    skills: list[dict],
    primitives: list[dict],
    data_samples: list[dict],
    *,
    show_data_lane: bool = True,
) -> None:
    """Render every data sample on its own row against the episode-wide time scale."""
    data_top, data_lane_height = 265, 18
    image_height = (
        data_top + max(1, len(data_samples)) * data_lane_height + 65
        if show_data_lane
        else 260
    )
    canvas = Image.new("RGB", (1500, image_height), "white")
    draw = ImageDraw.Draw(canvas)
    x0, x1 = 190, 1460
    draw.text((15, 12), f"{title} | frames={frames}", fill="black")
    lanes = (("SKILL", 55), ("LEFT PRIMITIVE", 125), ("RIGHT PRIMITIVE", 195))
    for label, y in lanes:
        draw.text((15, y + 14), label, fill="black")
        draw.line((x0, y + 48, x1, y + 48), fill="#94a3b8", width=1)

    def bounds(start: int, end: int) -> tuple[int, int]:
        return (
            x0 + round(start / frames * (x1 - x0)),
            x0 + max(1, round((end + 1) / frames * (x1 - x0))),
        )

    for index, skill in enumerate(skills):
        xa, xb = bounds(int(skill["start_frame"]), int(skill["end_frame"]))
        draw.rectangle((xa, 55, xb, 97), fill="#475569", outline="white")
        if xb - xa > 35:
            label = str(skill.get("skill_name") or f"S{index + 1}")
            draw.text(
                (xa + 3, 69), label if xb - xa > 90 else f"S{index + 1}", fill="white"
            )
    for lane, y in (("left", 125), ("right", 195)):
        merged = merge_lane_segments(primitives, lane)
        for primitive in merged:
            xa, xb = bounds(int(primitive["start_frame"]), int(primitive["end_frame"]))
            name = primitive.get(lane, "inactive") or "inactive"
            color = PRIMITIVE_COLORS.get(str(name).lower(), "#64748b")
            draw.rectangle((xa, y, xb, y + 42), fill=color, outline="white")
            if xb - xa > 42:
                draw.text(
                    (xa + 3, y + 13),
                    str(name),
                    fill="white" if name != "inactive" else "black",
                )
    if show_data_lane:
        draw.text((15, data_top - 5), "TRAIN DATA", fill="black")
    for index, sample in enumerate(data_samples if show_data_lane else []):
        frame = int(sample["frame"])
        valid = int(sample["valid"])
        xa = x0 + round(frame / frames * (x1 - x0))
        xb = x0 + round(min(frame + valid, frames - 1) / frames * (x1 - x0))
        y = data_top + index * data_lane_height
        kind = sample.get("sample_kind")
        if kind is None:  # Compatibility for unsampled legacy review inputs.
            kind = (
                "physical_event_context" if sample.get("event") else "ordinary_stride8"
            )
        sample_color = SAMPLE_COLORS[kind]
        draw.text((145, y - 5), f"D{index + 1}", fill=sample_color)
        draw.line((x0, y, x1, y), fill="#cbd5e1", width=2)
        draw.line((xa, y, xb, y), fill=sample_color, width=6)
        draw.ellipse((xa - 3, y - 3, xa + 3, y + 3), fill="#0f172a")
    if show_data_lane:
        draw.text(
            (190, image_height - 35),
            "green=uniform stride | purple=Primitive boundary windows | black=input t",
            fill="#334155",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
