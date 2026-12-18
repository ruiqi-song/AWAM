"""Publish the full BiCoord AWAM Memory v5 layered corpus.

Each Task Family is induced from every PrimitiveWAM v11 expert annotation for
that task. Stable role/Primitive evidence, one representative solution
backbone, and the union of catalog-closed Primitive compositions are retained;
per-episode routes and support remain private lineage evidence.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

from train_awam.memory.bicoord_family_design import (
    align_bicoord_family,
    expert_route_preference,
)
from awam.contracts.common import file_sha256 as _sha

from awam.planner.primitives import primitive_lane_call
from awam.memory.bindings import load_task_binding_row

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_SOURCE = ROOT / "train_awam/data/prior_memory_bicoord"
DEFAULT_PRIMITIVE_SOURCE = DEFAULT_TASK_SOURCE / "global/primitive.md"
DEFAULT_CATALOG = (
    ROOT / "data/datasets/primitivewam_11/condition_catalog_v1/catalog.json"
)
DEFAULT_INSTRUCTION_ROOT = (
    ROOT / "third_party/BiCoord-Bench/description/task_instruction"
)
DEFAULT_ANNOTATIONS = ROOT / "data/datasets/primitivewam_11/annotations"
DEFAULT_OUTPUT = ROOT / "train_awam/data/prior_memory_bicoord"
TASK_FAMILY_SUITE = "bicoord"
TASK_FAMILY_REGIME = "prior"


def _resolve(path: Path) -> Path:
    return (path if path.is_absolute() else ROOT / path).resolve()


def _label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sections(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in path.read_text().split("\n## ")[1:]:
        title, separator, body = part.partition("\n")
        if separator:
            result[title.strip()] = body.strip() + "\n"
    return result


def _frontmatter(metadata: dict[str, Any], body: str) -> str:
    return (
        "---\n"
        + yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
        + "---\n\n"
        + body
    )


def _task_goal(instruction_root: Path, task: str) -> str:
    value = _load_json(instruction_root / f"{task}.json")
    seen = value.get("seen") or []
    if not seen or not isinstance(seen[0], str):
        raise ValueError(f"official task instruction has no train wording: {task}")
    return seen[0].strip()


# Human-reviewed observable projections of the native check_success methods.
# Exact implementation and tolerances are bound privately in release lineage.
GOAL_CONDITIONS = {
    "balance_roller": "The roller must be centered above the block, with the roller higher than the block. Inspect their actual relative positions; a roller released beside the block does not meet the goal.",
    "build_bridge": "The red bridge block must span both blue supports at the required height, with the supports spaced beneath its two ends. One-sided support or a prism lying between the supports is insufficient.",
    "build_tower_with_blocks": "Build the size-ordered tower: large at the bottom, middle above large, small above middle. Both adjacent pairs must be horizontally aligned and vertically separated as stacked blocks. Both grippers must be open. Preserve the original size identities even when viewpoint changes.",
    "clean_table": "All four original objects must reach the dustbin target region, and both grippers must be open. Three objects collected or an object still controlled by a closed gripper is incomplete.",
    "collect_pens": "All four original pens must reach the pen-holder region, and both grippers must be open. Count each grounded pen once; a nearby pen outside the holder region is still unresolved. Native acceptance uses position, including a raised near-holder case; visual insertion guidance does not expose that hidden positional verdict.",
    "divide_block_tower": "All four blocks must be divided into their two matching-color target regions and form two two-block towers, each aligned above its same-color base. Both grippers must be open.",
    "exchange_mics": "Each original microphone must reach the opposite microphone's designated target position. Preserve the two identities; placing both near one target does not exchange them.",
    "extract_bottom_block_to_top": "The original middle block must be aligned over the black platform, the original upper block above that middle block, and the original bottom block above the original upper block. Preserve the original identities after extraction. Both grippers must be open.",
    "fetch_block_with_roller": "The fetched block must reach the designated target on the elevated table surface, centered at that target rather than merely touching an edge of the tabletop. Extraction from beneath the table is progress, not the final goal.",
    "handover_block_with_bowls": "The receiving bowl must be at its designated gray target, and the block must be at that receiving bowl. A correctly placed empty bowl or a block left loose on the table is incomplete.",
    "jigsaw": "All nine pieces must occupy valid puzzle target positions at the target height. Inspect remaining displaced pieces rather than treating the last demonstrated placement as completion.",
    "match_blocks_with_signs": "Each of the three original blocks must be aligned over its own corresponding gray sign at the required height. Block and sign are paired by their matching size; initial block positions and colors do not define sign order. Ground each block-to-sign match before transfer and preserve it through Handover. A permutation with one block on each wrong sign is not success. If size or correspondence is occluded, keep the match unknown.",
    "place_plate_and_cup": "Both original plate/cup pairs must reach their respective gray target regions, and both grippers must be open. Preserve each pair and its target identity across the second pair's generic plate/cup wording; one completed pair is insufficient. The native check uses each object's horizontal position, so a plausible overlap alone does not establish acceptance.",
    "stack_bowls": "All four original bowls must form one vertically ordered stack with horizontally aligned centers and distinct heights. Both grippers must be open. Side-by-side or toppled bowls do not form the required four-bowl stack.",
    "sweep_block": "The swept block must reach the designated off-table collection region below tabletop height. A block still on the table, merely displaced along its surface, is incomplete.",
}


def _goal_conditions(task: str) -> str:
    return (
        "## Goal conditions\n\n"
        + GOAL_CONDITIONS[task]
        + "\n\nUse current observations to assess these relations; hidden positions "
        "and exact simulator tolerances remain unavailable. Only the native "
        "environment reports success. An unfinished goal does not justify "
        "repeating a tool whose required object control is absent.\n\n"
    )


def _reference_legend(phases: list[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    roles: dict[str, set[str]] = {}
    arms: dict[str, set[str]] = {}
    primitives: dict[str, set[str]] = {}
    for phase in phases:
        for side in ("left", "right"):
            lane = phase.get(side)
            if not isinstance(lane, Mapping):
                continue
            for key in ("object", "reference"):
                value = str(lane.get(key) or "").strip()
                if value and not value.startswith("maintain "):
                    roles.setdefault(value, set()).add(key)
                    if key == "object":
                        arms.setdefault(value, set()).add(side)
                        primitive = str(lane.get("primitive") or "").strip()
                        if primitive:
                            primitives.setdefault(value, set()).add(primitive)
    return {
        role: {
            "usage": sorted(kinds),
            **({"reference_episode_arms": sorted(arms[role])} if role in arms else {}),
            **(
                {"reference_episode_primitives": sorted(primitives[role])}
                if role in primitives
                else {}
            ),
        }
        for role, kinds in sorted(roles.items())
    }


def _task_primitive_guidance(audit: Mapping[str, Any]) -> str:
    """Describe reviewed task roles per Primitive without creating transitions."""
    uses: dict[str, dict[str, set[str]]] = {}
    routes = audit.get("expert_routes") or [
        {
            "evidence_cells": [audit.get("reference_tag")],
            "historical_solution": audit.get("historical_solution") or [],
        }
    ]
    for route in routes:
        cells = {str(cell) for cell in route.get("evidence_cells") or [] if cell}
        route_uses: set[tuple[str, str]] = set()
        for phase in route.get("historical_solution") or []:
            action = phase.get("demonstrated_action") or {}
            for side in ("left", "right"):
                lane = action.get(side)
                if not isinstance(lane, Mapping):
                    continue
                primitive = str(lane.get("primitive") or "").strip()
                target = str(lane.get("object") or "").strip()
                reference = str(lane.get("reference") or "").strip()
                if not primitive or not target:
                    continue
                relation = f"{side} arm: {target}"
                if reference:
                    relation += f" relative to {reference}"
                route_uses.add((primitive, relation))
        for primitive, relation in route_uses:
            uses.setdefault(primitive, {}).setdefault(relation, set()).update(cells)
    rows = ["## Task-conditioned Primitive guidance", ""]
    for primitive in sorted(uses):
        rows.extend(
            [
                f"### {primitive}",
                "",
                "The reviewed expert reference uses this Primitive with these "
                "task roles:",
                "",
                *(f"- {value}." for value in sorted(uses[primitive])),
                "",
                "These roles describe reviewed task applicability, not current "
                "completion. Ground the same roles in the current Head view and "
                f"judge {primitive} only with its Global Primitive definition. "
                "Preserve each active arm's role independently when evidence is "
                "asymmetric.",
                "",
            ]
        )
    return "\n".join(rows).rstrip() + "\n"


def _expert_prior_solution(audit: Mapping[str, Any]) -> str:
    """Summarize all v11 expert audits without exposing a route catalog."""
    legend = audit.get("reference_legend") or {}
    routes = audit.get("expert_routes") or [
        {
            "evidence_cells": [audit.get("reference_tag")],
            "historical_solution": audit.get("historical_solution") or [],
        }
    ]
    rows = [
        "## Expert solution summary",
        "",
        "This section summarizes the complete reviewed expert corpus. The "
        "reference backbone is one historical example, not a frequency-based "
        "default for the current layout; the supported "
        "compositions capture reviewed scheduling and coordination variation. "
        "Neither is a current phase cursor, completion claim, action whitelist "
        "or mandatory successor chain.",
        "",
        "### Canonical roles",
        "",
    ]
    for role, value in sorted(legend.items()):
        usage = ", ".join(value.get("usage") or []) or "unspecified"
        arms = ", ".join(value.get("reference_episode_arms") or []) or "reference-only"
        primitives = ", ".join(value.get("reference_episode_primitives") or [])
        detail = f"usage: {usage}; reference arm(s): {arms}"
        if primitives:
            detail += f"; Primitive use: {primitives}"
        rows.append(f"- `{role}` — {detail}.")
    if audit.get("task_name") == "build_tower_with_blocks":
        rows.extend(
            [
                "",
                "### Layout-conditioned expert solution",
                "",
                "First identify large, middle and small by size in Head, and locate "
                "the single block on one side versus the two on the other. The "
                "native expert uses different coordinated solutions for these "
                "layouts; the generic backbone below is only one of them:",
                "",
                "- **Middle block alone on one side:** acquire large and middle "
                "together with their same-side arms. Place large while maintaining "
                "middle; then the large-block arm acquires small while the other "
                "places middle on large. Finally place small on middle. For large "
                "and small on the left and middle on the right, this is left "
                "Grasp large + right Grasp middle, left Place large + right Hold "
                "middle, then left Grasp small + right Place middle.",
                "- **Large block alone on one side:** acquire large and middle "
                "together with same-side arms; place large while maintaining "
                "middle, then place middle on large and acquire/place small using "
                "the arm on the two-block side.",
                "- **Small block alone on one side:** acquire and place large with "
                "the two-block-side arm, then acquire middle and small together "
                "with their same-side arms; place middle while preserving small, "
                "then place small on middle.",
                "",
                "Select by currently grounded layout, not by which branch is "
                "listed first. Retain useful demonstrated bimanual responsibilities "
                "instead of dropping an available lane merely because only one "
                "object is needed for the next placement. Continue and repair "
                "according to observed control; these descriptions are task "
                "experience, not an enforced runtime successor chain.",
                "",
            ]
        )
    backbone = list((routes[0] if routes else {}).get("historical_solution") or [])
    rows.extend(["", "### Reference solution backbone", ""])
    if audit.get("task_name") in {"clean_table", "collect_pens"}:
        destination = "dustbin" if audit["task_name"] == "clean_table" else "pen holder"
        rows.extend(
            [
                "The native expert randomizes which side deposits first and the "
                "order of the two objects on each side. Those random choices are "
                "not observable scene requirements; neither side is the default.",
                "",
                f"Acquire one grounded object on each side, then deposit into the {destination} "
                "with one arm while preserving the other arm's current control or "
                "continuing its unresolved acquisition. The depositing arm can "
                "acquire its remaining object while the peer deposits its held "
                "object. Continue the coordinated collection until all four "
                "original instances reach the destination and both jaws are open.",
                "",
                "Both left-Place/right-Grasp-or-Hold and "
                "left-Grasp-or-Hold/right-Place occur in the reviewed corpus. "
                "Select an actually observed complete object/reference pairing "
                "from current control and reach geometry. Do not mirror or split "
                "an established useful composition merely to follow an example's "
                "ordering. If the peer has not acquired its object, preserve its "
                "Grasp responsibility rather than asserting Hold.",
                "",
                "Bind each side's initial selected instance by its visible identity "
                "and location; 'remaining' means the other original instance on "
                "that side. Keep this binding after movement. Do not rename an "
                "uncollected first object as remaining, or switch to another "
                "look-alike after a failed grasp. A historical random object order "
                "does not identify the currently grasped instance.",
                "",
            ]
        )
        backbone = []  # Avoid privileging one randomly sampled route.
    for index, phase in enumerate(backbone, 1):
        goal = str(phase.get("phase_goal") or "").strip()
        action = phase.get("demonstrated_action") or {}
        rows.extend(
            [
                f"{index}. **Intent:** {goal}",
                "   **Reviewed action:** `"
                + json.dumps(action, ensure_ascii=False, separators=(",", ":"))
                + "`",
            ]
        )
        continuity = phase.get("historical_role_continuity")
        if continuity:
            rows.append(
                "   **Role continuity:** `"
                + json.dumps(continuity, ensure_ascii=False, separators=(",", ":"))
                + "`"
            )

    compositions: dict[tuple[str | None, str | None], set[str]] = {}
    lane_primitives: dict[str, set[str]] = {"left": set(), "right": set()}
    for route in routes:
        for phase in route.get("historical_solution") or []:
            action = phase.get("demonstrated_action") or {}
            signature: list[str | None] = []
            intents: list[str] = []
            for side in ("left", "right"):
                lane = action.get(side)
                if not isinstance(lane, Mapping):
                    signature.append(None)
                    continue
                primitive = str(lane.get("primitive") or "").strip()
                signature.append(primitive or None)
                if primitive:
                    lane_primitives[side].add(primitive)
                    target = str(lane.get("object") or "").strip()
                    reference = str(lane.get("reference") or "").strip()
                    intent = f"{side} {primitive}: {target}"
                    if reference:
                        intent += f" relative to {reference}"
                    intents.append(intent)
            # Retain exact observed pairs, never a Cartesian product of lanes.
            compositions.setdefault(tuple(signature), set()).add(" / ".join(intents))

    rows.extend(
        [
            "",
            "### Supported Primitive compositions",
            "",
            "These are task-level lane compositions observed in the "
            "reviewed expert corpus. They summarize available solution "
            "building blocks rather than prescribe their order:",
            "",
        ]
    )
    for (left, right), intents in sorted(
        compositions.items(), key=lambda item: (item[0][0] or "", item[0][1] or "")
    ):
        label = " + ".join(
            part
            for part in (
                f"left {left}" if left else None,
                f"right {right}" if right else None,
            )
            if part
        )
        rows.append(f"- **{label}:** " + "; ".join(sorted(intents)) + ".")

    rows.extend(
        [
            "",
            "### Solution applicability and role continuity",
            "",
            "Choose a reviewed solution from current layout, occupied arms and "
            "required support or containment relations. Frequency and display order "
            "do not establish applicability. Preserve observed object/reference "
            "pairs and bimanual responsibilities together; role lists are not a "
            "Cartesian product. A mirrored solution needs geometric evidence for "
            "its arm assignment. Unknown applicability remains unknown.",
            "",
            "A generic name in a later manipulation denotes the same instance "
            "acquired by that lane or received through Handover. 'Other' and "
            "'remaining' refer to distinct grounded objects, not whichever is now "
            "closest. Preserve size and color identity across movement and "
            "occlusion. Motion toward a different object does not rename it.",
            "",
        ]
    )
    rows.extend(["", "### Candidate PrimitiveWAM execution capability", ""])
    for side in ("left", "right"):
        values = ", ".join(sorted(lane_primitives[side])) or "none"
        rows.append(f"- **{side} lane:** {values}.")
    rows.extend(
        [
            "- **Bimanual composition:** the paired compositions listed above are "
            "closed to the released instruction catalog and therefore callable by "
            "the adapter.",
            "- This is interface and expert-evidence support, not proof that the "
            "current WAM checkpoint will execute every composition successfully. "
            "Execution competence must be established by rollout evidence.",
        ]
    )
    rows.extend(
        [
            "",
            "Repeat, split, combine or locally repair these reviewed building blocks only "
            "from current observable evidence. Preserve grounded role identities and "
            "established relations; never advance merely because a route row is next.",
            "",
        ]
    )
    return "\n".join(rows)


def _task_family(task: str, task_goal: str, audit: Mapping[str, Any]) -> str:
    """Return task strategy and task-conditioned Primitive guidance."""
    evidence_cells = [str(cell) for cell in audit.get("evidence_cells") or []]
    if not evidence_cells:
        raise ValueError(f"Task Family has no evidence cell: {task}")
    common = (
        f"""# Task family memory

## Goal semantics

{task_goal}

## Solution policy

Use a scene-applicable reviewed expert-prior route below as solution guidance
while its roles and relations remain applicable to the current scene. It records
one representative backbone plus the complete set of supported Primitive
compositions from the released expert corpus; their left/right assignments are
not current-scene facts. Ground roles from the current Head observation before acting, and
preserve the resulting episode-local object identities after execution begins.
Retain the demonstrated arm assignment whenever it
is geometrically applicable. Change it only when another task-local section in
this Task Family explicitly defines an observable remapping rule, or when
current evidence makes the demonstrated assignment inapplicable.
Current observable evidence determines whether to repeat, advance or locally
repair a demonstrated action. This policy is guidance rather than a phase
cursor, transition gate or completion claim.

## Repair policy

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

"""
        + expert_route_preference(task)
        + _goal_conditions(task)
        + _expert_prior_solution(audit)
        + _task_primitive_guidance(audit)
    )
    task_guidance = {
        "match_blocks_with_signs": """

## Coordinated preparation for Handover

The reviewed `left Carry / right Align` composition prepares both sides of
the same transfer: the left arm brings its controlled block to the middle
area while the right gripper aligns with that actual block for receiving.
Prefer this complete pair, preserving the same block identity in both lanes.
Left Carry alone does not establish receiver readiness. Omit right Align only
when current Head and right Wrist evidence already show the receiving gripper
aligned with the held block at a usable receiving interface; proximity or
right-arm motion alone is insufficient. Otherwise continue the paired
preparation before Handover. This is task-local coordination guidance, not a
fixed call count or mandatory recipe cursor.

## Block-sign identity through transfer

Ground each block's size and color together with its own size-matched sign;
the initial left-to-right order is shuffled. The ordinal first/second/third
names belong to the reviewed acquisition roles, not to a fresh ordering after
each placement. Preserve the same block and destination through Carry, Align
and Handover. Generic right-lane 'the block' means the object actually received,
not a different released block near that sign. An empty right gripper cannot
correct a sign placement by repeating Place. After a failed transfer, recover
the same lost instance through its grounded supported role; never rename it
to an accepted ordinal just to bypass a rejected call.

Before placing a received block, identify the instance actually controlled by
the right arm and its originally size-matched sign. Jaw closure alone does not
identify that instance. If the received object differs from the intended one,
keep that discrepancy explicit and reassess a supported local repair; do not
redirect Place by proximity or silently exchange the block-to-sign matches.
An upright block near a sign is not enough to establish the matching relation
when its size correspondence or support remains unclear.

The backbone's uppermost/middle/lowermost destinations belong to its acquired
instances, not to transfer counts. If a Grasp acquires a different instance,
do not copy the next backbone destination merely because Handover succeeded.
Reassess that actual block's bottom-face size against the signs before selecting
a supported placement. Color tracks identity but does not determine the match;
apparent left-to-right order or perspective size alone is insufficient. Preserve
already matched blocks rather than permuting them to fit the historical order.
Do not call a sign relation established merely because an upright block is
near the historical destination. If the size match is uncertain, keep that
uncertainty instead of transferring the intended block's destination to the
actual held block. Select the loaded, supported destination for the actual
instance only when its correspondence is observable.

Recover restores the actual composition-start posture, including its gripper
state; it need not reopen a jaw that was already closed at that anchor. Check
that state in the preceding tool history before selecting it as a retry.
""",
        "extract_bottom_block_to_top": """

## Task-local Grasp readiness

Before changing either lane from the demonstrated initial bimanual Grasp to
the adjacent `left Place / right Grasp` composition, require both task-bound
blocks to be stably controlled. In this task, a block visible between the jaws
while measured opening is still changing substantially is only an in-progress
acquisition. Continue the same bimanual Grasp while another chunk remains
useful; advance only after both lane closures have settled with the same
middle/bottom identities still enclosed. This is task-local readiness for the
next expert composition, not a new Global Grasp definition, a fixed call count
or a lift requirement.

## Adjacent lane progression

After both actual acquisitions are established, the intermediate left Place / right Grasp begins reseating the original middle/upper pair while retaining the original bottom block. Judge useful response and actual interfaces, not a fixed chunk count or source timestamp.

For the next supported left Place / right Place, the bottom block must remain controlled by the right hand and its upper-block destination must be identified, upright and stably supported. That support may be the left hand controlling the middle block beneath the upper block. The middle block need not already be independently released on the platform: the left Place continues that same support-and-placement responsibility while the right Place approaches the supported upper block. Do not omit the left lane while its support is still needed. Independent platform support and final release are completion conditions of this coordinated placement, not extra prerequisites that indefinitely delay its start.

Keep the intermediate composition while either acquisition is unfinished or a required approach is still usefully developing. A stationary endpoint alone is not proof of completion or failure; reassess whether the next complete composition has supported inputs and a useful physical effect. Do not repeat the intermediate solely to demand independent release before the following paired operation can produce it.

If the upper block visibly tilts, falls, or loses stable support, do not place the bottom block toward its old location. Reassess the affected relation and select only a published repair that can restore it; a reference-only upper role is not a new Grasp capability. Preserve unaffected object identities and current owners.
""",
        "place_plate_and_cup": """

## Pair identity and repair

The native score is gated by both grippers being open; a zero score alone does
not locate which pair is wrong. Keep the two pair-target identities grounded
from their initial locations and observed manipulation history. Check each
plate and its own cup against that pair's designated gray region, rather than
renaming the nearest cup as the remaining cup. A released first pair can remain
protected while acquiring the second; do not direct the second-pair lane back
to a first-pair object merely because it is easier to reach.

Treat each plate and its cup as one episode-local pair. The first demonstrated
pair remains current until both visible relations hold: its plate is settled in
the grey region and its cup is settled on that same plate. If one lane loses
control, preserve or continue the other lane's current demonstrated action and
reacquire the lost member of the same pair with the adjacent reviewed Grasp.
Reset or a changed image position does not rename the current plate/cup as the
`other` pair and does not justify entering the next pair.

Ground `the other plate` and `the other cup` only after the first pair's two
relations are established. In the later demonstrated Place phases, generic
catalog arguments `the plate` and `the cup` retain the identities of the other
plate and other cup acquired by the immediately preceding demonstrated Grasp;
they do not refer back to the first pair or to whichever same-class object is
currently most salient.
""",
        "build_tower_with_blocks": """

## Scene-grounded arm assignment

The reference episode's left/right labels are examples, not the arm assignment
for the current layout. At episode bootstrap, use Head to locate the large,
middle and small blocks and choose a reviewed bimanual composition whose arms
are geometrically applicable to those current locations. Same-side reach is a
useful preference when it is clear, but not a universal rule: current arm
occupancy, the paired lane and the adjacent reviewed composition may justify a
cross-arm assignment. Once selected, preserve each role-object identity unless
direct observation shows that the assignment is inapplicable or control was
lost.

After every call, compare the new Head view with the preceding Head view for
each active lane. Evidence of execution includes the requested gripper moving
toward the same grounded block, the block moving with that gripper, or the
requested placement relation visibly improving. If one requested arm has no
task-relevant response while the other lane progresses or remains established,
do not mechanically repeat the unchanged assignment. Keep the intended block
relation fixed and use the smallest reviewed composition that transfers that
responsibility to the other applicable arm, or another expert-supported
Primitive that restores progress. This is an observation-triggered local
repair, not a fixed left/right rule, recipe cursor or permission to invent a
new route.

## Tower completion and release

Task completion requires both adjacent support relations: the middle block is
stably above the large block and the small block is stably above the middle
block. It also requires both grippers to be open and clear of the tower. A
visually complete stack with either gripper still closed is not complete.

If the two support relations appear established but one lane remains closed,
preserve the tower and use the smallest applicable reviewed Place composition
for that lane to finish release and clearance. Do not append Reset as a routine
final action: it moves both arms and can disturb established support relations.
This is a task-specific goal condition, not a Global Place redefinition or a
mandatory final recipe state.
""",
    }
    if task in task_guidance:
        body = common + task_guidance[task]
    elif task != "divide_block_tower":
        body = common
    else:
        body = common + """

## Observable role grounding

At episode bootstrap, number the four tower blocks by their initial vertical
order: `the first block` is topmost, followed downward by `the second block`,
`the third block`, and the bottommost `the fourth block`. Record each block's
visible color and the visible outline color of each target square. Do not infer
a block-to-arm assignment from its historical number alone.

## Color-matched division strategy

The required invariant is two stable single-color towers. Match blocks to the
outlined square with the same visible color. First place one block of each
color in its matching square as the base; then place the remaining block of
that color on its same-color base. Assign the arm for a color from the current
left/right position of that color's target square and use the reviewed callable
composition that realizes that mapping. Preserve the resulting color-object-arm
binding through the episode. Task Family supplies the demonstrated
grasp/place structure, but any episode-specific arm assignment must not
override the current color correspondence.
"""
    identity_guidance = {
        "fetch_block_with_roller": """

## Identity through extraction and pickup

The target is the movable block initially beneath the elevated table. The
large table structure is the supporting scene structure and final destination,
not another instance of the block to acquire. Track the block as the roller
exposes it and the left arm acquires it; a newly visible color or its movement
out of the shadow does not make it an unrelated distractor. Generic 'the block'
continues to mean that same extracted object. Use the actual Head-grounded
instance and matching Wrist evidence, without replacing the target by the
table structure after a successful acquisition. Extraction and placement are
different relations: push only while extraction remains unmet and applicable;
placing the controlled extracted block on the tabletop resolves the final goal.
""",
        "collect_pens": """

## Instance continuity during collection

Track the four original pens separately by their grounded side and acquisition
history. A pen visibly deposited inside the holder is no longer the remaining
pen on that side; partial occlusion does not create another pen or erase its
observed deposition. Determine each hand's current pen independently before
choosing a supported complete composition. A hand that has not acquired its pen
still has a Grasp responsibility, not Hold. Preserve that responsibility while
uncertain; do not swap depositing and acquiring arms merely because a different
ordering exists in the corpus. After both current boundaries are established,
use the reviewed next composition for the actual controlled and remaining pens.
""",
        "jigsaw": """

## Preserve block and cell correspondence

Generic 'the block' refers to the instance currently controlled by that arm,
not a newly selected outside block or one already released into a cell. Keep
each observed block-to-cell placement separate from the pending cells. A later
occluded view does not by itself undo previously observed progress; direct
counter-evidence revises the affected placement rather than every earlier cell.
The named middle-left, central, upper-right and lower-middle destinations are
distinct reviewed references, not interchangeable aliases. Select an actual
supported object/reference composition. If a current Grasp is uncertain, retain
its responsibility instead of dropping that lane and assuming the peer's Place
will resolve it. A reset opens the selected hand and cannot restore a block or
repair an unfilled cell; reassess actual possession and the pending cell after
any necessary posture repair.
""",
    }
    body += identity_guidance.get(task, "")
    canonical_id = f"task-family_{TASK_FAMILY_SUITE}_" f"{TASK_FAMILY_REGIME}_t{task}"
    return align_bicoord_family(
        _frontmatter(
            {
                # RPent writes this canonical identity during every inbox merge and
                # validates it against the published filename.  It is not an AWAM
                # schema field.
                "id": canonical_id,
                "scope": "task-family",
                "suite": TASK_FAMILY_SUITE,
                "regime": TASK_FAMILY_REGIME,
                "task_id": task,
                "task_language": task_goal,
                "confidence": "verified",
                "status": "verified",
                # Per-episode provenance remains in private induction lineage.
            },
            body,
        )
    )


def _task_family_relative(task: str) -> str:
    return (
        f"task-family/task-family_{TASK_FAMILY_SUITE}_"
        f"{TASK_FAMILY_REGIME}_t{task}.md"
    )


def _action_signature(action: Mapping[str, Any]) -> tuple[Any, ...]:
    def lane(side: str) -> tuple[Any, ...] | None:
        value = action.get(side)
        if not isinstance(value, Mapping):
            return None
        return (
            str(value.get("primitive") or ""),
            str(value.get("object") or ""),
            str(value.get("reference") or "") or None,
        )

    return lane("left"), lane("right")


def _catalog_lane_signatures(
    catalog: Mapping[str, Any],
    task: str,
) -> dict[str, set[tuple[Any, ...]]]:
    signatures: dict[str, set[tuple[Any, ...]]] = {"left": set(), "right": set()}
    for entry in (catalog.get("tasks") or {}).get(task) or []:
        step = entry.get("step") or {}
        for side in ("left", "right"):
            public = primitive_lane_call(step.get(side))
            if public is not None:
                signatures[side].add(
                    (public.primitive, public.object, public.reference)
                )
    return signatures


def _audit_task_catalog_closure(
    *, task: str, actions: list[Mapping[str, Any]], catalog: Mapping[str, Any]
) -> None:
    released = _catalog_lane_signatures(catalog, task)
    missing: list[str] = []
    for index, action in enumerate(actions, 1):
        signature = _action_signature(action)
        for lane_index, side in enumerate(("left", "right")):
            lane = signature[lane_index]
            if lane is not None and lane not in released[side]:
                missing.append(f"phase {index} {side}")
    if missing:
        raise ValueError(
            f"Task Ref lanes are absent from the private released catalog: "
            f"{task} {missing}"
        )


def _canonicalize_action_to_catalog(
    *,
    task: str,
    action: Mapping[str, Any],
    catalog: Mapping[str, Any],
) -> dict[str, Any]:
    """Fill only a uniquely implied released lane argument; never guess."""
    released = _catalog_lane_signatures(catalog, task)
    result: dict[str, Any] = {"action": "execute_primitive"}
    for side in ("left", "right"):
        source = action.get(side)
        if not isinstance(source, Mapping):
            continue
        primitive = str(source.get("primitive") or "")
        object_name = str(source.get("object") or "")
        reference = str(source.get("reference") or "") or None
        requested = (primitive, object_name, reference)
        if requested in released[side]:
            result[side] = dict(source)
            continue
        candidates = sorted(
            lane
            for lane in released[side]
            if lane[0] == primitive and lane[1] == object_name
        )
        if len(candidates) != 1:
            raise ValueError(
                "Task Ref lane cannot be uniquely normalized to the private "
                f"catalog: {task} {side} {requested!r} candidates={candidates!r}"
            )
        canonical = {"primitive": candidates[0][0], "object": candidates[0][1]}
        if candidates[0][2] is not None:
            canonical["reference"] = candidates[0][2]
        result[side] = canonical
    return result


def _reference_episode(reference: str) -> int:
    match = re.search(r"_s(\d+)$", reference)
    if match is None:
        raise ValueError(f"reference tag has no episode suffix: {reference}")
    return int(match.group(1))


def _card_action(card: Mapping[str, Any]) -> dict[str, Any]:
    action: dict[str, Any] = {"action": "execute_primitive"}
    for side in ("left", "right"):
        lane = card.get(side)
        if not isinstance(lane, Mapping):
            continue
        target = lane.get("target") or lane.get("source")
        object_name = (
            str(target.get("referring_expression") or "").strip()
            if isinstance(target, Mapping)
            else ""
        )
        primitive = str(lane.get("primitive") or "").strip()
        if not primitive or not object_name:
            raise ValueError(f"v11 annotation has incomplete {side} lane")
        value = {"primitive": primitive, "object": object_name}
        reference = (
            lane.get("destination")
            or lane.get("reference")
            or lane.get("receiver_container")
        )
        if isinstance(reference, Mapping):
            expression = str(reference.get("referring_expression") or "").strip()
            if expression:
                value["reference"] = expression
        action[side] = value
    if len(action) == 1:
        raise ValueError("v11 annotation card has no active lane")
    return action


def _demonstration_from_annotation(
    *, task: str, reference: str, task_goal: str, annotation: Mapping[str, Any]
) -> dict[str, Any]:
    cards = annotation.get("cards") or []
    if not cards:
        raise ValueError(f"v11 annotation has no cards: {task}/{reference}")
    phases = []
    actions = [_card_action(card) for card in cards]
    for index, (card, action) in enumerate(zip(cards, actions)):
        goal = str(
            card.get("exact_wam_instruction") or card.get("executable_condition") or ""
        ).strip()
        if not goal:
            raise ValueError(f"v11 annotation card has no instruction: {task}")
        next_text = (
            "The historical route next attempted: "
            + str(cards[index + 1].get("exact_wam_instruction") or "").strip()
            + " This is defeasible experience, not a current-state cursor or "
            "required successor."
            if index + 1 < len(cards)
            else "The historical route ended here; current observations must still "
            "verify the task goal before termination."
        )
        phase = {
            "phase_goal": goal,
            "demonstrated_action": action,
            "historical_next_intent": next_text,
        }
        if task == "place_plate_and_cup" and index >= 4:
            phase["historical_role_continuity"] = {
                "the plate": (
                    "the other plate acquired in the immediately preceding "
                    "demonstrated Grasp"
                ),
                "the cup": (
                    "the other cup acquired in the immediately preceding "
                    "demonstrated Grasp"
                ),
            }
        phases.append(phase)
    role_phases = [
        {
            side: action.get(side)
            for side in ("left", "right")
            if isinstance(action.get(side), Mapping)
        }
        for action in actions
    ]
    return {
        "schema": "awam-rpent-task-experience-v5",
        "task_name": task,
        "reference_tag": reference,
        "task_goal": task_goal,
        "reference_legend": _reference_legend(role_phases),
        "historical_solution": phases,
    }


def _episode_number(reference: str) -> int:
    return _reference_episode(reference)


def _route_signature(solution: list[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(
        json.dumps(
            row.get("demonstrated_action") or {},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for row in solution
    )


def _aggregate_expert_corpus(
    *,
    task: str,
    task_goal: str,
    audits: list[Mapping[str, Any]],
    rejected_routes: list[Mapping[str, str]],
) -> dict[str, Any]:
    """Summarize every episode without converting frequency into policy."""
    if not audits:
        raise ValueError(f"PrimitiveWAM v11 has no expert annotations: {task}")
    evidence_cells = sorted(
        (str(audit["reference_tag"]) for audit in audits), key=_episode_number
    )

    role_stats: dict[str, dict[str, Any]] = {}
    for audit in audits:
        cell = str(audit["reference_tag"])
        for role, value in (audit.get("reference_legend") or {}).items():
            stats = role_stats.setdefault(
                str(role),
                {
                    "usage": set(),
                    "reference_episode_arms": set(),
                    "reference_episode_primitives": set(),
                    "cells": set(),
                },
            )
            stats["usage"].update(value.get("usage") or [])
            stats["reference_episode_arms"].update(
                value.get("reference_episode_arms") or []
            )
            stats["reference_episode_primitives"].update(
                value.get("reference_episode_primitives") or []
            )
            stats["cells"].add(cell)
    legend = {
        role: {
            "usage": sorted(value["usage"]),
            **(
                {"reference_episode_arms": sorted(value["reference_episode_arms"])}
                if value["reference_episode_arms"]
                else {}
            ),
            **(
                {
                    "reference_episode_primitives": sorted(
                        value["reference_episode_primitives"]
                    )
                }
                if value["reference_episode_primitives"]
                else {}
            ),
            "episode_support": len(value["cells"]),
            "evidence_cells": sorted(value["cells"], key=_episode_number),
        }
        for role, value in sorted(role_stats.items())
    }

    rejected_cells = {str(item["cell"]) for item in rejected_routes}
    grouped: dict[tuple[str, ...], dict[str, Any]] = {}
    for audit in audits:
        cell = str(audit["reference_tag"])
        if cell in rejected_cells:
            continue
        solution = list(audit.get("historical_solution") or [])
        signature = _route_signature(solution)
        route = grouped.setdefault(
            signature, {"historical_solution": solution, "evidence_cells": []}
        )
        route["evidence_cells"].append(cell)
    routes = sorted(
        grouped.values(),
        key=lambda value: (
            -len(value["evidence_cells"]),
            _route_signature(value["historical_solution"]),
        ),
    )
    for route in routes:
        route["evidence_cells"].sort(key=_episode_number)
    return {
        "schema": "awam-rpent-full-corpus-task-family-v1",
        "task_name": task,
        "task_goal": task_goal,
        "evidence_cells": evidence_cells,
        "reference_legend": legend,
        "expert_routes": routes,
        "rejected_routes": sorted(
            (dict(item) for item in rejected_routes),
            key=lambda item: _episode_number(str(item["cell"])),
        ),
    }


def _validate_sources(
    task_source: Path, primitive_source: Path, catalog: Path, instruction_root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    task_manifest = _load_json(task_source / "release_manifest.json")
    source_schema = task_manifest.get("schema")
    if source_schema not in {
        "awam-rpent-native-task-memory-release-v1",
        "awam-rpent-layered-memory-release-v5",
    }:
        raise ValueError("v5 Task source is not RPent-native")
    if source_schema == "awam-rpent-native-task-memory-release-v1":
        if task_manifest.get("induction_splits") != ["train"]:
            raise ValueError("v5 Task source is not train-only")
        if task_manifest.get("development_accessed") is not False:
            raise ValueError("v5 Task source accessed development data")
        if task_manifest.get("confirmation_accessed") is not False:
            raise ValueError("v5 Task source accessed confirmation data")
    catalog_value = _load_json(catalog)
    if catalog_value.get("schema") != "primitivewam-released-condition-catalog-v1":
        raise ValueError("unexpected authoritative condition catalog schema")
    source_catalog = task_manifest.get("catalog_closure") or {}
    if source_schema == "awam-rpent-native-task-memory-release-v1":
        if source_catalog.get("all_model_visible_calls_unique") is not True:
            raise ValueError("Task source has unresolved catalog calls")
        if source_catalog.get("catalog_sha256") != _sha(catalog):
            raise ValueError("Task source was not closed against this catalog")
    tasks = set((task_manifest.get("tasks") or {}).keys())
    catalog_tasks = set((catalog_value.get("tasks") or {}).keys())
    if tasks != catalog_tasks:
        raise ValueError(
            f"Task source/catalog coverage mismatch: missing={sorted(catalog_tasks-tasks)}, "
            f"extra={sorted(tasks-catalog_tasks)}"
        )
    if not primitive_source.is_file():
        raise FileNotFoundError(primitive_source)
    for task in sorted(tasks):
        if not (instruction_root / f"{task}.json").is_file():
            raise FileNotFoundError(f"missing official task instruction: {task}")
    return task_manifest, catalog_value


def _load_runtime_bindings(
    root: Path, tasks: Mapping[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str]], str]:
    """Validate current Memory sidecars and retain their exact source lineage."""
    manifest_path = root / "release_manifest.json"
    manifest_sha256 = _sha(manifest_path)
    manifest = _load_json(manifest_path)
    if manifest.get("schema") != "awam-rpent-layered-memory-release-v5":
        raise ValueError("runtime grounding source must be a Memory v5 release")
    values: dict[str, dict[str, Any]] = {}
    lineage: dict[str, dict[str, str]] = {}
    fields = (
        "records",
        "object_registry",
        "source_episode",
        "instruction",
        "actor_attributes",
        "sources",
    )
    for task, entry in sorted(tasks.items()):
        # This loader enforces reference linkage, root containment and the
        # sidecar's manifest hash. A legacy dataset manifest is not a fallback.
        row = load_task_binding_row(task, root)
        spec = manifest["tasks"][task]
        reference = str(
            entry.get("prior_reference") or entry.get("default_reference") or ""
        )
        if reference != spec.get("prior_reference"):
            raise ValueError(f"runtime grounding prior reference mismatch: {task}")
        missing = sorted(set(fields) - set(row))
        if missing:
            raise ValueError(
                f"runtime grounding source lacks fields for {task}: {missing}"
            )
        values[task] = {key: row[key] for key in fields}
        relative = spec["runtime_binding"]
        lineage[task] = {
            "runtime_binding_source": _label(root / relative),
            "runtime_binding_source_sha256": manifest["artifacts_sha256"][relative],
        }
    if _sha(manifest_path) != manifest_sha256:
        raise ValueError("runtime grounding release manifest changed while loading")
    return values, lineage, manifest_sha256


def _publish_memory_layers(
    output: Path, primitive_source: Path
) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
    global_dir = output / "global"
    hashes: dict[str, str] = {}
    index_rows: list[tuple[str, str, str]] = []
    relative = "global/primitive.md"
    definition = output / relative
    primitive_text = primitive_source.read_text()
    primitive_body = (
        primitive_text.split("---", 2)[2].lstrip("\n")
        if primitive_text.startswith("---")
        else primitive_text
    )
    definition.write_text(
        _frontmatter(
            {
                "id": "primitive",
                "scope": "global",
                "kind": "primitive",
                "title": "Primitive definitions and observable boundaries",
                "applies_when": "Judging the result of any executed Primitive.",
                "confidence": "verified",
                "authority": {
                    "source": "memory_v4_reviewed_primitive_contract",
                    "type": "normative_contract",
                },
                "evidence": {
                    "cells": ["primitivewam_11_definition_review"],
                    "contradicted_by": [],
                },
            },
            primitive_body,
        )
    )
    hashes[relative] = _sha(definition)
    index_rows.append(
        (
            "Primitive definitions",
            relative,
            "Always read: authoritative definitions for all deployed Primitives.",
        )
    )

    leaves = [
        (
            "perception.md",
            {
                "id": "perception",
                "scope": "global",
                "kind": "perception",
                "title": "Observation evidence attribution",
                "applies_when": "Interpreting current evidence for any Primitive decision.",
                "confidence": "verified",
                "authority": {
                    "source": "awam_planner_observation_contract",
                    "type": "normative_contract",
                },
                "evidence": {
                    "cells": ["planner/head-left-wrist-right-wrist-v1"],
                    "contradicted_by": [],
                },
            },
            """# Observation evidence attribution

Use the current Head view as semantic authority for object identity, global
scene change and task-level spatial relations. Compare it with synchronized
earlier observations from the actual tool history; earlier reasons and
historical outcomes are context, not observations.

At bootstrap, use the current Head observation to ground each Task Family role
to one currently visible object. Apply the Task Family arm assignment when it
remains geometrically applicable. Perception may report that an assignment is
ambiguous or inapplicable, but does not select a replacement mapping. Preserve
the episode-local role-to-physical-instance correspondence across views and turns; current arm ownership is a separate relation that may change through acquisition, release or Handover.
Similar appearance, proximity or convenience alone does not justify swapping
roles after execution begins. Correct a mistaken identity only from direct visual counter-evidence. Loss of control or movement alone never renames an original instance.

Track intrinsic size/color identity separately from image position and apparent
perspective size. A trajectory toward a different instance does not change the
grounded role. Preserve identity through Handover and generic later references;
when evidence conflicts, report the conflict instead of rationalizing the
executed motion as the intended target.

Follow the same physical object through the observed transition. Exposure of
a previously hidden target does not make it a new role or a distractor. Separate
movable task objects from supporting scene structures using their observed
motion and task relations. Later generic wording must refer to the currently
controlled instance. If two identities conflict, retain the last directly
observed correspondence as a hypothesis and resolve that specific conflict;
do not substitute an unrelated structure as the target of a new action.

Keep established object and destination relations distinct from temporarily
occluded evidence. A later occlusion alone neither proves completion nor
proves that a previously observed release or supported placement was undone.
Use fresh counter-evidence to revise that relation and reassess dependent
actions. Do not repeat Place solely to obtain a clearer image after release.

An object that disappears from the available views is not localized by its
historical role name. Do not describe a Grasp call as a search or observation
tool. Ground the target from current evidence before dispatch; if it cannot be
located, keep its binding unknown.

Use each matching Wrist only for the local interface evidence required by the
active Primitive definition. Measured robot observables corroborate only the
physical fields they measure. For a bimanual action, judge each active lane
independently and never transfer one arm's evidence to the other. Preserve the
same Head-grounded object identity across views. If a required view or relation
is occluded, ambiguous or conflicting, keep that evidence unknown.

A change in measured gripper opening establishes finger motion, not the
identity or possession of an object. Corroborate the same Head-grounded target
at the matching Wrist interface under the active Primitive definition. Neither
a fixed opening value nor a decrease alone proves an empty or occupied grasp;
opening depends on the object and grasp geometry. Do not carry an inferred
possession claim into Place or Handover when the target evidence contradicts it.

For containment, support and stacking, two-dimensional overlap or shared image
silhouette is insufficient. Require visible enclosure or support geometry and
that the relation persists across the next synchronized observation after
release or settling. If depth ordering, enclosure or support is ambiguous,
keep the relation unknown and do not advance on that observation alone.


## Identity, ownership and destination are separate relations

Retain initial instance descriptors and its task destination independently of current left/right/middle image position. When a grasp acquires a different known instance, correct current ownership to that instance; do not redefine either original role. A Handover changes the owner of the same instance, not its source identity or destination. In a swap, returning both objects to their own regions does not exchange them. Track each original instance against the opposite original region.

Determine size correspondence from comparable Head evidence and actual base/target outlines; Wrist magnification, perspective order and the availability of a named pad do not establish relative size. If a later view cannot resolve size, retain the last directly grounded correspondence as uncertain rather than alternating destinations. Correct a map only by identifying the specific earlier visual error.

For Handover, receiver closure alone does not establish receiver ownership. Reconcile the same instance at the receiver interface, giver release and the resulting object motion across synchronized views. If this evidence conflicts, keep ownership unresolved; neither the planned route nor a closed empty gripper supplies it.


An arm's local Wrist contact can corroborate control without establishing the global destination support or object-to-target identity. Resolve those relations in Head and comparable earlier observations. Do not use a close Wrist image to override a visible toppled stack or to rerank block sizes. When existing observations do not determine which pad matches, state the unresolved match instead of inheriting the example's top/middle/bottom names.
""",
        ),
        (
            "strategy.md",
            {
                "id": "strategy",
                "scope": "global",
                "kind": "strategy",
                "title": "Evidence-based continuation and local repair",
                "applies_when": (
                    "Execution is incomplete, divergent or uneven across arms."
                ),
                "confidence": "probable",
                "status": "development_prior",
                "evidence": {
                    "cells": [
                        "v88/extract_bottom_block_to_top/episode12",
                        "v88/balance_roller/episode56",
                    ],
                    "attempts": 2,
                    "solved_seeds": [12],
                    "failed_seeds": [56],
                    "contradicted_by": [],
                },
            },
            """# Closed-loop decision order

## 1. Reconcile requirements and actual progress

Use Family to identify task-required objects, counts, order, events and arm roles.
Distinguish these requirements from defeasible handling preferences.
These requirements constrain every continuation, provisional transition, repair
and route change. Waiting or repeated failure does not waive a requirement.
Primitive defines operation effects and completion evidence; use current Head
and matching Wrist observations to reconcile actual identity, control, support,
location and release with recorded progress.

Keep established, pending, uncertain and lost relations distinct. Requested
names and dispatched operations are intentions, not acquired identities or
completed goals. Replan from actual possession and scene conditions: the immediate subgoal,
handling order and route may change when safe and compatible with task
requirements and capabilities. Retain deferred requirements as unfinished.
An execution deviation does not prove completion or rewrite required order,
observed events or established correspondences.

Carry forward historical events, initial correspondences and observed sequences
while they remain relevant to the task. Correct an event identity or mapping only
from evidence of that event or correspondence; later handling does not rewrite it.
Record an observed wrong event as having occurred, with its consequences still
unresolved, rather than relabeling it as the required event. A retry, arm change
or posture return does not erase established events or complete a pending goal.
One chunk may approach or repeat an event; repeat an event-producing operation only when that event is still required.

Retain established physical progress, but reassess current identity, possession,
location, support and release from current observations. Release ends a placement
attempt; required location, orientation and independent support need their own
evidence. If observations show an earlier completion claim was mistaken or a
relation was lost, revise only the affected progress and restore its unmet goal;
preserve unaffected progress and events that actually occurred. Occlusion or a
failed acquisition alone does not prove earlier completed work was undone.
Keep unverified outcomes uncertain instead of promoting an earlier interpretation
to fact. In reason carry forward only the information still needed for subsequent
decisions, briefly identifying the evidence when correcting a prior claim.

## 2. Select work within those requirements

BiCoord exposes only Reset and Recover controller lanes. Use synchronized
post-action images and measured feedback for reassessment. Static uncertainty
selects useful continuation or supported repair; no observation controller or
home/open action is available as a diagnostic view request.

For a visibly missing or lost physical prerequisite, select the supported
operation that establishes that relation before resuming dependent work. A
requested maintenance lane does not establish missing control or support;
restore the actual relation first. An off-target release leaves the destination
goal pending and requires applicable reacquisition before another placement
needing control. Apply this also when failure becomes evident only after a
provisional transition. Preserve valid peer support and established task
relations during repair.

For an unfinished operation with useful response and valid prerequisites,
continue its supported composition. Judge usefulness by progress toward the
pending relation, not motion alone. A responding operation that repeatedly
misses its target needs target, approach and route reassessment rather than
indefinite identical chunks. For uncertain physical completion, one
further chunk may consolidate the continuous attempt when required counts and
order are preserved. Count it from the first uncertain judgment of this attempt,
rather than restarting the allowance at every callback.

If physical completion remains uncertain, a supported next task Primitive may begin provisionally only when there is positive evidence for that next action's required control, support and access, and required order is preserved. The absence of a visible failure is not positive evidence of possession. Uncertainty in final accuracy need not block a next action whose own prerequisites are supported. This permits useful work with independently supported inputs; it must not test possession, support or identity by trying the next action. Keep the previous relation
uncertain; actual next-stage evidence of a missing dependency returns to its
establishing operation. Confirmed completion needs no extra consolidation.

Choose the next required relation after confirmed completion. Independent work
may proceed when task-required order and dependencies allow it; an expert
handling preference alone does not forbid a useful alternative. Switching arms,
objects or routes does not discharge an unresolved goal.

## 3. Bind the complete operation and arm responsibilities

Choose acquisition from source access and delivery from destination access.
A different delivery hand needs supported Handover or tabletop release and
reacquisition of the same object. A new instance of the same category is not
recovery of the displaced one. Each new object needs its own acquisition and
applicable transfer. Retain useful arm roles and receiving geometry.

Use supported complete compositions; separate standalone capabilities do not
establish a simultaneous pair. Otherwise execute applicable standalone actions
in sequence. If a shared name cannot distinguish repeated instances in a
supported pair, acquire sequentially while preserving physical identity.
Hold maintains established control; it does not acquire a missing object.

BiCoord completion follows its own Global Primitive definitions and returned physical evidence. Do not import RoboDojo execution-counted Pour/Twist schedules or operation names into BiCoord.

## 4. Complete current work or repair it before returning

A work unit is complete when the current object's required destination,
orientation and independent support are established, and its required release,
transfer and coupled events are complete, with no remaining control or support
responsibility. Gripper opening ends an attempt, not the placement goal.
A Grasp, one policy chunk, or a Primitive transition does not by itself end that unit.
Completing a unit does not by itself require Reset. Keep its achieved relations and select the next supported work directly when the posture permits. Use Reset only for a specific observed obstruction or a required final home responsibility, with a concrete next action. Keep an idle peer home only when it has no holding, support or shared responsibility; an already-home arm needs no extra Reset.

For an uncertain unit, use the continuation or provisional-transition policy in
section 2; uncertainty alone does not call for a return. For a clearly failed
unit, restore the missing relation using an applicable repair. If that repair
needs a safe posture return, retain its unfinished object relation through the
return. Restore it before dependent work; independent work may be replanned under
section 2 without treating the deferred relation as complete. Reset changes arm
posture, not task progress: an off-target release or missing support remains
unfinished afterward. It does not complete, replace or remove that object.

Before returning, account for actual held objects and peer support. Establish
independent receiving support through an applicable put-down or transfer before
opening a hand on which an object depends. A stalled placement still needs that
relation; Reset is not its release step. Use existing observations, rather than
adding a diagnostic lift or retreat. Recover is applicable only when its actual
joint/gripper anchor and path preserve required relations for both hands; it may
open a held object and neither return restores the world.

An empty or independently unloaded arm may Reset for observed nonresponse or
an obstructed approach. Identify the affected arm and the next supported action
for retry; preserve useful peer control and return only the affected arm.
Endpoint TCP differences do not establish the within-chunk path or nonresponse;
approach, regripping and stationary support can be useful response.
Reset is not a camera check, test release or response to a zero-motion rejection.
After a posture return, reassess the supported next action under section 2,
retaining unresolved requirements. Required final home after safe release follows
the completed-unit rule. An identical Reset at already_at_target adds no
new approach. Reset does not reload WAM; repeated failure needs route or capability
reassessment rather than a cycle of returns.

## 5. Reassess the task before stopping or waiting

Only the environment reports success. While nonterminal, choose work only for
an actually pending relation or required event under the preceding rules.
A completed call, release or home return does not certify final target accuracy.
If recorded work appears complete but the environment remains nonterminal,
reconcile the final Family conditions against actual evidence, including required
position, orientation, counts and release. Retain any unverified or unmet
condition as pending and select its applicable reassessment or repair.
An unresolved static goal needs reassessment and applicable repair; success
registration alone does not justify a posture return or another action.

If no applicable operation, useful posture return 
remains, report the unresolved goal, evidence and capability gap under the blocked
contract. Missing capability does not create a binding or justify alias probing.

## BiCoord controller availability and static uncertainty

Reset has no lift option on this backend. A rejected call executed no action; preserve the last actual observation and correct the stated field or capability error. A failed mixed Reset/WAM call does not establish that all mixed calls are unsupported.

Use the available synchronized views and retain unknown relations. Do not home/open hands to obtain a diagnostic view. Reset is not a test release. If no supported useful repair exists, return the exact blocked JSON required by the Tool Contract, without another action. Writing blocked in an action reason is not a blocked report.

When explicitly describing loss of the carried object, source contents, or receiving support, the next selected Primitive must address that missing prerequisite; an unchanged dependent Place or Pour cannot repair it. Before dispatch compare the action's actual arm/object/reference with the current owner and task destination. A supported standalone lane does not replace paired handling when the current object's support still depends on both hands.


Before any dependent Place or Pour, reassess whether its target is still upright, supported and reachable, and whether its source remains controlled with the required contents. If support or control was visibly lost during the previous chunk, do not continue the dependent operation merely because it was already started. Maintain only support that actually exists; select an applicable repair or report the capability gap. Preserve original physical object identities through motion: never substitute an available role binding for a different object actually held.


## Pre-dispatch consistency check

Before choosing an action, reconcile three separate facts: the original physical instance and its destination, the current owner/control evidence, and the destination support/access evidence. Briefly state the relevant evidence or unresolved conflict in reason, without adding new tool parameters. Compare that conclusion with the actual selected arm/object/reference. If they disagree, correct the action before calling the tool. Do not silently resolve uncertainty by copying a name from the next source row.

Place, Carry, Pour and Handover require positive evidence for their applicable control and target relations before dispatch. A reference target that has tilted or lost support is not a valid continuation merely because Place already started. If support is contradicted, restore the missing relation using a physically applicable published repair, or report the specific capability gap; do not perform the dependent action and promise to check afterward. A tilt that cannot be resolved from available views remains unknown, not upright by default.

After Handover, preserve the same original instance and destination. Select receiver Place only after receiver control and giver release are supported by the returned views. If both hands show the object still in an in-progress transfer, continue the applicable Handover. If it is visibly dropped, repair acquisition first. Reset of a hand that may still hold the required object is not a contact test or a way to inspect the scene.

A mismatch between the intended and actually acquired object changes the current work, not the catalog role meanings. Resolve which original instance is held before selecting its published complete binding; if identity cannot be reconciled, do not transport a guessed role. A reported execution error supplies no motion or new ownership. Rejected Recover without an anchor is not a successful repair; choose from the last actual observation and only request that anchor when one exists.


An unknown destination identity is different from uncertain final placement accuracy: it does not permit provisional Place. In size matching, if the correspondence is unresolved, do not pick a convenient pad or substitute the reference example's position mapping. Reconcile the comparable initial outlines and actual source instance in the existing views first; if no supported useful action can resolve the required correspondence, report that specific missing prerequisite rather than guess a destination. Likewise, a Head view showing a toppled support overrides a Wrist silhouette that only shows contact beneath a carried block; local contact does not re-establish an upright target.
""",
        ),
        (
            "failure.md",
            {
                "id": "failure",
                "scope": "global",
                "kind": "failure",
                "title": "Conditional failure patterns and evidence boundaries",
                "applies_when": (
                    "Choosing whether to repeat the executed Primitive or "
                    "use a later demonstrated action."
                ),
                "confidence": "probable",
                "status": "development_evidence",
                "evidence": {
                    "cells": [
                        "v86/balance_roller/episode56",
                        "v87/balance_roller/episode56",
                        "v87/extract_bottom_block_to_top/episode12",
                    ],
                    "attempts": 3,
                    "failed_seeds": [12, 56],
                    "contradicted_by": [],
                },
            },
            """# Applicability of failure experience

These are conditional failure patterns, not extra Primitive completion tests
or a requirement to reset every difficult attempt. A matching pattern must be
supported by current observations. Apply the authoritative Primitive boundary
without adding lift, motion, or another call after its evidence is established.
Unknown, contradicted, and established relations require different decisions.
Uncertainty does not prove failure or mechanical stalling; a confirmed loss of
control does not become uncertainty that licenses more Place. Preserve the
current complete composition while its boundary is uncertain and its physical
prerequisites remain valid. Once established, use the next applicable reviewed
action; after a genuine lost prerequisite, repair it under Strategy.

# Premature Primitive advance

Describing a failed prerequisite and then dispatching the action that depends
on it is still a decision error. An unavailable repair does not restore that
prerequisite. Do not turn a blocked relation into a claim that an unrelated
available action will solve it; preserve the uncertainty and reassess the
smallest physically useful supported repair.

A completed tool dispatch, recipe position, elapsed chunks, plausible intent,
or isolated gripper change does not establish the executed Primitive boundary.
Advancing on those cues can invoke a later action without its required object
control or spatial relation. Compare the current observation with the prior one
and apply the executed Primitive definition. If required evidence is absent,
unclear or contradicted, do not reason as though the later action's prerequisites
hold. An unavailable or rejected repair does not make the next Primitive
admissible. Continue an applicable demonstrated lane, maintain an established
lane, or recover toward an expert-reachable relation instead.

# Apparent completion before environment termination

A plausible arrangement is not task success while the environment remains
nonterminal. Do not conclude that further action is unnecessary or repeat a
posture-only action without a concrete retry purpose. Reinspect the current
task relations, keep uncertain relations unknown, and act on the nearest
missing relation through an applicable demonstrated composition or bounded
local repair. A rejected composition caused no motion and must not be counted
as progress or repeated unchanged.

# Posture-only recovery loop

Recover and Reset do not restore object state. Repeating either tool without a
specific demonstrated retry merely consumes budget and cannot repair a lost
task relation. Recover must return to the initial posture of the unchanged
current Primitive, not to the posture before its latest chunk.

# Place without object control

Place cannot establish its requested relation when the assigned arm no longer
controls the object. Reacquire the same expert role with a reviewed applicable
action before retrying Place; do not treat release, proximity or an open gripper
as evidence that Place can move an uncontrolled object.

# Projected overlap mistaken for a spatial relation

Image-plane overlap alone does not prove that an object is inside a container,
supported by a surface or stacked on another object. Advancing from overlap can
release the object into free space and destroy the expert route. Keep the
relation unknown until enclosure or support geometry is visible and persists
after release or settling in a subsequent synchronized observation.

# Capability-name probing

After an exact composition is rejected without motion, do not probe descriptive
aliases or unrelated Primitive/object pairs. Use a loaded reviewed composition
that remains applicable, or identify the state as lacking an expert-reachable
repair. Rejection is capability evidence, not scene progress.
""",
        ),
    ]
    for filename, metadata, body in leaves:
        relative = f"global/{filename}"
        path = global_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_frontmatter(metadata, body))
        hashes[relative] = _sha(path)
        index_rows.append((metadata["title"], relative, metadata["applies_when"]))
    return hashes, index_rows


def _released_annotation_inventory(
    annotations: Path,
) -> tuple[dict[str, list[Path]], int]:
    """Select published episodes from the manifest-bound review inventory.

    Annotation directories may retain excluded candidates. Their presence is
    not authority to add them to the released Memory source corpus.
    """
    root = annotations.parent
    manifest = _load_json(root / "dataset_manifest.json")
    relative = manifest.get("review_records")
    if not isinstance(relative, str) or not relative:
        raise ValueError("PrimitiveWAM release has no review episode inventory")
    inventory_path = (root / relative).resolve()
    if not inventory_path.is_relative_to(root.resolve()):
        raise ValueError("PrimitiveWAM review inventory escapes release root")
    expected = (manifest.get("artifacts_sha256") or {}).get(relative)
    if not isinstance(expected, str) or _sha(inventory_path) != expected:
        raise ValueError("PrimitiveWAM review episode inventory hash mismatch")
    inventory = _load_json(inventory_path)
    paths: dict[str, list[Path]] = {}
    seen: set[tuple[str, int]] = set()
    for row in inventory.get("episodes") or []:
        task, episode = row.get("task"), row.get("episode")
        if (
            not isinstance(task, str)
            or not task
            or not isinstance(episode, int)
            or episode < 0
            or Path(task).name != task
        ):
            raise ValueError("PrimitiveWAM review episode identity is invalid")
        key = (task, episode)
        if key in seen:
            raise ValueError(f"duplicate PrimitiveWAM review episode: {key}")
        seen.add(key)
        path = annotations / task / f"episode{episode}.json"
        if not path.is_file():
            raise ValueError(f"released PrimitiveWAM annotation is missing: {path}")
        paths.setdefault(task, []).append(path)
    declared = int(manifest.get("episodes") or -1)
    if len(seen) != declared:
        raise ValueError(
            "PrimitiveWAM review episode coverage mismatch: "
            f"observed={len(seen)} declared={declared}"
        )
    for task_paths in paths.values():
        task_paths.sort(key=lambda path: int(path.stem.removeprefix("episode")))
    return paths, declared


def build(
    *,
    task_source: Path = DEFAULT_TASK_SOURCE,
    primitive_source: Path = DEFAULT_PRIMITIVE_SOURCE,
    catalog: Path = DEFAULT_CATALOG,
    instruction_root: Path = DEFAULT_INSTRUCTION_ROOT,
    annotations: Path = DEFAULT_ANNOTATIONS,
    runtime_bindings: Path | None = None,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    task_source, primitive_source = _resolve(task_source), _resolve(primitive_source)
    catalog, instruction_root = _resolve(catalog), _resolve(instruction_root)
    annotations = _resolve(annotations)
    runtime_bindings = (
        _resolve(runtime_bindings) if runtime_bindings is not None else task_source
    )
    output = _resolve(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite: {output}")
    task_manifest, catalog_value = _validate_sources(
        task_source, primitive_source, catalog, instruction_root
    )
    runtime_values, runtime_sources, runtime_manifest_sha256 = _load_runtime_bindings(
        runtime_bindings, task_manifest.get("tasks") or {}
    )
    released_annotations, declared_episodes = _released_annotation_inventory(
        annotations
    )
    if set(released_annotations) != set(task_manifest.get("tasks") or {}):
        raise ValueError(
            "PrimitiveWAM annotation inventory and Memory task scope disagree"
        )
    (output / "global").mkdir(parents=True)
    (output / "task-specific").mkdir(parents=True)
    (output / "task-family").mkdir(parents=True)
    (output / "binding").mkdir(parents=True)
    memory_hashes, index_rows = _publish_memory_layers(output, primitive_source)

    task_hashes: dict[str, str] = {}
    released_tasks: dict[str, dict[str, Any]] = {}
    source_selections: dict[str, dict[str, Any]] = {}
    induction_lineage: dict[str, Any] = {}
    expert_task_records: list[dict[str, Any]] = []
    corpus_episode_count = 0
    for task, entry in sorted((task_manifest.get("tasks") or {}).items()):
        # The prior reference selects only the adapter-private runtime binding.
        # Task Family itself is induced from every v11 annotation for the task.
        source_reference = str(
            entry.get("prior_reference") or entry.get("default_reference") or ""
        )
        if not source_reference.startswith(f"{task}_s"):
            raise ValueError(f"Task has no valid expert prior selector: {task}")
        published_reference = source_reference
        task_goal = _task_goal(instruction_root, task)
        annotation_paths = released_annotations[task]
        excluded_annotation_paths = sorted(
            set((annotations / task).glob("episode*.json")) - set(annotation_paths)
        )
        if not annotation_paths:
            raise ValueError(f"v11 annotation corpus is empty: {task}")
        audits: list[dict[str, Any]] = []
        rejected_routes: list[dict[str, str]] = []
        annotation_hashes: dict[str, str] = {}
        total_commands = 0
        for annotation_path in annotation_paths:
            annotation = _load_json(annotation_path)
            episode = int(annotation.get("episode", -1))
            if (
                annotation.get("task") != task
                or annotation_path.stem != f"episode{episode}"
            ):
                raise ValueError(f"v11 annotation identity mismatch: {annotation_path}")
            reference = f"{task}_s{episode}"
            episode_audit = _demonstration_from_annotation(
                task=task,
                reference=reference,
                task_goal=task_goal,
                annotation=annotation,
            )
            total_commands += len(episode_audit["historical_solution"])
            catalog_status = "PASS"
            catalog_error = None
            try:
                phase_actions = [
                    _canonicalize_action_to_catalog(
                        task=task,
                        action=row["demonstrated_action"],
                        catalog=catalog_value,
                    )
                    for row in episode_audit["historical_solution"]
                ]
                _audit_task_catalog_closure(
                    task=task, actions=phase_actions, catalog=catalog_value
                )
                for row, action in zip(
                    episode_audit["historical_solution"], phase_actions
                ):
                    row["demonstrated_action"] = action
            except ValueError as exc:
                catalog_status = "QUARANTINED"
                catalog_error = str(exc)
                rejected_routes.append({"cell": reference, "reason": catalog_error})
            audits.append(episode_audit)
            annotation_label = _label(annotation_path)
            annotation_sha256 = _sha(annotation_path)
            annotation_hashes[annotation_label] = annotation_sha256
            expert_task_records.append(
                {
                    "source_annotation": annotation_label,
                    "source_annotation_sha256": annotation_sha256,
                    "catalog_status": catalog_status,
                    **({"catalog_error": catalog_error} if catalog_error else {}),
                    **episode_audit,
                }
            )
        corpus_episode_count += len(audits)
        audit = _aggregate_expert_corpus(
            task=task,
            task_goal=task_goal,
            audits=audits,
            rejected_routes=rejected_routes,
        )

        # Runtime actor/physics grounding is reference-linked but not Task
        # Memory. Keep it in an adapter-private sidecar under this release.
        runtime_binding = runtime_values[task]
        family_relative = _task_family_relative(task)
        family_path = output / family_relative
        family_path.write_text(_task_family(task, audit["task_goal"], audit))
        binding_relative = f"binding/{published_reference}.json"
        binding_path = output / binding_relative
        binding_path.write_text(
            json.dumps(runtime_binding, indent=2, ensure_ascii=False) + "\n"
        )
        task_hashes[family_relative] = _sha(family_path)
        task_hashes[binding_relative] = _sha(binding_path)
        released_tasks[task] = {
            "prior_reference": published_reference,
            "default_reference": None,
            "runtime_binding": binding_relative,
            "expert_references": [],
            "rollout_references": [],
            "references": [],
            "task_family": family_relative,
        }
        source_selections[task] = {
            "runtime_binding_reference": source_reference,
            **runtime_sources[task],
            "annotation_root": _label(annotations / task),
            "annotation_set_sha256": hashlib.sha256(
                json.dumps(
                    annotation_hashes, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest(),
            "source_episode_count": len(audits),
            "unreleased_annotation_candidates": [
                _label(path) for path in excluded_annotation_paths
            ],
            "catalog_closed_episode_count": len(audits) - len(rejected_routes),
            "quarantined_route_count": len(rejected_routes),
            "route_variant_count": len(audit["expert_routes"]),
            "source_command_count": total_commands,
        }
        induction_lineage[task] = {
            "goal_authority": {
                "source": _label(
                    ROOT / "third_party/BiCoord-Bench/envs" / f"{task}.py"
                ),
                "source_sha256": _sha(
                    ROOT / "third_party/BiCoord-Bench/envs" / f"{task}.py"
                ),
                "observable_projection": GOAL_CONDITIONS[task],
                "native_methods": {
                    node.name: ast.get_source_segment(
                        (
                            ROOT / "third_party/BiCoord-Bench/envs" / f"{task}.py"
                        ).read_text(),
                        node,
                    )
                    for node in ast.walk(
                        ast.parse(
                            (
                                ROOT / "third_party/BiCoord-Bench/envs" / f"{task}.py"
                            ).read_text()
                        )
                    )
                    if isinstance(node, ast.FunctionDef)
                    and node.name in {"check_success", "check", "check_target"}
                },
            },
            "annotation_set_sha256": source_selections[task]["annotation_set_sha256"],
            "role_evidence": audit["reference_legend"],
            "solution_variants": [
                {
                    "ordinal": index,
                    "route_sha256": hashlib.sha256(
                        json.dumps(
                            route["historical_solution"],
                            sort_keys=True,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest(),
                    "evidence_cells": route["evidence_cells"],
                    "historical_solution": route["historical_solution"],
                }
                for index, route in enumerate(audit["expert_routes"], 1)
            ],
            "quarantined_routes": audit["rejected_routes"],
        }

    if corpus_episode_count != declared_episodes:
        raise ValueError(
            "PrimitiveWAM v11 annotation coverage mismatch: "
            f"observed={corpus_episode_count} declared={declared_episodes}"
        )

    lineage_path = output / "lineage/task_family_induction.json"
    lineage_path.parent.mkdir(parents=True)
    lineage_path.write_text(
        json.dumps(
            {
                "schema": "awam-task-family-full-corpus-lineage-v2",
                "source": _label(annotations.parent),
                "source_manifest_sha256": _sha(
                    annotations.parent / "dataset_manifest.json"
                ),
                "source_episode_count": corpus_episode_count,
                "tasks": induction_lineage,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    task_hashes["lineage/task_family_induction.json"] = _sha(lineage_path)
    expert_records_relative = "lineage/expert_task_records.jsonl"
    expert_records_path = output / expert_records_relative
    expert_records_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in expert_task_records
        )
    )
    task_hashes[expert_records_relative] = _sha(expert_records_path)

    index_lines = [
        "# Layered memory index",
        "",
        "Generated from released global Memory leaves. Expert demonstrations "
        "are fused into Task Family as defeasible priors, not runtime successors.",
        "",
        "## Primitive definitions",
        "",
    ]
    index_lines.extend(
        f"- [{title}]({relative}) — {applies}"
        for title, relative, applies in index_rows
    )
    index_lines.extend(
        [
            "",
            "## Task Family",
            "",
            "One task-scoped strategy and Primitive-use guide is "
            "mounted for the active task.",
            "",
            "## Task Specific",
            "",
            "Optional rollout-derived instance experience only; the initial "
            "prior release contains no Task Specific cells.",
        ]
    )
    (output / "MEMORY.md").write_text("\n".join(index_lines) + "\n")

    manifest = {
        "schema": "awam-rpent-layered-memory-release-v5",
        "memory_system_version": "v5",
        "release_version": "current",
        "release_id": "bicoord-memory-current",
        "benchmark": "bicoord",
        "status": "STAGED_NOT_EFFECTIVENESS_VALIDATED",
        "self_contained": True,
        "source_release": _label(task_source),
        "source_release_manifest_sha256": _sha(task_source / "release_manifest.json"),
        "primitive_source": _label(primitive_source),
        "primitive_source_sha256": _sha(primitive_source),
        "condition_catalog": _label(catalog),
        "condition_catalog_sha256": _sha(catalog),
        "runtime_grounding_source": _label(runtime_bindings),
        "runtime_grounding_source_schema": "awam-rpent-layered-memory-release-v5",
        "runtime_grounding_source_manifest_sha256": runtime_manifest_sha256,
        "task_binding_location": "binding/<reference>.json",
        "official_instruction_root": _label(instruction_root),
        "tasks": released_tasks,
        "artifacts_sha256": task_hashes,
        "source_selections": source_selections,
        "coverage": {
            "authoritative_task_count": len(catalog_value["tasks"]),
            "released_task_count": len(released_tasks),
            "missing_tasks": [],
            "extra_tasks": [],
        },
        "memory_artifacts": {"files": memory_hashes},
        "global_memory": {
            "published_kinds": ["primitive", "perception", "strategy", "failure"],
            "allowed_kinds": ["primitive", "perception", "strategy", "failure"],
            "leaves": {
                path: digest
                for path, digest in memory_hashes.items()
                if path.startswith("global/")
            },
            "default_leaves": [
                "global/primitive.md",
                "global/perception.md",
                "global/strategy.md",
                "global/failure.md",
            ],
        },
        "task_specific_memory": {
            "source": "actual rollout-derived instance experience only",
            "schema": "awam-rpent-rollout-experience-v1",
            "task_count": 0,
            "references_per_task": 0,
            "initial_cells": 0,
            "contains_success_metadata": False,
            "contains_cadence": False,
            "contains_switch_rules": False,
            "contains_runtime_cursor": False,
            "contains_expert_execution_route": False,
            "contains_embedded_runtime_binding": False,
            "catalog_closure_audited": True,
            "runtime_binding_linked_by_manifest": True,
        },
        "task_family_memory": {
            "status": "PUBLISHED",
            "scope": "task-family",
            "format": "rpent-native-yaml-frontmatter-markdown",
            "suite": TASK_FAMILY_SUITE,
            "regime": TASK_FAMILY_REGIME,
            "canonical_filename": "task-family_{suite}_{regime}_t{task_id}.md",
            "merge_policy": "same-body-strengthen-different-body-conflict",
            "task_count": len(released_tasks),
            "contains_runtime_cursor": False,
            "contains_expert_prior_solution": True,
            "expert_prior_source": "complete primitivewam_11 annotation corpus",
            "source_episode_count": corpus_episode_count,
            "catalog_closed_episode_count": sum(
                row["catalog_closed_episode_count"]
                for row in source_selections.values()
            ),
            "quarantined_route_count": sum(
                row["quarantined_route_count"] for row in source_selections.values()
            ),
            "private_expert_records": expert_records_relative,
            "private_expert_record_count": len(expert_task_records),
            "policy": (
                "task-scoped goal, summarized expert solution backbone, "
                "role/Primitive composition support and guidance without "
                "a runtime cursor; full normalized expert records remain "
                "private lineage"
            ),
        },
        "primitive_definition_memory": {
            "status": "PUBLISHED",
            "scope": "global/primitive",
            "source": "Memory v4 Primitive runtime definitions",
            "files": {
                path: digest
                for path, digest in memory_hashes.items()
                if path == "global/primitive.md"
            },
        },
        "effectiveness_status": "NOT_RUN",
    }
    (output / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    (output / "README.md").write_text(
        "# BiCoord Memory v5\n\n"
        "Full 15-task RPent-native staged corpus. `task-family/` contains one "
        "canonical leaf per task with the task goal, a representative expert "
        "backbone and all supported Primitive compositions summarized from the "
        "PrimitiveWAM v11 corpus, task policy and "
        "task-conditioned Primitive guidance. It is not a runtime cursor. "
        "`task-specific/` is reserved exclusively for experience induced from "
        "actual rollouts and is empty in this initial prior release. Complete "
        "normalized per-episode expert records are hash-bound private lineage, "
        "not Planner-visible Task Specific memory.\n\n"
        "`global/primitive.md` preserves the v4 authoritative Primitive-definition "
        "body under an RPent-native Global leaf. "
        "The remaining `global/` leaves contain only cross-task perception, strategy "
        "and failure guidance. `binding/` is adapter-private and never model-visible.\n\n"
        "Status: staged and hash-bound. Static/load validation does not establish "
        "Planner effectiveness; paired online evaluation remains required.\n"
    )
    return manifest
