"""Render BiCoord source knowledge with the RoboDojo Family responsibilities."""

from __future__ import annotations
import json
import re


def _sections(text: str, level: int) -> list[tuple[str, str]]:
    matches = list(re.finditer(r"^" + "#" * level + r" ([^\n]+)\n", text, re.M))
    return [
        (
            m.group(1),
            text[
                m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(text)
            ].strip(),
        )
        for i, m in enumerate(matches)
    ]


DECISION_RELATION_GUIDANCE = {
    "match_blocks_with_signs": "Keep each original left/middle/right instance bound to its original descriptor even after transport. Its size-matched pad is determined from comparable base/target evidence, not top/bottom screen order or source example. Never alternate top/middle/bottom merely because a Place did not complete. An actually acquired different instance must use that instance's bindings; current table position does not rename it.",
    "exchange_mics": "Track original-left and original-right separately from current owners and the staged middle pickup. A successful swap requires original-left at the original-right region and original-right at the original-left region. Do not infer these assignments from two microphones being near two signs. If Handover receiver identity/control is unresolved, do not Place it as a guessed original and do not Reset a potentially holding giver as a test.",
    "extract_bottom_block_to_top": "Before every dependent bottom Place, reassess that the original upper block is upright and actually supported by the middle/left-hand chain or the platform stack. Visible tilt invalidates the dependent Place even if a prior paired Place was selected. Do not Place first and check target support afterward. Do not confuse independent platform support with valid active left support, which can still justify paired Place. If the reference-only upper has fallen and no published repair restores it, report that concrete gap.",
}


def align_bicoord_family(text: str) -> str:
    """Preserve authored task knowledge; separate strategy from callable evidence."""
    if "\n## Strategy\n" in text and "\n## Capabilities\n" in text:
        return text
    fm, rest = text.split("\n# Task family memory", 1)
    sections = dict(_sections(rest, 2))
    expert = dict(_sections(sections["Expert solution summary"], 3))
    backbone = expert.get("Reference solution backbone", "")
    actions = []
    intent = ""
    for line in backbone.splitlines():
        m = re.match(r"\d+\. \*\*Intent:\*\* (.*)", line)
        if m:
            intent = m.group(1)
        m = re.search(r"\*\*(?:Reviewed|Source) action:\*\* `(.*)`", line)
        if m:
            actions.append((intent, json.loads(m.group(1))))
    guidance = sections.get("Task-conditioned Primitive guidance", "")
    primitives = dict(_sections(guidance, 3))
    preferences = []
    for primitive, authored in primitives.items():
        contexts = []
        for intent, action in actions:
            lanes = [
                (side, lane)
                for side in ("left", "right")
                if isinstance((lane := action.get(side)), dict)
            ]
            if not any(lane.get("primitive") == primitive for _, lane in lanes):
                continue
            composition = "; ".join(
                side
                + " "
                + lane["primitive"]
                + " "
                + lane.get("object", "")
                + (" relative to " + lane["reference"] if lane.get("reference") else "")
                for side, lane in lanes
            )
            contexts.append(
                f"- For the source-method intent “{intent}”, prefer the supported complete composition: {composition}. Preserve the peer responsibility while its physical relation remains pending."
            )
        if not contexts and "randomiz" in backbone.lower():
            collection = {
                "Grasp": "Prefer acquisition of one grounded original instance per side; keep an unresolved peer acquisition active while the controlled object is deposited, using a published full pairing. After a deposit, acquire that side’s other original instance without renaming an unsuccessfully acquired object as remaining.",
                "Place": "Prefer the applicable coordinated deposit: place the currently controlled instance into the task destination while the peer retains its object or continues its unresolved Grasp. The depositing side may next acquire its remaining instance while the peer deposits. Neither side is universally first.",
                "Hold": "Prefer the published Hold pairing when that arm actually retains its acquired instance while the peer deposits or acquires. If its acquisition remains unfinished, retain the Grasp responsibility instead of assigning Hold.",
            }
            if primitive in collection:
                contexts = ["- " + collection[primitive]]
        if not contexts:
            contexts = [
                "- Use this operation in the scene-applicable conditional route and complete compositions above; the source evidence does not establish one universal first arm or object order. Preserve the currently controlled instance and any coupled peer responsibility."
            ]
        preferences.extend(
            [
                f"### {primitive}",
                "",
                "#### Expert use preference",
                "",
                *dict.fromkeys(contexts),
                "",
                "Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.",
                "",
                "#### Task use and grounded roles",
                "",
                authored,
                "",
            ]
        )
    order = (
        "The expert randomizes collection order. Preserve each original instance and complete all destination obligations; choose the currently feasible coordinated collection branch rather than imposing one reference episode’s side or object order."
        if "randomiz" in backbone.lower()
        else "Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal."
    )
    coordination = "Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities."
    extra = [
        (name, body)
        for name, body in sections.items()
        if name
        not in {
            "Goal semantics",
            "Goal conditions",
            "Solution policy",
            "Expert route preference",
            "Repair policy",
            "Expert solution summary",
            "Task-conditioned Primitive guidance",
        }
    ]
    rows = [
        fm,
        "# Task family memory",
        "",
        "## Task definition",
        "",
        sections["Goal semantics"],
        "",
        "### Completion conditions",
        "",
        sections["Goal conditions"],
        "",
        "## Task roles",
        "",
        expert.get("Canonical roles", ""),
        "",
        expert.get("Solution applicability and role continuity", ""),
        "",
        "## Strategy",
        "",
        "### Task requirements",
        "",
        sections["Goal semantics"],
        "",
        "### Object order preference",
        "",
        order,
        "",
        "### Conditional route experience",
        "",
        sections.get("Solution policy", ""),
        "",
        sections.get("Expert route preference", "").replace(
            "### Task route and departure conditions",
            "#### Task route and departure conditions",
        ),
        "",
    ]
    if expert.get("Layout-conditioned expert solution"):
        rows.extend(
            [
                "#### Layout-conditioned expert solution",
                "",
                expert["Layout-conditioned expert solution"],
                "",
            ]
        )
    rows.extend(
        [
            "#### Source-method example",
            "",
            "The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.",
            "",
            backbone,
            "",
            "### Arm coordination",
            "",
            coordination,
            "",
            "### Local route repair",
            "",
            sections.get("Repair policy", ""),
            "",
        ]
    )
    for name, body in extra:
        rows.extend(["### " + name, "", body, ""])
    rows.extend(
        [
            "## Capabilities",
            "",
            "Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.",
            "",
            "### Supported Primitive compositions",
            "",
            expert.get("Supported Primitive compositions", ""),
            "",
            "## Primitive use preferences",
            "",
            *preferences,
        ]
    )
    task = re.search(r"^task_id: (.+)$", fm, re.M).group(1).strip()
    rendered = "\n".join(rows).rstrip() + "\n"
    if task in DECISION_RELATION_GUIDANCE:
        rendered = rendered.replace(
            "## Capabilities",
            "### Task identity and dependency check\n\n"
            + DECISION_RELATION_GUIDANCE[task]
            + "\n\n## Capabilities",
            1,
        )
    return rendered


ROUTE_POLICY = """## Expert route preference

Identify the pending goal, original object identities, destinations and current arm owners first. Prefer the applicable complete expert route described below, retaining its acquisition, transfer, delivery and coupled support responsibilities. A callable Primitive or standalone binding is not evidence that a complete alternative route can reach the current destination. Catalog closure proves dispatchability, not current physical applicability or checkpoint competence. Do not choose a route merely because its Primitive is frequent.

Use the reference backbone as a conditional method when its layout and ownership apply, not a fixed sequence cursor. Where this Family documents layout alternatives or randomized object orders, select that applicable alternative rather than imposing the example's order. Maintain a useful coupled composition while both responsibilities remain pending. Omit a lane only after its physical responsibility is fulfilled or no longer needed and the remaining complete binding is published. An empty peer alone does not prove the active hand controls the object.

Departure from the selected route needs specific observed changed ownership, access, support, containment or destination geometry and an applicable published alternative that addresses that change. A failed or rejected call alone does not establish such an alternative. Keep original identities and unfinished destinations through local repair; re-enter the same route when its inputs are restored. Do not use transport, delivery or handover as a possession test or posture-only maneuver. Route completion is assessed from actual relations, never source row order or call count.
"""

TASK_ROUTE_PREFERENCES = {
    "exchange_pots": """For the source two-pot layout, prefer the complete paired-pot swap: both hands acquire original pot A, deposit A in the right temporary region, acquire original pot B, deliver B to A's original region, reacquire A at the temporary region and deliver A to B's original region. Keep the paired support responsibility through each shared-pot transport. A standalone Grasp/Place in the catalog does not establish that one hand can safely perform this shared-pot route. Departure needs actual one-hand control and a physically applicable published full alternative. Keep both initial regions anchored; release in a temporary region never completes the final swap.""",
    "exchange_mics": """For microphones on the two signs, prefer the coordinated exchange: acquire both originals; left Carry of original-left with right Place of original-right between signs; left Carry with right Align to prepare transfer of original-left; paired Handover to the right; left Grasp of staged original-right with right Place of original-left to the right sign; complete left delivery to the left sign while preserving any unfinished right placement. Choose continuations from actual owners. Do not replace Carry/Align or Handover with a single-arm delivery merely because a Place binding exists. A released original-right microphone at staging is the later middle pickup, not the microphone just received by the right hand.""",
    "match_blocks_with_signs": """Resolve each original block's bottom-face size and matching sign before delivery; the example's right/top, middle/middle, left/bottom correspondence is not universal size truth. Prefer the source transfer route for each selected block: left Grasp, left Carry with right Align of that same instance, paired Handover, then right Place to its grounded size-matched sign. The source may pipeline left acquisition of the next block with right delivery of the current block when that exact complete binding and both physical inputs apply. Preserve that useful coordination rather than forcing serial idle arms. Receiver control and giver release are required before delivery; an empty-hand Handover is not a way to recover posture. Choose object order from the applicable source branch and current access, not a histogram of callable Grasp roles.""",
    "handover_block_with_bowls": """While the red block remains in the source left bowl, prefer the complete two-bowl route: paired bowl Grasp, left Pour together with right Carry of the receiving bowl into the middle air, then right Place of the block-containing receiving bowl at the designated gray area. Before transfer establish bowl control and a receiving approach that can catch the block. Keep both lanes during the coupled transfer. Source emptiness does not prove receiver containment. If the block spills onto the table, this route's prerequisite is lost and the published bowl bindings do not supply a loose-block recovery route; neither Recover nor empty-source Pour restores it.""",
    "extract_bottom_block_to_top": """For the applicable original stack, prefer the complete support/extraction route: left Grasp middle with right Grasp bottom, left Place middle to platform with right Grasp retaining bottom, then paired Place while the left continues seating and supporting middle/upper and the right delivers bottom above upper; finish the published right Place only when the left responsibility is physically fulfilled. Independent platform support need not precede the paired Place while active stable left support remains. Do not omit that support lane merely because standalone right Place is callable. Visible tilt or loss of support invalidates dependent placement until repaired; the catalog supplies no new upper-block grasp.""",
}


def expert_route_preference(task: str) -> str:
    detail = TASK_ROUTE_PREFERENCES.get(task)
    return ROUTE_POLICY + (
        "\n### Task route and departure conditions\n\n" + detail + "\n"
        if detail
        else ""
    )
