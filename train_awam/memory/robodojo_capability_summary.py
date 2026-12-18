"""Phase-conditioned expert coverage, distinct from learned policy competence."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

SIDES = ("left", "right", "dual_arm")

CAPABILITY_INTERPRETATION = "Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work."


def _key(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _action(record):
    value = record.get("primitive_action") or record.get("demonstrated_action") or {}
    return {s: value[s] for s in SIDES if isinstance(value.get(s), dict)}


def _lanes(action):
    return list(action.items())


def _next_effect(records, index, side):
    initial = _action(records[index]).get(side)
    for other in records[index + 1 :]:
        action = _action(other)
        for arm, lane in _lanes(action):
            if arm != side and arm != "dual_arm":
                continue
            if other.get("executable_capability") is False:
                return None
            if lane.get("primitive") == "Grasp":
                if lane == initial:
                    continue
                return None
            if lane.get("primitive") not in {"Hold", "Reset", "Recover", "Observe"}:
                return {
                    k: v
                    for k, v in lane.items()
                    if k not in {"giver_arm", "receiver_arm"}
                }
    return None


def _phase(episode, record, index):
    action = _action(record)
    if episode["task"] == "cover_blocks":
        refs = [lane.get("reference", "") for _, lane in _lanes(action)]
        if any(lane.get("primitive") == "Grasp" for _, lane in _lanes(action)):
            refs.extend(
                (
                    (_next_effect(episode["records"], index, s) or {}).get(
                        "reference", ""
                    )
                )
                for s in action
            )
        if any(ref.startswith("away from ") for ref in refs):
            return "uncover"
        if any(ref.startswith("over the ") for ref in refs):
            return "cover"
    interval = record.get("interval")
    skills = episode.get("skills", [])
    if interval and skills:

        def overlap(s):
            return max(
                0,
                min(interval[1], s["end_frame"])
                - max(interval[0], s["start_frame"])
                + 1,
            )

        skill = max(skills, key=overlap)
        if overlap(skill) > 0:
            args = skill.get("arguments", {})
            return skill["skill_name"] + (
                " / " + str(args["destination"]) if args.get("destination") else ""
            )
    return "task operations"


def analyze_release(
    root: Path, *, minimum_episodes: int = 10, majority_share: float = 0.7
):
    root = Path(root)
    expert_source = root / "lineage/expert_capability_source_records.jsonl"
    if not expert_source.exists():
        expert_source = root / "lineage/expert_task_records.jsonl"
    episodes = [
        json.loads(line) for line in expert_source.read_text().splitlines() if line
    ]
    native = defaultdict(list)
    for ep in episodes:
        if ep.get("split") == "train":
            native[ep["task"]].append(ep)
    videos = defaultdict(list)
    p = root / "lineage/open_capability_source_records.jsonl"
    if not p.exists():
        p = root / "lineage/open_video_records.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            ep = json.loads(line)
            if ep["task"] not in native:
                videos[ep["task"]].append(ep)
    result = {}
    manifest = json.loads((root / "release_manifest.json").read_text())
    for task in sorted(manifest["tasks"]):
        source = native.get(task) or videos.get(task) or []
        groups = defaultdict(
            lambda: dict(opportunities=set(), variants=defaultdict(set))
        )
        records_by_action = defaultdict(list)
        phase_counts = defaultdict(set)
        for ep in source:
            ep_id = ep.get("source_episode", ep.get("episode"))
            for index, record in enumerate(ep.get("records", [])):
                if task in native and record.get("executable_capability") is not True:
                    continue
                action = _action(record)
                if not action:
                    continue
                # Match the same source-role exclusion used by the runtime catalog.
                if task == "fill_pen_holder" and any(
                    lane.get("primitive") == "Place"
                    and lane.get("object") == "the pen holder"
                    and lane.get("reference") == "into the pen holder"
                    for _, lane in _lanes(action)
                ):
                    continue
                phase = _phase(ep, record, index)
                purpose = []
                for side, lane in _lanes(action):
                    if lane.get("primitive") == "Grasp":
                        effect = _next_effect(ep["records"], index, side)
                        if effect:
                            purpose.append(effect)
                goal = sorted(
                    [
                        {
                            k: (
                                "placement"
                                if k == "primitive" and v in {"Place", "place_precise"}
                                else v
                            )
                            for k, v in lane.items()
                            if k not in {"giver_arm", "receiver_arm"}
                        }
                        for _, lane in _lanes(action)
                    ],
                    key=_key,
                )
                purpose = [
                    {
                        k: (
                            "placement"
                            if k == "primitive" and v in {"Place", "place_precise"}
                            else v
                        )
                        for k, v in effect.items()
                    }
                    for effect in purpose
                ]
                context = _key(
                    dict(
                        phase=phase, goals=goal, next_effects=sorted(purpose, key=_key)
                    )
                )
                g = groups[context]
                g["opportunities"].add(ep_id)
                g["variants"][_key(action)].add(ep_id)
                phase_counts[phase].add(ep_id)
                records_by_action[(phase, _key(action))].append((ep_id, record))
        rows = []
        for context, g in sorted(groups.items()):
            count = len(g["opportunities"])
            for action, ids in sorted(g["variants"].items()):
                n = len(ids)
                share = n / count
                tier = (
                    "limited"
                    if n < minimum_episodes
                    else "main" if share >= majority_share else "conditional"
                )
                if task not in native:
                    tier = "conditional"
                rows.append(
                    dict(
                        context=json.loads(context),
                        action=json.loads(action),
                        episodes=n,
                        eligible_episodes=count,
                        conditional_share=round(share, 4),
                        tier=tier,
                        source_episodes=sorted(ids),
                    )
                )
        pickup_patterns = Counter()
        for ep in source:
            sequence = []
            previous = None
            for record in ep.get("records", []):
                if task in native and record.get("executable_capability") is not True:
                    continue
                action = _action(record)
                if action == previous:
                    continue
                previous = action
                sequence.extend(
                    arm + ": " + lane["object"]
                    for arm, lane in action.items()
                    if lane.get("primitive") == "Grasp"
                )
            pickup_patterns[tuple(sequence)] += 1
        result[task] = dict(
            pickup_route_patterns=[
                dict(sequence=list(seq), episodes=n)
                for seq, n in pickup_patterns.most_common(5)
            ],
            expert_episodes=len(source),
            source_kind="train" if task in native else "video_prior",
            phases={p: len(v) for p, v in sorted(phase_counts.items())},
            evidence=rows,
        )
    return dict(
        schema="robodojo-phase-capability-coverage/v1",
        synthesis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_dataset_manifest_sha256=manifest["source_release_manifest_sha256"],
        expert_records_sha256=hashlib.sha256(expert_source.read_bytes()).hexdigest(),
        video_records_sha256=(
            hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        ),
        policy=dict(
            unit="distinct expert episode per phase and operation/purpose context; no duration weighting",
            minimum_episodes=minimum_episodes,
            majority_share=majority_share,
            video_prior_policy="retain existing exact prior bindings; native episode threshold does not apply",
            meaning="native support filtering heuristic, not model success probability or learned competence",
        ),
        tasks=result,
    )


# Human-reviewed task synthesis: methods are conditional; task constraints are not
# inferred by majority vote. Exact actions are rendered from the source records.
TASK_SUMMARIES = {
    "align_blocks": (
        "Keep all three cubes on the table and align them into one straight, parallel row.",
        "The available operating pattern is shared dual_arm Push through the set square. It does not require a separate tool Grasp.",
    ),
    "arrange_largest_number": (
        "Identify every digit and the actual pad count, then preserve the descending digit-to-pad assignment throughout handling.",
        "Acquire from the digit source side. Deliver pads one and two with the left arm, pads four and five with the right when present; use the listed arm for pad three. Transfer by tabletop Place and reacquisition when acquisition and delivery arms differ. Digit values do not select an acquisition arm.",
    ),
    "build_tower": (
        "Establish and preserve each lower support before loading the next layer; include all eight pieces.",
        "Use left then right single-arm routes for each pair of white supports. Grasp and place each spanning board with dual_arm. Add the brown block and green prism only after the supported layers; their arms depend on access.",
    ),
    "classify_objects": (
        "Complete one category at a time: white left basket → blue middle basket → red right basket; retain every member and avoid cross-category contamination.",
        "Both arms have regular single-object Grasp and Place routes. Choose by source access and keep the category-to-basket mapping. Tabletop staging handles an arm change; independent capability lists do not establish a simultaneous pair.",
    ),
    "classify_objects_by_language": (
        "Use the current language category-to-left/middle/right-basket assignments, not the example allocation.",
        "Use the listed Grasp and Place bindings for direct handling or tabletop transfer of the same category member. Complete category membership remains the goal, not copying the example objects.",
    ),
    "cover_blocks": (
        "Cover all three blocks left to right first; then uncover strictly **red → green → blue**, preserving the initial cup-to-color map.",
        "Covering: left cup and middle cup normally use left Grasp plus left place_precise; right cup uses the right arm. Uncovering: left cup normally uses the left arm, middle cup also normally uses the left arm, and right cup uses the right arm; use Place away from its mapped color. Right-arm middle-cup removal is a limited alternative, not the default. Select the next cup by required color, not by pickup position alone.",
    ),
    "deposit_coin": (
        "Keep the same coin through acquisition/transfer and establish containment in the coin-bank slot.",
        "Both directional acquisition→Handover→receiver place_precise routes are established patterns. Select the depositing hand from bank-side access and acquisition from the holder side; same-arm deposit applies only when its approach is suitable.",
    ),
    "dlc": (
        "Preserve all eight letters in order **R → O → B → O → D → O → J → O**, treating repeated O letters as distinct instances.",
        "The main route places R/O/B/O with left-side bindings and D/O/J/O with right-side bindings. Each precise placement uses the named preceding letter relation. No numeric success criterion is supplied.",
    ),
    "fasten_screws": (
        "Finish all three same-color nut–screw pairs; staging and a completed Twist schedule are not fastening proof.",
        "For each pair use Grasp→place_precise onto its same-color screw→Twist. Both same-side routes occur, with tabletop Place and other-arm reacquisition for cross-side delivery. Keep the current engaged pair through its scheduled attempt.",
    ),
    "fill_egg_holder": (
        "Place four distinct eggs inside and release them **before closing the lid**.",
        "Choose one supported basket-to-holder side: left Grasp plus left place_precise for the four holes and left Close, or the mirrored right-arm route. Preserve the selected route and filled holes; either whole-side route is common.",
    ),
    "fill_pen_holder": (
        "One hand supports the upright holder while the peer inserts all four pens tip-up; the filled holder must stand independently afterward.",
        "Both mirrored responsibility pairs are common: right holder Grasp/Carry/Hold with left pen Grasp/Place, or left holder support with right pen handling. Pen operations use the complete paired Hold+operation binding. Put the filled holder down with its controlling arm.",
    ),
    "fold_clothes": (
        "Fold both sleeves inward before folding the bottom over the upper half, preserving the sleeve folds.",
        "Use left Grasp/Place for the left sleeve and right Grasp/Place for the right sleeve. The bottom fold uses shared dual_arm Grasp and Place.",
    ),
    "general_pickup": (
        "Lift the task-specified target by at least 10 cm while retaining control.",
        "The available route is right Grasp followed by right Carry up in the air. Use the episode target binding rather than treating the example object as universal.",
    ),
    "hang_mugs": (
        "Hang all three mugs by valid handle-to-rack support and release each one.",
        "Direct left Grasp→left rack place_precise and right Grasp→right rack place_precise are the main routes. Right-first pickup is the common starting pattern when that mug layout applies; remaining source and rack access determine later arm choices. Closer-to-other-hand placements are limited transfer alternatives.",
    ),
    "imitate_sorting_sequence": (
        "Observe the five actual deposits, then reproduce **that chronological order** with policy counterparts; keep the two baskets and instances separate.",
        "Every category has the regular left Grasp→left Place into the policy basket route. Right-side acquisition uses right Grasp→right Place in the middle→left Grasp→left basket Place. Staging adds no deposit and does not change the first pending category.",
    ),
    "insert_key": (
        "Acquire the key, transfer ownership, fully insert it and then turn it; insertion alone is incomplete.",
        "Right Grasp→right-to-left Handover→left Insert/Twist is the larger route group. The opposite-direction route is a substantial layout-conditioned alternative. Choose by key source and keyhole approach, retaining the same key.",
    ),
    "insert_tubes": (
        "Seat and release three tubes; follow the configured hole order **middle → right → left**, retaining unfinished holes.",
        "Use right place_precise for the right hole and left place_precise for the left hole. Both arms commonly place the middle hole, so choose its acquisition-to-hole approach from the current layout. Match each Grasp to that delivery responsibility.",
    ),
    "make_kong": (
        "After the opponent discard is released, tip only the three matching tiles; preserve nonmatches upright, then place the extra stack tile upright at the required rightmost site.",
        "Push the identified matching tiles with the applicable listed arm; the first two often use left Push and the third has common left/right variants. The finishing route is left stack Grasp→left-to-right Handover→right place_precise. Ordinary finishing Place is a limited alternative.",
    ),
    "make_toast": (
        "Insert two distinct slices into separate slots **before lowering the lever**, leaving exactly two shelf slices.",
        "Both mirrored complete routes are common: right bread acquisition→right-to-left Handover→left slot placement/lever, or left acquisition→left-to-right Handover→right slot placement/lever. Complete the applicable transfer for each slice; the first slice does not establish transfer for the second.",
    ),
    "match_and_pick_from_conveyor": (
        "Remember the first displayed object and intercept a later matching instance, then lift it at least 10 cm.",
        "Use Observe for the reference appearance and later arrival, then the supported interception Grasp and Carry. The interception hand depends on the published binding and reachable pickup window, not a fixed first-object position.",
    ),
    "organize_table": (
        "Establish clock/drawer, figurine/stand, mouse/pad and keyboard/frame; retain the configured clock → figurine → mouse → keyboard route.",
        "The main complete pattern is left clock Grasp/Place on drawer, left figurine Grasp/place_precise on stand, right mouse Grasp/place_precise on pad, then dual_arm keyboard Push. Clock place_precise and ordinary mouse Place are alternatives; cross-destination figurine/clock rows are not alternative goals.",
    ),
    "pack_objects_into_box": (
        "Clear the receiving area and position/alignment of the box before packing all four objects with their front sides facing left.",
        "Use listed edge-staging Place operations to clear the middle, then box Grasp/Place in the middle. Packing uses same-arm Grasp→place_precise into the box. Both arm routes are common; choose source access while retaining the front-facing-left reference.",
    ),
    "pick_from_conveyor_by_image": (
        "Match the board image, retain the raised basket and place the matching conveyor target inside with the required lift.",
        "The available coupled pattern is right basket acquisition/support with left target Grasp/place_precise, maintaining right Hold. Ordinary Observe cannot preserve a held basket; use the supported waiting/handling composition. Additional target categories need matching bindings.",
    ),
    "play_Xylophone": (
        "Strike all eight keys in order, with a completed strike-and-return event for each key.",
        "Use left Strike for keys one through four, Handover the same implement left-to-right, then right Strike for keys five through eight. Transfer is not another key hit.",
    ),
    "play_stacking_toy": (
        "Put every toy of each shape on its matching peg, preserving prior stacks and shape-to-peg assignment.",
        "Both arm Grasp/place_precise routes are common for each toy group. Peg order and group assignment come from the current shapes and matching pegs; color alone does not select a universal peg or hand.",
    ),
    "play_tic_tac_toe": (
        "Alternate each released policy O with a new released opponent X; finish the board, not just a winning line.",
        "Expert pickup routes use a left-arm group followed by a right-arm group, with both three-left/two-right and two-left/three-right allocations. Ground the source group rather than assigning a universal turn number to an arm. The current empty board cell selects its cell-specific place_precise binding. After each completed O, Observe for the next X; historical games do not prescribe current cells.",
    ),
    "plug_in_charger": (
        "Preserve charger identity and control through transfer and upright insertion into the socket at required depth.",
        "Both acquisition-side Grasp→Handover→socket-side Insert routes are common. Some routes transfer outward and back to change the grasp; use that only for a required approach change, not as a default extra handover.",
    ),
    "pour_balls_into_vase": (
        "Transfer all seven balls into the vase and finish with the source cup upright; spilling is not delivery.",
        "Both left and right Grasp→Pour→Place routes occur. Use directional Handover when source access and vase-side pouring responsibility differ. Retain the pouring hand for cup placement; handover is conditional, not universal.",
    ),
    "pour_by_language": (
        "Preserve the current instruction’s three ordered source-bottle/receiver-bowl pairs.",
        "Use the listed source-side Grasp, correctly paired Pour and upright bottle Place. The example source positions/receiver references are bindings to apply when they match the current instruction, not a replacement for it.",
    ),
    "pour_liquid_into_cup": (
        "Transfer the required liquid amount into the cup and put the source bottle upright afterward.",
        "The main sequence is same-arm Grasp→Pour→Place upright on the table. Left-arm records are more prevalent; the right-arm sequence is a real conditional route. Source and receiver access decide applicability.",
    ),
    "press_by_number": (
        "Read each card independently: complete left red count → blue confirmation → middle red count → blue confirmation; count actual press-and-release events.",
        "Use left Press for both red buttons and right Press for blue. Preserve each group count through repeated policy chunks; blue confirms each red group rather than every red press or only the final task.",
    ),
    "push_T": (
        "Match the T object and pad in both position and orientation while preserving the no-lift requirement.",
        "Both left and right precise-alignment Push routes are common. The closer-to-pad Push is an optional coarse displacement, not a mandatory stage. Select contact direction from the current object-to-pad geometry.",
    ),
    "put_bottles_into_dustbin": (
        "Account for all four bottles as distinct objects and establish containment inside the bin.",
        "The main deposit responsibility is left Grasp/Place. Right-side bottles commonly use right Grasp→right-to-left Handover→left Place. Direct left pickups handle accessible sources; rim placement is unfinished.",
    ),
    "solve_equation": (
        "Solve the displayed equation and select the matching missing piece, preserving its required orientation.",
        "Use the listed left Grasp/place_precise route when its symbol binding matches the answer. The minor-mark example does not provide arbitrary symbol capabilities.",
    ),
    "sort_nesting_dolls_by_size": (
        "Retain the five dolls’ intrinsic size ranks and arrange all five upright from smallest to largest left to right.",
        "The regular delivery pattern places the smallest two with the left arm and largest two with the right; the middle doll has both-arm routes. Tabletop staging handles source/delivery mismatch without changing size rank.",
    ),
    "stack_blocks": (
        "Stack all three distinct blocks; preserve the base and each established support before adding the next block.",
        "Both arm sequences are common: Grasp a block→Place the base, Grasp another uncaught block→place_precise on the first, then Grasp the last uncaught block→place_precise on the stack. Choose by current access; slight overall arm-frequency differences do not establish a universal hand.",
    ),
    "stack_blocks_by_language": (
        "Preserve the instruction’s bottom/middle/top color assignment, with each lower support established before the next layer.",
        "Use the listed base Place and upper-layer place_precise routes, with the color bindings matching the current instruction. The example colors are not a new task order.",
    ),
    "stack_bowls": (
        "Include every bowl in one upright nested stack and preserve the supported recipient/base.",
        "Both base-arm routes occur; first upper placement has common left/right routes, while final stack placement favors the left arm. Choose acquisition from the remaining bowl location and retain the same recipient reference.",
    ),
    "store_laptop_and_headphones": (
        "Store headphones on their stand and the closed laptop upright in its stand; closing does not establish laptop control.",
        "The dominant complete route is left headphones Grasp/place_precise, right laptop Close, left closed-laptop Grasp→left-to-right Handover→right stand place_precise. Right headphones pickup/transfer and right laptop pickup are limited alternatives, not default substitutes.",
    ),
    "store_tools_in_toolbox": (
        "Match all four tool shapes to their slots; one slot’s named binding does not identify every slot.",
        "Use the listed single-arm Grasp/place_precise route when its slot reference matches the tool’s actual destination. Additional slots or cover operations require an applicable binding.",
    ),
    "swap_T": (
        "Preserve each T block’s episode-start position and orientation as the peer’s final target throughout the swap.",
        "The main coupled route controls red with the left arm and blue with the right: left Grasp/Carry clear; left Hold paired with right Grasp/Carry; left precise placement at blue’s original pose with right Hold; right precise placement at red’s original pose. Standalone right Hold is a limited variant, not a substitute for establishing control.",
    ),
    "swap_blocks": (
        "Use the initially empty pad as staging and preserve both original destinations; confirm each of the three completed moves with one middle-button Press.",
        "Left handles pickup from the left pad and right handles the right pad. Middle-pad pickup and destination placement use the applicable listed arm according to the initial empty pad and three-move route. Press is a separate confirmation, not proof of placement.",
    ),
    "sweep_blocks": (
        "Keep broom and dustpan controlled, sweep every block into the pan and leave the pan upright to the left of the broom.",
        "The main complete pattern is left broom Grasp→left-to-right Handover, then left pan Grasp/Carry with right broom Hold, then left pan Hold paired with right broom Use_tool. Do not decompose the required paired responsibilities into unrelated single-arm capabilities.",
    ),
}


def render_family_summary(text: str, profile: dict, task: str) -> str:
    """Show synthesized patterns first; preserve verbatim executable bindings."""
    import re
    from train_awam.memory.robodojo_memory_builder import capability_prose

    critical, method = TASK_SUMMARIES[task]
    text = re.sub(r"^> \*\*Task focus:\*\* .*\n\n", "", text, flags=re.MULTILINE)
    prefix = text.split("## Capabilities\n", 1)[0]
    tiers = defaultdict(dict)
    # Preserve the strongest supported context for each phase/complete action.
    rank = {"main": 0, "conditional": 1, "limited": 2}
    for row in profile["evidence"]:
        if row["tier"] == "limited":
            continue
        phase = row["context"]["phase"]
        action = row["action"]
        key = (phase, _key(action))
        tier = row["tier"]
        old = next((t for t in rank if key in tiers[t]), None)
        if old is None or rank[tier] < rank[old]:
            if old is not None:
                del tiers[old][key]
            tiers[tier][key] = action
    allowed = {_key(r["action"]) for r in profile["evidence"] if r["tier"] != "limited"}
    if not allowed:
        prefix = (
            prefix.split("## Strategy", 1)[0].rstrip()
            + "\n\n## Strategy\n\nNo supported manipulation route is published for this task.\n"
        )
        return (
            prefix.rstrip()
            + "\n\n## Capabilities\n\n### Supported Primitive compositions\n\nNo manipulation composition for this task meets the published expert-support threshold. This task is unsupported by the current operation catalog.\n"
        )
    # Route prose must agree with the restricted executable inventory.
    for obsolete in [
        " A right-side headphone pickup uses its supported right-to-left Handover before the left placement.",
        " Placement references distinguish staging closer to the other hand from precise placement on the mug rack; use the complete binding for the current stage.",
    ]:
        prefix = prefix.replace(obsolete, "")
    blocks = [
        "## Capabilities",
        CAPABILITY_INTERPRETATION,
        "### Supported Primitive compositions",
    ]
    phases = defaultdict(dict)
    for tier in ["main", "conditional"]:
        for (phase, key), action in sorted(tiers[tier].items()):
            phases[phase][key] = action
    for phase, actions in phases.items():
        label = {
            "cover": "Covering — left to right",
            "uncover": "Uncovering — red → green → blue",
        }.get(phase, phase.replace("_", " "))
        prose = capability_prose(
            [
                {
                    "records": [
                        {
                            "executable_capability": True,
                            "demonstrated_action": {"action": "execute_primitive", **a},
                        }
                        for a in actions.values()
                    ]
                }
            ]
        )
        prose = prose.split("\n\nEach call keeps", 1)[0]
        if len(phases) > 1 or phase != "task operations":
            blocks.append("**" + label + ":**")
        blocks.append(prose)
    return prefix.rstrip() + "\n\n" + "\n\n".join(blocks) + "\n"


def publish_summary(root: Path) -> dict:
    """Publish supported bindings only; preserve raw source separately from eligibility."""
    root = Path(root)
    manifest_path = root / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("family_construction_stage") != "solutions":
        raise ValueError(
            "phase capability summary requires a solutions-stage RoboDojo release"
        )
    from awam.memory.layered import LayeredPlannerMemory

    LayeredPlannerMemory(root, benchmark="robodojo").verify_integrity()
    profile = analyze_release(root)
    if set(profile["tasks"]) - set(TASK_SUMMARIES):
        raise ValueError("missing authored task synthesis")
    replacements = {}
    supported = {}
    removed = {}
    unsupported = []
    for task, spec in manifest["tasks"].items():
        rows = profile["tasks"][task]["evidence"]
        allowed = {_key(r["action"]) for r in rows if r["tier"] != "limited"}
        all_actions = {_key(r["action"]) for r in rows}
        supported[task] = allowed
        removed[task] = len(all_actions - allowed)
        p = root / spec["task_family"]
        before = p.read_text()
        after = render_family_summary(before, profile["tasks"][task], task)
        if (
            before.split("## Task definition", 1)[1].split("## Task roles", 1)[0]
            != after.split("## Task definition", 1)[1].split("## Task roles", 1)[0]
        ):
            raise ValueError("task definition changed during capability synthesis")
        if before != after:
            replacements[spec["task_family"]] = after
        spec["runtime_available"] = bool(allowed)
        if not allowed:
            unsupported.append(task)
    for runtime_name, source_name, video in [
        (
            "lineage/expert_task_records.jsonl",
            "lineage/expert_capability_source_records.jsonl",
            False,
        ),
        (
            "lineage/open_video_records.jsonl",
            "lineage/open_capability_source_records.jsonl",
            True,
        ),
    ]:
        source = root / source_name
        raw = (
            source.read_text() if source.exists() else (root / runtime_name).read_text()
        )
        replacements[source_name] = raw
        filtered = []
        for line in raw.splitlines():
            if not line:
                continue
            episode = json.loads(line)
            task = episode["task"]
            for record in episode.get("records", []):
                action = _action(record)
                if action and _key(action) not in supported[task]:
                    record["executable_capability"] = False
                    record["capability_support_status"] = (
                        "UNSUPPORTED_INSUFFICIENT_EXPERT_EPISODES"
                    )
                    if video:
                        record["demonstrated_action"] = None
            filtered.append(episode)
        replacements[runtime_name] = "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in filtered
        )
    # Source-route sidecars must not retain an executable flag for removed rows.
    for task, spec in manifest["tasks"].items():
        rel = spec.get("runtime_binding")
        if not rel:
            continue
        route = json.loads((root / rel).read_text())
        dropped = False
        for record in route.get("records", []):
            action = _action(record)
            if action and _key(action) not in supported[task]:
                record["executable_capability"] = False
                record["capability_support_status"] = (
                    "UNSUPPORTED_INSUFFICIENT_EXPERT_EPISODES"
                )
                dropped = True
        if profile["tasks"][task]["source_kind"] == "video_prior":
            for record in route.get("records", []):
                action = _action(record)
                if (
                    action
                    and _key(action) in supported[task]
                    and record.get("capability_support_status")
                    == "UNSUPPORTED_INSUFFICIENT_EXPERT_EPISODES"
                ):
                    record["executable_capability"] = True
                    record.pop("capability_support_status", None)
            route["runtime_route_complete"] = route.get("source_route_complete", False)
            replacements[rel] = json.dumps(route, ensure_ascii=False, indent=2) + "\n"
        elif dropped:
            route["runtime_route_complete"] = False
            replacements[rel] = json.dumps(route, ensure_ascii=False, indent=2) + "\n"
    rel = "lineage/capability_coverage.json"
    replacements[rel] = json.dumps(profile, ensure_ascii=False, indent=2) + "\n"
    hashes = {
        p: hashlib.sha256(text.encode()).hexdigest() for p, text in replacements.items()
    }
    for p, text in replacements.items():
        (root / p).write_text(text)

    def refresh(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in hashes and isinstance(item, str) and len(item) == 64:
                    value[key] = hashes[key]
                else:
                    refresh(item)
        elif isinstance(value, list):
            for item in value:
                refresh(item)

    refresh(manifest)
    for rel in [
        "lineage/capability_coverage.json",
        "lineage/expert_capability_source_records.jsonl",
        "lineage/open_capability_source_records.jsonl",
    ]:
        manifest["artifacts_sha256"][rel] = hashes[rel]
        manifest.setdefault("memory_artifacts", {}).setdefault("files", {})[rel] = (
            hashes[rel]
        )
    manifest["task_family_memory"][
        "capability_summary"
    ] = "phase_conditioned_supported_bindings_only"
    manifest["coverage"]["unsupported_tasks"] = unsupported
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    LayeredPlannerMemory(root, benchmark="robodojo").verify_integrity()
    return dict(
        tasks=len(profile["tasks"]),
        changed_families=sum(p.startswith("task-family/") for p in replacements),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        supported_compositions=sum(map(len, supported.values())),
        removed_compositions=sum(removed.values()),
        unsupported_tasks=unsupported,
        runtime_catalog_unchanged=False,
        model_effectiveness="NOT_EVALUATED",
    )
