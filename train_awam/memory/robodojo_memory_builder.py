"""Build train-only RoboDojo task solutions in the native RPent Memory format."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from train_awam.memory.robodojo_task_semantics import TASK_ROLES
from train_awam.memory.robodojo_task_semantics import TASK_STRATEGIES, TASK_COORDINATION_GUIDANCE, TASK_OBJECT_ORDER_PREFERENCES
from train_awam.memory.robodojo_task_semantics import TASK_GOALS
from train_awam.memory.robodojo_task_semantics import summarize_training_routes

from awam.contracts.robodojo import composition, load_released_conditions
from awam.contracts.common import project_path
from awam.memory.bindings import DEFAULT_ROBODOJO_MEMORY
from awam.planner.primitives import PrimitiveConditionRegistry, source_primitive_action, action_lane_models, lane_modifier_fields
from awam.contracts.common import file_sha256 as _sha

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "data/datasets/robodojo_primitive_9"
DEFAULT_GOALS = Path(__file__).with_name("robodojo_task_goals.json")


def _label(path: Path) -> str:
    return project_path(path)


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _checked(root: Path, relative: str, manifest: dict) -> Path:
    path = (root / relative).resolve()
    expected = manifest.get("artifacts_sha256", {}).get(relative)
    if (not path.is_relative_to(root.resolve()) or not path.is_file()
            or not expected or _sha(path) != expected):
        raise ValueError(f"RoboDojo Memory source hash/path mismatch: {relative}")
    return path


GLOBAL_SOURCE = DEFAULT_ROBODOJO_MEMORY / "global"
GLOBAL_KINDS = ("primitive", "strategy", "failure")


# Task-level dependencies supported by the training routes; no evaluation
# frames, current-scene identities or mandatory call counts enter these priors.


def _globals(source: Path) -> dict[str, str]:
    """Read bodies for ontology validation; preserve full authored files on build."""
    result = {}
    for kind in GLOBAL_KINDS:
        text = (source / f"{kind}.md").read_text()
        parts = text.split("---", 2)
        if len(parts) != 3 or parts[0].strip():
            raise ValueError(f"Global Memory missing frontmatter: {kind}")
        metadata = yaml.safe_load(parts[1])
        if metadata.get("scope") != "global" or metadata.get("kind") != kind:
            raise ValueError(f"Global Memory metadata mismatch: {kind}")
        result[kind] = parts[2].strip()
    return result


def public_record(value):
    """Keep annotation flags at the source boundary, not in published priors."""
    if isinstance(value, list):
        return [public_record(item) for item in value]
    if isinstance(value, dict):
        if value.get('status') == 'SLOT_POLICY_REJECTED':
            # Rejected source fragments may lack a mandatory object. Retain
            # their raw provenance, never project them into executable calls.
            return {('rejected_source_lanes' if key == 'normalized_lanes' else key):
                    (item if key == 'normalized_lanes' else public_record(item))
                    for key, item in value.items()}
        return {key: (source_primitive_action(**item) if key == "normalized_lanes"
                      else public_record(item))
                for key,item in value.items() if key not in {"collaborate", "precise", "contents", "press_goal"}}
    return value


def _task_capability_issue(task: str, action: dict) -> str | None:
    """Reject goal-contradicting source bindings without rewriting annotations."""
    if task != 'fasten_screws':
        return None
    for side in ('left', 'right', 'dual_arm'):
        lane = action.get(side, {})
        if lane.get('primitive') not in {'Twist', 'Place', 'place_precise'}:
            continue
        target = re.fullmatch(r'the (\w+) nut', lane.get('object', ''))
        reference = re.fullmatch(r'(?:onto )?the (\w+) screw', lane.get('reference', ''))
        if target and reference and target[1] != reference[1]:
            return 'TASK_GOAL_CONFLICT: fastening requires same-color nut and screw'
    return None


def _action(row: dict) -> dict:
    return {"action": "execute_primitive", **source_primitive_action(
        row["normalized_lanes"].get("left"), row["normalized_lanes"].get("right"))}


def _representative_route(task: str, routes: list[dict]) -> dict:
    """Select one reproducible example without ranking scene applicability."""
    complete = [route for route in routes if not route.get("excluded_compositions")]
    executable_routes = [route for route in complete
                         if all(row["executable_capability"] for row in route["records"])]
    return min(executable_routes or complete or routes,
               key=lambda route: route["source_episode"])


def _validate_scoring(task: str, goal: dict) -> None:
    scoring = goal.get("scoring") or {}
    rows = scoring.get("rubric")
    if goal.get("scoring_documented") is not True:
        if (scoring.get("documentation_status") != "NOT_DOCUMENTED" or
                scoring.get("full_score") is not None or rows != []):
            raise ValueError(f"undocumented official scoring must remain unknown: {task}")
        return
    if (scoring.get("documentation_status") != "DOCUMENTED" or
            scoring.get("full_score") != 100 or not isinstance(rows, list) or not rows):
        raise ValueError(f"official scoring rubric is missing: {task}")
    values = []
    for row in rows:
        if (type(row.get("score")) is not int or not 0 <= row["score"] <= 100 or
                not isinstance(row.get("condition"), str) or not row["condition"].strip()):
            raise ValueError(f"invalid official score row: {task}")
        values.append(row["score"])
    if values != sorted(set(values)) or values[0] != 0 or values[-1] != 100:
        raise ValueError(f"official scoring requires unique ordered zero/full-score rows: {task}")


# Reviewed train-only scene conditions; no evaluation layouts or GT endpoints.
FAMILY_LAYOUT_REVIEWS = {'fasten_screws': {'evidence': [{'frame': 0,
                                 'image_sha256': 'b8c5b8755510beaa149e458a41d243a450539d397872ea39cb408e082482d539',
                                 'source': 'data/datasets/robodojo_source/data/RoboDojo/fasten_screws/arx_x5/data/episode_0000000.hdf5',
                                 'source_episode': 0,
                                 'source_sha256': '722b9e958d0dac7b80d486d47651a361586da0d53d3980f36ca06304f933bcad',
                                 'split': 'train',
                                 'task': 'fasten_screws'},
                                {'frame': 0,
                                 'image_sha256': 'd84412e84596a5f1004affd3405922f54680c46e6e90b65b647ecbde612fa2cb',
                                 'source': 'data/datasets/robodojo_source/data/RoboDojo/fasten_screws/arx_x5/data/episode_0000009.hdf5',
                                 'source_episode': 9,
                                 'source_sha256': '48596bd1f0414ba39e85bf7f176a2448e9cd0c8e5d46bd8258fe1de4cff1a8ad',
                                 'split': 'train',
                                 'task': 'fasten_screws'}],
                   'guidance': 'Ground each nut and its same-color screw separately; color '
                               'matching is the task constraint, while staging and arm assignment '
                               'depend on their locations:\n'
                               '\n'
                               '- Same-side pair: the training episode 9 blue pair is acquired, '
                               'placed onto the matching screw and twisted by the left arm without '
                               'table staging.\n'
                               '- Opposite-side pair: the training episode 0 blue nut starts on '
                               'the right and its screw on the left; the right arm stages the nut, '
                               'the left reacquires it, then precisely places and twists it on the '
                               'matching screw.\n'
                               '\n'
                               'Use a supported direct route when its target pair is accessible to '
                               'the demonstrated arm. Use the reviewed staging/reacquisition '
                               'alternative when control must move to the destination-side arm; '
                               'proximity alone does not transfer ownership. Do not impose staging '
                               'solely because the generic backbone includes it, or reverse the '
                               'nut/screw roles from task prose.'},
 'fill_egg_holder': {'evidence': [{'frame': 0,
                                   'image_sha256': '1bcb55e099f9ceb20c894b88c11f56b6f1043fef62165cca8c789e1c6664108d',
                                   'source': 'data/datasets/robodojo_source/data/RoboDojo/fill_egg_holder/arx_x5/data/episode_0000000.hdf5',
                                   'source_episode': 0,
                                   'source_sha256': '5e2dfafb16897fe83f9c975684b706acbe20b72460d2d99fc5681971a57c25d5',
                                   'split': 'train',
                                   'task': 'fill_egg_holder'},
                                  {'frame': 0,
                                   'image_sha256': '5c3338d46bc5b3112e56521ce720b6ef2c6eb11ce757f97b74f9ed6c2d928cb7',
                                   'source': 'data/datasets/robodojo_source/data/RoboDojo/fill_egg_holder/arx_x5/data/episode_0000002.hdf5',
                                   'source_episode': 2,
                                   'source_sha256': 'ced31a80106e86dfb646287e57d425ba1d01849e4bb58e208dadc4b4298cc298',
                                   'split': 'train',
                                   'task': 'fill_egg_holder'}],
                     'guidance': 'Locate the basket relative to the labeled robot arms and ground '
                                 'the holder separately. Training layouts support both '
                                 'side-specific solutions:\n'
                                 '\n'
                                 '- Basket on the right: acquire and precisely place eggs using '
                                 'the right-arm route (training episode 0).\n'
                                 '- Basket on the left: acquire and precisely place eggs using the '
                                 'left-arm route (training episode 2).\n'
                                 '\n'
                                 'Choose from the current basket/holder geometry, not the '
                                 "reference episode's arm. Retain the required number of distinct "
                                 'eggs and close the holder using an applicable reviewed action '
                                 'after filling. These are scene-conditioned alternatives, not '
                                 'fixed repetition counts.'},
 'insert_tubes': {'evidence': [{'frame': 0,
                                'image_sha256': '74664ba82fcb4ad9cdafb2794fc51af753bed4f6754a5acdcf5bc56d5a336f7e',
                                'source': 'data/datasets/robodojo_source/data/RoboDojo/insert_tubes/arx_x5/data/episode_0000000.hdf5',
                                'source_episode': 0,
                                'source_sha256': 'ce079f7ef7ecb63fdaabc6d24eacab3e4898f59321a692145901c6709c740bbe',
                                'split': 'train',
                                'task': 'insert_tubes'},
                               {'frame': 0,
                                'image_sha256': 'ba493048ca61f452f8bec3c17050018cf3b010cb56d60939e0834335be836550',
                                'source': 'data/datasets/robodojo_source/data/RoboDojo/insert_tubes/arx_x5/data/episode_0000001.hdf5',
                                'source_episode': 1,
                                'source_sha256': '717b0dc613aa88b582de8b1dbdff1e9628c09949b7652131ead16b115445f508',
                                'split': 'train',
                                'task': 'insert_tubes'}],
                  'guidance': 'Ground the rack and the remaining tube instances before selecting '
                              'the acquisition side. Two reviewed layouts illustrate different '
                              'starting assignments:\n'
                              '\n'
                              '- Two tubes on the left, one on the right: the reviewed route '
                              'starts on the left, inserts/places that tube, then handles '
                              'remaining tubes with their applicable same-side arms (training '
                              'episode 0).\n'
                              '- Two tubes on the right, one on the left: the reviewed route '
                              'starts on the right (training episode 1).\n'
                              '\n'
                              'The task requires all tubes in the rack, not a universal left-first '
                              'order. Select a complete reviewed Grasp/place_precise route for a '
                              'currently grounded tube and opening. Do not select an initial-side '
                              'example when its tube instance is absent from that side.'},
 'make_toast': {'evidence': [{'frame': 0,
                              'image_sha256': '8dbd8bcc8f349f9af6476245551107ae5b2e3ac9df64169bd63ed3cb82b94b14',
                              'source': 'data/datasets/robodojo_source/data/RoboDojo/make_toast/arx_x5/data/episode_0000001.hdf5',
                              'source_episode': 1,
                              'source_sha256': 'e425be10468dbffac49ada884fc8fb0b14227c88dda5c84f70f417a933cdaa91',
                              'split': 'train',
                              'task': 'make_toast'},
                             {'frame': 0,
                              'image_sha256': '2e0c00497f9f948b25dae09a1299a302a29327a82422514c93f1014e91fa60a1',
                              'source': 'data/datasets/robodojo_source/data/RoboDojo/make_toast/arx_x5/data/episode_0000002.hdf5',
                              'source_episode': 2,
                              'source_sha256': '9ca2710f627af129fcd0976862edb73072ac4a433d158035a0cba36cf527a70a',
                              'split': 'train',
                              'task': 'make_toast'}],
                'guidance': 'Locate bread and toaster independently; the toaster-side arm is the '
                            'receiving placement arm in these reviewed cross-workspace solutions:\n'
                            '\n'
                            '- Bread on the left and toaster on the right: left acquisition, '
                            'left-to-right Handover, right precise placement into the toaster '
                            '(training episode 1).\n'
                            '- Bread on the right and toaster on the left: right acquisition, '
                            'right-to-left Handover, left precise placement into the toaster '
                            '(training episode 2).\n'
                            '\n'
                            'Select the direction from current source/destination locations and '
                            'available arms, preserving the same slice through transfer. The lever '
                            'operation belongs to the toaster-side reviewed route. The first '
                            'example does not establish a left-arm acquisition for every layout.'},
 'pack_objects_into_box': {'evidence': [{'frame': 0,
                                         'image_sha256': '639d07b0d7fc3683dcddada509ea712446165e0916539713e6491aae46478453',
                                         'source': 'data/datasets/robodojo_source/data/RoboDojo/pack_objects_into_box/arx_x5/data/episode_0000000.hdf5',
                                         'source_episode': 0,
                                         'source_sha256': '035cba9725fd279e0a62b50ae80ddc92c6fdd0258ba6ab1820652469dd2acc58',
                                         'split': 'train',
                                         'task': 'pack_objects_into_box'},
                                        {'frame': 0,
                                         'image_sha256': 'ef41d6a014ee5cd9c984dd4da9f55e615a999011507c919c4ff6848d09c2d0f1',
                                         'source': 'data/datasets/robodojo_source/data/RoboDojo/pack_objects_into_box/arx_x5/data/episode_0000008.hdf5',
                                         'source_episode': 8,
                                         'source_sha256': '921e3e113b3a5d98076512039c2267dd3fc0324e56c05e4a7748e0a09d4c30b0',
                                         'split': 'train',
                                         'task': 'pack_objects_into_box'}],
                           'guidance': 'Locate the intended box workspace and determine whether '
                                       'loose objects occupy it before choosing preparation:\n'
                                       '\n'
                                       '- In training episode 0 the central area contains loose '
                                       'objects; the route clears selected objects to the table '
                                       'edge before relocating the box and packing.\n'
                                       '- In training episode 8 the central area is open; the '
                                       'route positions the box without first clearing those '
                                       'objects, then packs them.\n'
                                       '\n'
                                       'Treat these as observed preparation alternatives, not a '
                                       'claim that every object inside a geometric zone must be '
                                       'moved. Clear only the objects that obstruct the currently '
                                       'selected supported box-positioning/packing route, preserve '
                                       'their identities for later packing, and retain the '
                                       'required front-facing-left orientation. A box that is '
                                       'still being positioned is not automatically ready to '
                                       'receive the held object.'}}


def capability_prose(routes: list[dict]) -> str:
    """Group only calls with identical arm, Primitive, reference and parameters.

    Objects can share a clause only when every other argument is identical.
    Complete independent pairs and shared actions retain their source bindings.
    """
    singles = defaultdict(set)
    pairs = set()
    shared = set()

    def binding(lane):
        details = []
        if lane.get('reference'):
            details.append('reference ' + json.dumps(lane['reference'], ensure_ascii=False))
        details.extend(key + '=' + json.dumps(value, ensure_ascii=False)
                       for key, value in sorted(lane_modifier_fields(lane).items()))
        return ' (' + '; '.join(details) + ')' if details else ''

    def description(lane):
        if lane['primitive'] in {'Reset', 'Recover', 'Observe'}:
            return lane['primitive']
        return lane['primitive'] + ' ' + json.dumps(lane['object'], ensure_ascii=False) + binding(lane)

    for route in routes:
        for row in route['records']:
            if not row.get('executable_capability', True):
                continue
            action = row.get('demonstrated_action') or _action(row)
            if action.get('dual_arm'):
                shared.add(description(action['dual_arm']))
                continue
            if action.get('left') and action.get('right'):
                pairs.add('left ' + description(action['left']) + ' with right ' + description(action['right']))
                continue
            for side in ('left', 'right'):
                if not action.get(side):
                    continue
                lane = action[side]
                key = (side, lane['primitive'], lane.get('reference'),
                       json.dumps(lane_modifier_fields(lane), sort_keys=True, ensure_ascii=False))
                singles[key].add(lane['object'])
    lines = []
    for side in ('left', 'right'):
        clauses = []
        for key, objects in sorted(singles.items(), key=lambda item: str(item[0])):
            arm, primitive, reference, params = key
            if arm != side:
                continue
            lane = {'reference': reference, 'parameters': json.loads(params)}
            clauses.append(primitive + ' ' + ', '.join(json.dumps(obj, ensure_ascii=False)
                                                       for obj in sorted(objects)) + binding(lane))
        if clauses:
            lines.append(side.capitalize() + ' arm alone supports ' + '; '.join(clauses) + '.')
    if shared:
        lines.append('Both arms jointly support ' + '; '.join(sorted(shared)) + '; these use one dual_arm entry.')
    if pairs:
        lines.append('Independent left/right entries in one complete call support ' + '; '.join(sorted(pairs)) + '.')
    lines.append('Each call keeps primitive, object, reference and operation-specific fields at one level; there is no parameters wrapper. A lane appearing only inside a two-arm call is not a standalone capability; submit the left and right entries together for their different objects. Shared operations on one object are listed separately as dual_arm capabilities. Single-arm calls are listed separately above. These are capability groupings, not a required execution order or current scene state.')
    return '\n\n'.join(lines)


# Reviewed natural-language synthesis of source Skill goals, not an action catalog.




def compact_family_sections(text: str) -> str:
    """Remove duplicate presentation while retaining task contracts and capabilities."""
    text = re.sub(r"^### Canonical roles\n.*?(?=^### )", "", text,
                  flags=re.MULTILINE | re.DOTALL)
    text = re.sub(r"^\*\*Subgoals\*\*\n.*?(?=^\*\*Historical solution\*\*)", "", text,
                  flags=re.MULTILINE | re.DOTALL)
    text = re.sub(r"^Each call keeps primitive, object, reference.*?(?:\n|$)", "", text,
                  flags=re.MULTILINE)
    return text.rstrip() + "\n"


def compact_task_definition(text: str) -> str:
    """Replace score tables and repeated prose with reviewed task completion conditions."""
    from train_awam.memory.robodojo_task_semantics import TASK_GOALS
    metadata = yaml.safe_load(text.split('---', 2)[1])
    task = metadata.get('task_id')
    if task not in TASK_GOALS or '## Task definition\n' not in text:
        return text
    goal = TASK_GOALS[task]
    body = '## Task definition\n\n' + goal['instruction'] + '\n\n### Completion conditions\n\n' + goal['completion'] + '\n'
    if goal['clarifications']:
        body += '\n' + '\n\n'.join(goal['clarifications']) + '\n'
    text = re.sub(r'^> \*\*Task focus:\*\*.*\n+', '', text, flags=re.MULTILINE)
    return re.sub(r'## Task definition\n.*?(?=## Task roles\n|## Strategy\n)', lambda _: body + '\n', text, count=1, flags=re.DOTALL)


def normalize_family_structure(text: str) -> str:
    """Separate immutable task goals, conditional experience and callable bindings.

    This is a presentation normalization: exact bindings remain unchanged;
    score tables are replaced by reviewed completion conditions. It does not infer new task rules from observed action frequency.
    """
    if "## Strategy\n" not in text:
        return text
    text = compact_task_definition(text)
    metadata = yaml.safe_load(text.split('---', 2)[1])
    instruction = str(metadata.get('task_language', '')).strip()
    start = text.index("## Strategy\n")
    end = text.index("## Capabilities\n", start)
    section = text[start + len("## Strategy\n"):end].strip()
    section = re.sub(r"(?m)(?<=\S)[ \t]+(?=### )", "\n\n", section)
    if "### Task requirements\n" not in section and "### Conditional route experience\n" not in section:
        section = "### Conditional route experience\n\n" + section
    section = re.sub(r"### Task requirements\n\n(.*?)(?=\n### |\Z)",
                     lambda m: "" if " ".join(m[1].split()) == " ".join(instruction.split()) else m[0],
                     section, flags=re.DOTALL)
    if "### Conditional route experience\n" not in section:
        section = section.replace("### Task recovery\n", "### Conditional route experience\n\n#### Task recovery\n", 1)
    section = section.lstrip()
    # Target-selection preference precedes arm/Primitive realization; idempotent on publication.
    if '### Object order preference\n' not in section:
        task = metadata.get('task_id')
        if task in TASK_OBJECT_ORDER_PREFERENCES:
            section = section.replace('### Conditional route experience\n',
                '### Object order preference\n\n' + TASK_OBJECT_ORDER_PREFERENCES[task]
                + '\n\n### Conditional route experience\n', 1)
    section = section.replace("Judge Grasp at both cup-contact interfaces; uncertain contact follows Global Strategy continuation and provisional advancement.", "Use Primitive evidence and Global Strategy for acquisition judgment and continuation.")
    # Remove legacy controller advice duplicated outside Global Strategy.
    section = section.replace(" Final task completion also requires returning both arms home after the task relations are established and held objects are safely released.", "")
    section = section.replace("uncertain contact continues the same acquisition.", "uncertain contact follows Global Strategy continuation and provisional advancement.")
    section = section.replace("uncertain transfer continues Handover.", "uncertain transfer follows Global Strategy continuation and provisional advancement.")
    section = section.replace("an uncertain current operation continues with that same letter.", "an uncertain current operation follows Global Strategy while preserving that letter's identity.")
    capabilities = text[end:]
    if metadata.get("task_id") == "fill_pen_holder":
        capabilities = capabilities.replace('Place "the pen holder" (reference "into the pen holder"); ', "")
    return text[:start] + "## Strategy\n\n" + section + "\n\n" + capabilities


def finalize_family_sections(text: str) -> str:
    """Publish semantic roles and capabilities without a historical action script."""
    text = compact_family_sections(text)
    task = yaml.safe_load(text.split("---", 2)[1])["task_id"]
    if task not in TASK_ROLES:
        raise ValueError(f"missing reviewed task roles: {task}")
    text = re.sub(r"^### Reference solution backbone\n.*?(?=^### Supported Primitive compositions)",
                  "", text, flags=re.MULTILINE | re.DOTALL)
    if "**Historical solution**" in text or "**Intent:**" in text:
        raise ValueError(f"historical script remains in Family: {task}")
    text = re.sub(r"^## Task roles\n.*?(?=^## Strategy)", "", text,
                  flags=re.MULTILINE | re.DOTALL)
    text = text.replace("## Strategy\n", "## Task roles\n\n" + TASK_ROLES[task] + "\n\n## Strategy\n", 1)
    text = text.replace("## Reference solution\n", "## Capabilities\n", 1)
    metadata_text, body = text.split('---', 2)[1:]
    metadata = yaml.safe_load(metadata_text)
    metadata.pop('evidence', None)
    metadata.pop('provenance', None)
    if task == 'organize_table':
        # Current native task implementation and all reviewed v4 routes agree.
        # The longer website description remains in private source-goal lineage.
        from awam.contracts.robodojo import CANONICAL_TASK_INSTRUCTIONS
        instruction = CANONICAL_TASK_INSTRUCTIONS[task]
        metadata['task_language'] = instruction
        body = re.sub(r'(^### Instruction\n\n).*?(?=^### Description)',
                      lambda match: match[1] + instruction + '\n\n', body,
                      flags=re.MULTILINE | re.DOTALL)
        description = "Establish all four item-destination relations: alarm clock on the drawer, figurine on its stand, mouse on its pad, and keyboard in its frame."
        body = re.sub(r'(^### Description\n\n).*?(?=^### Scoring)',
                      lambda match: match[1] + description + '\n\n', body,
                      flags=re.MULTILINE | re.DOTALL)
        body = re.sub(r'^(?:Task clarification|Source discrepancy):.*\n*', '', body, flags=re.MULTILINE)

    if task == 'arrange_largest_number':
        body = body.replace('place the four numbers on the pad',
                            'place all digits present in the current layout on their pads')

    if task == 'press_by_number':
        # Native run_reward requires two group confirmations, not early termination.
        description = "Read the two cards. Complete the left red-button count and confirm with blue, then complete the middle red-button count and confirm with blue again. Each counted cycle includes press and release."
        body = re.sub(r'(^### Description\n\n).*?(?=^### Scoring)',
                      lambda match: match[1] + description + '\n\n', body,
                      flags=re.MULTILINE | re.DOTALL)
        body = re.sub(r'^(?:Task clarification|Source discrepancy):.*\n*', '', body, flags=re.MULTILINE)

    body = re.sub(r'^Source:.*\n+', '', body, flags=re.MULTILINE)
    body = re.sub(r'^All \d+ (?:training|released dataset) episodes contribute;.*?\n+', '', body, flags=re.MULTILINE)
    body = re.sub(r'^One user-annotated official demonstration video contributes\..*?\n+', '', body, flags=re.MULTILINE)
    body = re.sub(r'^\*\*Estimated transferable WAM capabilities\*\*.*?(?=^\*\*Annotated video example\*\*)', '', body, flags=re.MULTILINE | re.DOTALL)
    body = re.sub(r'^\*\*Annotated video example\*\*\n+The following calls illustrate this video, not the full estimated WAM capability range\.\n+', '', body, flags=re.MULTILINE)
    body = body.replace('Source discrepancy:', 'Task clarification:')
    return normalize_family_structure('---\n' + yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True) + '---' + body)


def _task_family(task: str, goal: dict, task_language: str, routes: list[dict]) -> str:
    """Render current roles, task strategy and capabilities directly.

    Historical scripts and superseded policy prose remain private lineage;
    do not construct those sections only to discard them again.
    """
    metadata = yaml.safe_dump({"id": f"task-family_robodojo_prior_t{task}",
        "scope": "task-family", "suite": "robodojo", "regime": "prior",
        "task_id": task, "task_language": task_language, "confidence": "probable"},
        sort_keys=False, allow_unicode=True)
    summary = ""
    if any(route.get("excluded_compositions") for route in routes):
        summary += "Compositions excluded by slot policy or minimum valid action length are absent from roles and capabilities. Source routes with such gaps are incomplete; do not infer the omitted operations.\n\n"
    if not any(row["executable_capability"] for route in routes for row in route["records"]):
        summary += "This task has no eligible published conditions in this release. The demonstrations below do not provide executable runtime capability.\n\n"
    if any(route.get("skill_slot_issues") for route in routes):
        summary += "Some Skill annotations have slot-review issues, retained in private provenance; they do not add Primitive capabilities.\n\n"
    summary += "### Supported Primitive compositions\n\n" + capability_prose(routes) + "\n"
    body = "# Task family memory\n\n## Task definition\n\n"
    body += "Source: [official task documentation](" + goal["url"] + ").\n\n"
    body += "### Instruction\n\n" + (goal.get("official_instruction") or "Not published in the official task page.") + "\n\n"
    body += "### Description\n\n" + (goal.get("official_description") or "Not published in the official task page.") + "\n\n"
    body += "### Scoring\n\n"
    rubric = goal.get("official_scoring_rows", [])
    if rubric:
        body += "| Score | Condition |\n| --- | --- |\n"
        for row in rubric:
            body += "| " + str(row["score"]) + " | " + row["condition"].replace("|", "\\|") + " |\n"
    else:
        body += "No scoring rubric is published in the official task page.\n"
    if goal.get("source_discrepancy"):
        body += "\nSource discrepancy: " + goal["source_discrepancy"] + "\n"
    if task not in TASK_STRATEGIES:
        raise ValueError(f"missing reviewed task strategy: {task}")
    strategy = [TASK_STRATEGIES[task]]
    body += "\n## Strategy\n\n" + "\n\n".join(strategy)
    if task not in TASK_COORDINATION_GUIDANCE:
        raise ValueError(f"missing reviewed task coordination: {task}")
    body += "\n\n### Arm coordination\n\n" + TASK_COORDINATION_GUIDANCE[task]
    body += "\n\n## Reference solution\n\n" + summary + "\n"
    return finalize_family_sections("---\n" + metadata + "---\n\n" + body)


def build(*, dataset: Path = DEFAULT_DATASET, goals: Path = DEFAULT_GOALS,
          output: Path = DEFAULT_ROBODOJO_MEMORY, global_source: Path | None = None,
          open_annotations: Path | None = None, open_goals: Path | None = None) -> dict:
    """Build current solutions from train sources, independent of directory naming."""
    dataset, goals, output = Path(dataset).resolve(), Path(goals).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite: {output}")
    guidance = Path(global_source).resolve() if global_source else GLOBAL_SOURCE
    global_bodies = _globals(guidance)
    global_source_hashes = {_label(guidance / f"{kind}.md"): _sha(guidance / f"{kind}.md")
                            for kind in GLOBAL_KINDS}
    manifest = _json(dataset / "dataset_manifest.json")
    if manifest.get("schema") != "robodojo-primitive-release/v1" or manifest.get("status") != "PASS":
        raise ValueError("RoboDojo Memory requires a passed released Primitive dataset")
    if manifest.get("publication_status") != "PUBLISHED_DATA":
        raise ValueError("RoboDojo Memory source is not published")
    source_names = ["episodes.jsonl", "compositions.jsonl", "source_audit.jsonl",
                    "annotation_rules.md", "instruction_templates.md", "ontology_contract.json",
                    "train_index.jsonl"]
    source_names += [name for name in ("slot_whitelist.md", "slot_whitelist.json",
                                     "slot_validation.json", "parameter_conversion.json")
                     if name in manifest["artifacts_sha256"]]
    for relative in source_names:
        _checked(dataset, relative, manifest)
    ontology = _json(dataset / "ontology_contract.json")
    definitions = set(re.findall(r"^## ([A-Za-z_]+)$", global_bodies["primitive"], re.MULTILINE)) - {"Coordination"}
    if definitions != set(ontology["primitives"]) | {"place_precise"}:
        raise ValueError("Global Primitive definitions disagree with the released RoboDojo ontology")
    episodes = _rows(dataset / "episodes.jsonl")
    inventory = {(row["task"], row["episode"]): row for row in episodes}
    if len(inventory) != len(episodes) or len(episodes) != manifest["episodes"]:
        raise ValueError("RoboDojo Memory episode inventory mismatch")
    task_names = {row["task"] for row in episodes}
    if len(task_names) != manifest["tasks"]:
        raise ValueError("RoboDojo Memory task inventory mismatch")
    official = _json(goals)
    if official.get("schema") != "awam-robodojo-official-task-goals/v1" or set(official["tasks"]) != task_names:
        raise ValueError("official task goals do not cover the released RoboDojo scope")
    for task, goal in official["tasks"].items():
        _validate_scoring(task, goal)
    annotations = {}
    for relative in manifest["artifacts_sha256"]:
        if relative.startswith("annotations/"):
            value = _json(_checked(dataset, relative, manifest))
            key = value["task"], value["episode"]
            if key in annotations:
                raise ValueError(f"duplicate released RoboDojo annotation: {key}")
            annotations[key] = (relative, value)
    if set(annotations) != set(inventory):
        raise ValueError("released annotation and episode identities disagree")
    audit = {(row["task"], row["episode"]): row for row in _rows(dataset / "source_audit.jsonl")}
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list, {key: [] for key in inventory})
    rejected: dict[tuple[str, int], list[dict]] = defaultdict(list)
    excluded = Counter()
    slot_rejections = Counter()
    length_rejections = Counter()
    for row in _rows(dataset / "compositions.jsonl"):
        key = row["task"], row["episode"]
        if key not in inventory or inventory[key]["split"] != row["split"]:
            raise ValueError("composition split disagrees with released episode inventory")
        relative, annotation = annotations[key]
        if row["annotation_sha256"] != manifest["artifacts_sha256"][relative]:
            raise ValueError("composition is not bound to its released annotation")
        if row["status"] == "SLOT_POLICY_REJECTED":
            if ("slot_validation.json" not in source_names or row["instruction"] is not None
                    or not row.get("slot_issues")):
                raise ValueError("rejected composition lacks bound slot-policy evidence")
            rejected[key].append(row)
            slot_rejections[row["status"]] += 1
            continue
        rendered, normalized, mode = composition(**row["normalized_lanes"])
        if rendered != row["instruction"] or normalized != row["normalized_lanes"] or mode != row["mode"]:
            raise ValueError("released composition does not match its instruction contract")
        if row["status"] == "BELOW_MIN_VALID_STEPS":
            start, end = row["interval"]
            if not rendered or not 0 < end - start < manifest["action_contract"]["min_valid_steps"]:
                raise ValueError("short composition lacks minimum-length exclusion evidence")
            rejected[key].append(row)
            length_rejections[row["status"]] += 1
            continue
        if row["status"] == "INCLUDED":
            grouped[key].append(row)
    training_keys = {key for key, row in inventory.items() if row["split"] == "train"}
    if not training_keys <= set(grouped):
        raise ValueError("RoboDojo Memory is missing a released episode route")
    for name in ("global", "task-family", "task-specific", "binding", "lineage"):
        (output / name).mkdir(parents=True, exist_ok=True)
    def write(relative: str, value: Any) -> None:
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(value, str):
            value = public_record(value)
        path.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    for name in global_bodies:
        # Preserve metadata and prose byte-for-byte; canonical Global is user-owned.
        (output / f"global/{name}.md").write_bytes((guidance / f"{name}.md").read_bytes())
    released_tasks, selections, expert_records = {}, {}, []
    runtime_tasks = set()
    slot_issues = (_json(dataset / "slot_validation.json").get("issues", [])
                   if "slot_validation.json" in source_names else [])
    for task in sorted(task_names):
        conditions = load_released_conditions(dataset, task, split="train")
        if conditions:
            runtime_tasks.add(task)
        registry = PrimitiveConditionRegistry(conditions)
        supported_instructions = {condition.condition for condition in conditions}
        routes = []
        for key in sorted(key for key in training_keys if key[0] == task):
            rows = sorted(grouped[key], key=lambda row: row["card"])
            relative, annotation = annotations[key]
            source = audit[key]
            if source.get("status") != "PASS" or not source.get("instruction", "").strip():
                raise ValueError(f"training episode has no passed source task instruction: {key}")
            records = []
            for row in rows:
                action = _action(row)
                task_issue = _task_capability_issue(task, action)
                executable = row["instruction"] in supported_instructions and task_issue is None
                if action.get('left') and action.get('right') and action['left']['object'] == action['right']['object']:
                    executable = False
                if executable:
                    resolved = registry.resolve(**action_lane_models(action))
                    if resolved.instruction != row["instruction"]:
                        raise ValueError("Memory action does not resolve to its exact released instruction")
                records.append({**row, "executable_capability": executable,
                                "demonstrated_action": action,
                                **({} if executable else
                                   {"capability_gap": task_issue or "NO_ELIGIBLE_RELEASED_CONDITION"})})
            route = {"task": task, "source_episode": key[1], "split": inventory[key]["split"],
                     "instruction": source["instruction"], "source_annotation": _label(dataset / relative),
                     "source_annotation_sha256": manifest["artifacts_sha256"][relative],
                     "skills": annotation.get("skills", []),
                     "excluded_compositions": rejected[key],
                     "skill_slot_issues": [issue for issue in slot_issues
                                           if issue["task"] == task and issue["episode"] == key[1]
                                           and issue["kind"] == "Skill"],
                     "records": records, "boundary_evidence": "ANNOTATION_DERIVED_NOT_PHYSICALLY_VERIFIED"}
            routes.append(route)
        chosen = _representative_route(task, routes)
        role_names = sorted({lane["object"] for row in chosen["records"]
                             for side in ("left", "right", "dual_arm")
                             if (lane := row["demonstrated_action"].get(side))})
        reference = f"{task}_s{chosen['source_episode']}"
        family = f"task-family/task-family_robodojo_prior_t{task}.md"
        binding = f"binding/{reference}.json"
        text = _task_family(task, official["tasks"][task], chosen["instruction"], routes)
        write(family, text)
        write(binding, {**chosen, "binding_role": "private_source_route_not_live_scene_state", "benchmark": "robodojo",
                        "source_route_complete": not chosen["excluded_compositions"],
                        "runtime_route_complete": not chosen["excluded_compositions"] and all(row["executable_capability"] for row in chosen["records"]),
                        "object_registry": [
            {"instance_id": f"role_{i}", "referring_expression": role,
             "binding_authority": "semantic_training_role_only_not_simulator_actor"}
            for i, role in enumerate(role_names)]})
        released_tasks[task] = {"prior_reference": reference, "runtime_binding": binding,
                                "task_family": family, "runtime_available": bool(conditions), "default_reference": None,
                                "references": [], "expert_references": [], "rollout_references": []}
        selections[task] = {"source_split": "train", "source_episode_count": len(routes),
                            "source_composition_count": sum(len(route["records"]) for route in routes),
                            "supported_condition_count": len(conditions),
                            "runtime_available": bool(conditions),
                            "excluded_composition_count": sum(len(route["excluded_compositions"]) for route in routes),
                            "unsupported_annotation_composition_count": sum(not row["executable_capability"] for route in routes for row in route["records"]),
                            "source_episodes": [route["source_episode"] for route in routes],
                            "training_episodes": [route["source_episode"] for route in routes if route["split"] == "train"],
                            "official_goal": official["tasks"][task]}
        expert_records.extend(routes)
    write("lineage/expert_task_records.jsonl", "".join(json.dumps(public_record(row), ensure_ascii=False, separators=(",", ":")) + "\n" for row in expert_records))
    write("lineage/family_route_summaries.json", {
        "source_split": "train", "dataset_manifest_sha256": _sha(dataset / "dataset_manifest.json"),
        "tasks": {task: summarize_training_routes(task, [r for r in expert_records if r["task"] == task])
                  for task in sorted(task_names)}})
    write("lineage/official_task_goals.json", official)
    layout_reviews = {}
    for task, review in FAMILY_LAYOUT_REVIEWS.items():
        evidence = review["evidence"]
        if all((task, item["source_episode"]) in training_keys for item in evidence):
            for item in evidence:
                source = inventory[task, item["source_episode"]]
                if source["source_sha256"] != item["source_sha256"]:
                    raise ValueError("reviewed layout source changed")
            layout_reviews[task] = review
    write("lineage/family_layout_reviews.json", {"source_split": "train", "reviews": layout_reviews})
    write("lineage/source_manifest.json", {
        "dataset": _label(dataset), "source_episode_count": len(expert_records), "dataset_manifest_sha256": _sha(dataset / "dataset_manifest.json"),
        "source_split": "train", "family_evaluation_overlap": False, "bound_files": {name: manifest["artifacts_sha256"][name] for name in source_names},
        "annotation_sha256": {relative: manifest["artifacts_sha256"][relative]
                               for key, (relative, _) in annotations.items() if key in training_keys},
        "global_guidance_sources_sha256": global_source_hashes,
        "builder_source_sha256": _sha(Path(__file__)),
        "family_construction_stage": "solutions",
        "runtime_contract_sources_sha256": {
            relative: _sha(ROOT / relative) for relative in (
                "awam/contracts/robodojo.py", "awam/planner/primitives.py",
                "awam/execution/primitive_budget.py",
                "awam/planner/prompts.py", "awam/planner/toolkit.py",
                "awam/simulation/environments/robodojo.py", "awam/evaluation/robodojo.py",
                "awam/evaluation/episode.py", "awam/evaluation/offline_decision.py",
                "awam/memory/layered.py", "awam/planner/protocol.py",
                "awam/planner/models/api.py", "awam/planner/models/request_recording.py", "awam/planner/models/terminal.py",
                "awam/planner/models/history.py",
                "third_party/RPent/rpent/planner/api_loop.py")},
        "task_family_policy_owner": _label(Path(__file__).with_name("robodojo_task_semantics.py")),
        "task_family_policy_sha256": hashlib.sha256(json.dumps({"goals": TASK_GOALS, "object_order": TASK_OBJECT_ORDER_PREFERENCES, "strategy": TASK_STRATEGIES, "arm_coordination": TASK_COORDINATION_GUIDANCE}, sort_keys=True).encode()).hexdigest(),
        "official_goals_source": _label(goals), "official_goals_sha256": _sha(goals),
    })
    open_entries, open_official = {}, {}
    if open_annotations is not None:
        from train_awam.memory.video_memory_builder import add_open_families, DEFAULT_GOALS as OPEN_GOALS
        if Path(open_annotations).exists():
            open_entries, open_official = add_open_families(
                output, open_annotations, open_goals or OPEN_GOALS, write, native_routes=expert_records)
        else:
            # Preserve published video-only priors when their original labels
            # are offline; never relabel them as newly built native training data.
            previous_root = DEFAULT_ROBODOJO_MEMORY
            previous = _json(previous_root / 'release_manifest.json')
            open_entries = {task: entry for task, entry in previous['tasks'].items()
                            if previous['source_selections'][task].get('source_kind') == 'video_annotation'}
            if not open_entries:
                raise FileNotFoundError(open_annotations)
            paths = {entry['task_family'] for entry in open_entries.values()}
            paths.update(name for name in previous['artifacts_sha256'] if name.startswith('lineage/open_'))
            for name in sorted(paths):
                text = _checked(previous_root, name, previous).read_text()
                # Current controller semantics supersede this stale video-only
                # strategy even when its original annotation is offline.
                if name == open_entries.get('pick_from_conveyor_by_image', {}).get('task_family'):
                    start = text.index('## Strategy\n') + len('## Strategy\n')
                    end = text.index('\n## Capabilities', start)
                    text = text[:start] + '\n' + TASK_STRATEGIES['pick_from_conveyor_by_image'] + '\n' + text[end:]
                    text = normalize_family_structure(text)
                write(name, text)
            open_official = _json(output / 'lineage/open_task_goals.json')
            write('lineage/preserved_video_priors.json', dict(
                parent_manifest_sha256=_sha(previous_root / 'release_manifest.json'),
                tasks=sorted(open_entries), files={name: previous['artifacts_sha256'][name] for name in paths},
                status='HASH_VERIFIED_SOURCE_VIDEO_PRIORS; explicit current strategy override for pick_from_conveyor_by_image; original annotations unavailable',
                guidance_overrides={'pick_from_conveyor_by_image': 'Observe returns both arms home and opens grippers; preserve active basket support with Hold; Reset selects arms and opens selected grippers'}))
        if set(open_entries) & set(released_tasks):
            raise ValueError("Open video tasks conflict with native dataset tasks")
        released_tasks.update(open_entries)
        selections.update({task: {"source_kind": "video_annotation", "source_split": None,
            "source_episode_count": 1, "training_episodes": [], "source_episodes": [0],
            "runtime_available": False, "official_goal": open_official["tasks"][task]}
            for task in open_entries})

    write("MEMORY.md", "# RoboDojo layered Memory\n\n"
          "Read the active Task Family for this task's goal, semantic roles and applicable experience, "
          "and its exact callable capabilities. Read Global Primitive for all fifteen public RoboDojo "
          "operation definitions and local evidence, Prompt for shared observation interpretation, strategy for "
          "continuation/repair. Empty Failure placeholders are not enabled.\n\n"
          "- [Primitive definitions](global/primitive.md)\n"
          "- [Strategy](global/strategy.md)\n"
          "\n"
          "Task Specific is initially empty; reviewed rollout instances belong there. "
          "Private binding and lineage files are provenance, not Planner observations.\n")
    write("README.md", f"# RoboDojo AWAM Memory\n\n{len(task_names)} tasks, {len(expert_records)} dataset episodes, {sum(len(route['records']) for route in expert_records)} included compositions. Solutions-stage Task Family contains official Instruction, Description and Scoring, semantic Task roles, task-specific Strategy and supported operation combinations; historical action scripts stay in private lineage. DLC has no published completion criterion. Source discrepancies remain explicit. Each layer has RoboDojo-owned semantics and source provenance. Global Primitive owns all fifteen public definitions; Task Family owns task goals, routes, roles and use, not duplicate definitions. The RPent workflow and layer responsibilities follow the same construction discipline as BiCoord without reading or copying its corpus. Private binding JSON records source-route provenance, not current scene instances. Global files in this version-controlled corpus are the sole authored source and are preserved byte-for-byte during rebuild/publish. Benchmark-specific ontologies and boundaries stay distinct. Only training episodes enter Family; validation episodes are excluded; no unreviewed rollout experience is added. Source boundaries are annotation-derived; live effectiveness is NOT_RUN.\n")
    if open_entries:
        index_path = output / "MEMORY.md"
        write("MEMORY.md", index_path.read_text() +
              "\nAdditional task families:\n" +
              "".join(f"- [{task}]({entry['task_family']})\n" for task, entry in sorted(open_entries.items())))
        write("README.md", (output / "README.md").read_text() +
              f"\nAdditionally, {len(open_entries)} Open tasks have user-annotated official-video Family priors. "
              "These are eval-only documentation videos, not train-split joint trajectories; "
              "no runtime binding or backend capability is fabricated.\n")
    hashes = {str(path.relative_to(output)): _sha(path) for path in sorted(output.rglob("*")) if path.is_file()}
    globals_ = {name: digest for name, digest in hashes.items() if name.startswith("global/")}
    result = {
        "family_construction_stage": "solutions",
        "schema": "awam-rpent-layered-memory-release-v5", "benchmark": "robodojo",
        "release_id": "robodojo-memory-current", "release_version": "current",
        "status": "PUBLISHED_EXPERT_PRIOR_NOT_EFFECTIVENESS_VALIDATED", "self_contained": True,
        "tasks": released_tasks, "source_selections": selections, "artifacts_sha256": hashes,
        "memory_artifacts": {"files": globals_},
        "global_memory": {"leaves": globals_, "default_leaves": [name for name in globals_ if name != "global/failure.md" or yaml.safe_load((output / name).read_text().split("---", 2)[1]).get("status") != "reserved"],
                          "published_kinds": list(global_bodies), "allowed_kinds": list(global_bodies)},
        "task_family_memory": {"suite": "robodojo", "regime": "prior", "source_split": "train",
                               "source_episode_count": len(expert_records), "task_count": len(released_tasks),
                               "contains_expert_prior_solution": True, "contains_runtime_cursor": False,
                               "contains_task_roles": True, "contains_historical_action_script": False,
                               "contains_train_route_variation_summary": True,
                               "contains_official_completion_criteria": True,
                               "contains_detailed_scoring_rules": True,
                               "contains_supported_composition_summary": True,
                               "contains_task_conditioned_primitive_guidance": False,
                               "private_expert_records": "lineage/expert_task_records.jsonl"},
        "task_specific_memory": {"initial_cells": 0, "contains_expert_execution_route": False},
        "coverage": {"authoritative_task_count": len(task_names), "released_task_count": len(released_tasks),
                     "missing_tasks": [], "extra_tasks": [], "excluded_nontraining_episodes": len(episodes) - len(training_keys),
                     "excluded_nontraining_compositions": dict(excluded),
                     "excluded_slot_compositions": sum(slot_rejections.values()),
                     "excluded_short_compositions": sum(length_rejections.values()),
                     "excluded_compositions_by_status": dict(slot_rejections + length_rejections),
                     "runtime_supported_tasks": sorted(runtime_tasks),
                     "runtime_unavailable_tasks": sorted(task_names - runtime_tasks)},
        "official_scoring_coverage": {
            "documented_tasks": sum(goal["scoring_documented"] for goal in official["tasks"].values()),
            "undocumented_tasks": sorted(task for task, goal in official["tasks"].items() if not goal["scoring_documented"]),
            "score_rows": sum(len(goal["scoring"]["rubric"]) for goal in official["tasks"].values()),
            "source": "lineage/official_task_goals.json",
            "native_success_authority": "benchmark environment; documented full score is not a runtime success observation",
        },
        "source_release": _label(dataset), "source_release_manifest_sha256": _sha(dataset / "dataset_manifest.json"),
        "effectiveness_status": "NOT_RUN",
    }
    if open_entries:
        result["task_family_memory"].update(
            video_prior_task_count=len(open_entries), video_prior_episode_count=len(open_entries),
            source_kinds={"native_train": len(task_names), "video_annotation": len(open_entries)})
        result["coverage"].update(
            authoritative_task_count=len(task_names) + len(open_entries),
            family_only_tasks=sorted(open_entries),
            runtime_unavailable_tasks=sorted((task_names - runtime_tasks) | set(open_entries)))
        score = result["official_scoring_coverage"]
        score["documented_tasks"] += len(open_entries)
        score["score_rows"] += sum(len(g["official_scoring_rows"]) for g in open_official["tasks"].values())
        score["additional_source"] = "lineage/open_task_goals.json"
    write("release_manifest.json", result)
    return result
