"""Task Family priors from annotated Open-task videos, not executable rollouts."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from awam.contracts.common import project_path
from awam.contracts.robodojo import QUIET, REQUIRED, boolean, phrase
from awam.planner.primitives import source_primitive_action
from awam.planner.toolkit import execute_primitive_input_schema
from awam.contracts.common import file_sha256 as _sha

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANNOTATIONS = ROOT / 'data/datasets/robodojo_open_8'
DEFAULT_GOALS = Path(__file__).with_name('robodojo_open_task_goals.json')

# Goals describe the variable problem; the historical annotation supplies one example.
# Transfer estimates use existing training routes, not Open video labels as a capability ceiling.
TRANSFER = {
 'align_blocks': (('push_T', 'organize_table', 'build_tower'),
  'WAM is expected to transfer planar pushing and shared-object dual-arm control to pushing the set square and aligning the blocks without lifting. The new set-square contact geometry and sustained simultaneous contacts are unverified.'),
 'general_pickup': (('classify_objects', 'pack_objects_into_box', 'fill_pen_holder', 'swap_T'),
  'WAM is expected to grasp tabletop objects with either arm and Carry the acquired object upward. Transfer to a new object depends on grasp geometry and visibility; the demonstrated doll and right arm are examples, not the capability boundary.'),
 'solve_equation': (('arrange_largest_number', 'dlc', 'play_tic_tac_toe'),
  'WAM is expected to grasp small tabletop pieces with either arm and place_precise the selected piece onto a pad. Reading and solving the equation belong to the Planner; new symbol shapes and required orientations remain transfer uncertainties.'),
 'stack_blocks_by_language': (('stack_blocks', 'build_tower', 'arrange_largest_number'),
  'WAM is expected to acquire blocks with either arm and place_precise them onto a selected supporting block or stack. Language-selected colors and ordering are Planner decisions; stability at unfamiliar stack geometry is unverified.'),
 'classify_objects_by_language': (('classify_objects', 'imitate_sorting_sequence', 'sort_nesting_dolls_by_size', 'pack_objects_into_box'),
  'WAM is expected to grasp and place category members using either arm, including putting an object on the table for the other arm to reacquire when crossing the workspace. Category recognition and language-to-basket assignment belong to the Planner; novel object geometry remains unverified.'),
 'pick_from_conveyor_by_image': (('match_and_pick_from_conveyor', 'fill_pen_holder', 'swap_T'),
  'WAM is expected to transfer basket Grasp/Carry/Hold and target Grasp/placement from existing tasks. Moving-object pickup is demonstrated on the right in the source task; left-arm conveyor pickup while the right holds a lifted basket is an unverified mirrored combination, not established by separately supported lanes. The Planner must match the image target and choose reachable timing.'),
 'store_tools_in_toolbox': (('pack_objects_into_box', 'insert_tubes', 'plug_in_charger', 'insert_key'),
  'WAM is expected to acquire tools with either arm and transfer precise placement or insertion into matching receptacles. Tool-slot recognition belongs to the Planner; novel tight slot geometry and any required covering motion are not established by these examples. Select Place, place_precise or Insert according to the physical operation rather than treating them as interchangeable.'),
 'pour_by_language': (('pour_liquid_into_cup', 'pour_balls_into_vase'),
  'WAM is expected to grasp a source container, Pour into a selected receiver and put the source upright. Existing liquid pouring is left-arm evidence; Pour with either arm exists for balls. Right-arm liquid pouring and new bottle/bowl geometries are transfer estimates, not equivalent verified liquid trajectories. Pair selection and ordering belong to the Planner.'),
}


def transfer_evidence(task, routes):
    source_tasks, description = TRANSFER[task]
    evidence = {}
    for route in routes:
        source = route['task']
        if source not in source_tasks:
            continue
        for record in route['records']:
            if record.get('status', 'INCLUDED') != 'INCLUDED':
                continue
            action = record.get('primitive_action') or record.get('demonstrated_action') or {}
            for arm, lane in action.items():
                arm = 'dual_arm' if arm == 'both' else arm
                evidence.setdefault(source, {}).setdefault(lane['primitive'], set()).add(arm)
    return {'status': 'ESTIMATED_NOT_VALIDATED', 'description': description,
            'source_tasks': list(source_tasks),
            'observed_training_operations': {t: {p: sorted(a) for p, a in sorted(ops.items())}
                                             for t, ops in sorted(evidence.items())},
            'missing_source_tasks': sorted(set(source_tasks) - set(evidence))}




def _relative(path):
    return project_path(Path(path))


def _segments(document, side):
    rows = document['lanes'][side]
    next_frame = 0
    for row in rows:
        if row['start_frame'] != next_frame or row['end_frame'] < next_frame:
            raise ValueError(f'noncontiguous video lane: {document["task"]}/{side}')
        next_frame = row['end_frame'] + 1
    if next_frame != document['total_frames']:
        raise ValueError('video lane does not cover its declared duration')
    return rows


def _normalized(row, side):
    row = deepcopy(row)
    args = {k: v.strip().rstrip('.') if isinstance(v, str) and k not in {'collaborate', 'precise'} else v
            for k, v in (row.get('arguments') or {}).items()}
    if row['primitive'] not in QUIET:
        if row['primitive'] not in REQUIRED:
            raise ValueError('unknown video Primitive')
        for field in REQUIRED[row['primitive']]:
            if not isinstance(args.get(field), str) or not args[field]:
                raise ValueError(f'missing video slot {row["primitive"]}.{field}')
        args['collaborate'] = boolean(args.get('collaborate', False))
        if row['primitive'] == 'Place':
            args['precise'] = boolean(args.get('precise', False))
        args.setdefault('arm', side)
        if args['arm'] not in {side, 'both'}:
            raise ValueError('video arm/lane mismatch')
    return {'primitive': row['primitive'], 'arguments': args}


def video_records(document):
    """Preserve source intervals; quiet labels never become robot capabilities."""
    lanes = {side: _segments(document, side) for side in ('left', 'right')}
    cuts = sorted({0, document['total_frames'], *[
        edge for rows in lanes.values() for row in rows
        for edge in (row['start_frame'], row['end_frame'] + 1)]})
    schema = execute_primitive_input_schema()
    schema['required'] = [key for key in schema['required'] if key != 'reason']
    validator = Draft202012Validator(schema)
    records = []
    for start, stop in zip(cuts, cuts[1:]):
        normalized = {side: _normalized(next(row for row in rows
                       if row['start_frame'] <= start <= row['end_frame']), side)
                      for side, rows in lanes.items()}
        action = source_primitive_action(normalized['left'], normalized['right'])
        if action:
            validator.validate(action)
            if action.get('left') and action.get('right') and action['left']['object'] == action['right']['object']:
                raise ValueError('independent video lanes conflict on one object')
        if action.get('dual_arm'):
            lane = next(v for v in normalized.values() if v['primitive'] not in QUIET)
            instruction = 'Use both arms to ' + phrase(lane['primitive'], lane['arguments']) + '.'
        else:
            phrases = [phrase(v['primitive'], v['arguments'], side)
                       for side, v in normalized.items() if v['primitive'] not in QUIET]
            clause = ', and '.join(phrases)
            instruction = clause[:1].upper() + clause[1:] + '.' if clause else None
        records.append({'card': len(records) + 1, 'interval': [start, stop - 1],
                        'instruction': instruction, 'demonstrated_action': action,
                        'source_lanes': normalized, 'runtime_available': False,
                        'evidence_kind': 'video_annotation'})
    return records


def render_family(task, goal, records):
    """Render canonical goals/roles/strategy without discarded source-script prose."""
    from train_awam.memory.robodojo_memory_builder import capability_prose, finalize_family_sections
    from train_awam.memory.robodojo_task_semantics import TASK_STRATEGIES
    metadata = {'id': f'task-family_robodojo_prior_t{task}', 'scope': 'task-family',
                'suite': 'robodojo', 'regime': 'prior', 'task_id': task,
                'task_language': goal['official_instruction'], 'confidence': 'probable'}
    body = '# Task family memory\n\n## Task definition\n\n' + goal['official_instruction']
    body += '\n\n## Strategy\n\n' + TASK_STRATEGIES[task]
    body += '\n\n## Reference solution\n\n### Supported Primitive compositions\n\n'
    body += capability_prose([{'records': [row for row in records if row['demonstrated_action']]}]) + '\n'
    return finalize_family_sections('---\n' + yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True) + '---\n\n' + body)


def add_open_families(output, annotations, goals, write, native_routes=()):
    """Add hash-bound, Family-only task entries; never fabricate runtime bindings."""
    annotations, goals = Path(annotations), Path(goals)
    official = json.loads(goals.read_text())
    if official.get('schema') != 'awam-robodojo-open-video-task-goals/v1':
        raise ValueError('invalid Open official goals source')
    paths = {p.stem.replace('-', '_'): p for p in annotations.glob('*.json')}
    if set(paths) != set(official['tasks']) or set(paths) != set(TRANSFER):
        raise ValueError('Open video annotations and goals must cover exactly eight tasks')
    entries, sources, lineage = {}, {}, []
    for task, annotation in sorted(paths.items()):
        document = json.loads(annotation.read_text())
        if (document.get('schema_version') != 'robodojo_annotation_v4' or
                document.get('benchmark') != 'robodojo' or
                document['task'].replace('-', '_') != task or document['frequency_hz'] != 25):
            raise ValueError('video schema/task/frequency mismatch')
        records = video_records(document)
        transfer = transfer_evidence(task, native_routes)
        family = f'task-family/task-family_robodojo_prior_t{task}.md'
        write(family, render_family(task, official['tasks'][task], records))
        entries[task] = {'task_family': family, 'runtime_available': False,
                         'runtime_binding': None, 'prior_reference': None,
                         'default_reference': None, 'references': [],
                         'expert_references': [], 'rollout_references': [],
                         'source_kind': 'video_annotation', 'wam_capability_status': transfer['status']}
        sources[task] = {'annotation': _relative(annotation), 'annotation_sha256': _sha(annotation),
                         'episode': document['episode'], 'total_frames': document['total_frames'],
                         'source_kind': 'video_annotation', 'split': None,
                         'source_task_id': document['task'], 'runtime_available': False,
                         'official_page_sha256': official['tasks'][task]['page_sha256']}
        lineage.append({'task': task, **sources[task], 'records': records, 'transfer_estimate': transfer})
    write('lineage/open_video_records.jsonl', ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in lineage))
    write('lineage/open_task_goals.json', official)
    write('lineage/open_video_sources.json', {'annotations': _relative(annotations),
          'goals': _relative(goals), 'goals_sha256': _sha(goals), 'tasks': sources,
          'native_trajectory_dataset': None, 'effectiveness': 'NOT_EVALUATED',
          'builder_source_sha256': _sha(Path(__file__))})
    return entries, official
