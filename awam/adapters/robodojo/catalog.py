"""Private runtime conditions from a self-contained published Memory release."""
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

from awam.contracts.primitive import ExecutionBudget
from awam.contracts.robodojo import RoboDojoPlannedCondition, TEMPLATE_CONTRACT
from awam.memory.layered import LayeredPlannerMemory


@dataclass(frozen=True)
class MemoryConditionStep:
    step_id: str
    left: dict | None
    right: dict | None
    local_execution_goal: str
    benchmark: str = 'robodojo'
    template_contract: str = TEMPLATE_CONTRACT
    execution_budget: ExecutionBudget = ExecutionBudget(
        max_wam_calls=1, max_action_steps=28, termination_stable_steps=1)

    def validate(self):
        from awam.planner.primitives import source_primitive_action
        if not self.step_id or not self.local_execution_goal.strip():
            raise ValueError('published Memory condition lacks identity/instruction')
        if not source_primitive_action(self.left, self.right):
            raise ValueError('published Memory condition has no active operation')
        self.execution_budget.validate()


def load_memory_conditions(root: Path, task: str):
    """Use only published executable train records, never expert rollout state."""
    memory = LayeredPlannerMemory(root, benchmark='robodojo')
    memory.verify_integrity()
    task = memory.resolve_task(task)
    relative = 'lineage/expert_task_records.jsonl'
    hashes = {**memory.manifest.get('artifacts_sha256', {}),
              **memory.manifest.get('memory_artifacts', {}).get('files', {})}
    if relative not in hashes:
        raise ValueError('Memory release does not bind its executable record inventory')
    from awam.planner.primitives import canonical_recorded_action, display_action_lanes
    entries = {}
    episodes = [json.loads(line) for line in (Path(root) / relative).read_text().splitlines()]
    provenance_split = 'train'
    if not any(row['task'] == task for row in episodes):
        relative = 'lineage/open_video_records.jsonl'
        if relative not in hashes:
            raise ValueError(f'Memory contains no published Open video records for {task}')
        episodes = []
        for line in (Path(root) / relative).read_text().splitlines():
            source = json.loads(line)
            if source['task'] != task:
                continue
            records = [dict(record, task=task, split='video_transfer',
                            executable_capability=True, primitive_action=record['demonstrated_action'])
                       for record in source['records'] if record.get('demonstrated_action')]
            episodes.append({'task': task, 'split': 'video_transfer', 'records': records})
        provenance_split = 'video_transfer'
    for episode in episodes:
        if episode['task'] != task or episode['split'] != provenance_split:
            continue
        for record in episode['records']:
            if record.get('executable_capability') is not True:
                continue
            if record.get('split') != provenance_split or record['task'] != task:
                raise ValueError('Memory executable record provenance mismatch')
            action = canonical_recorded_action(record['primitive_action'])
            lanes = display_action_lanes(action)
            # fill_pen_holder/98 card11 is a published self-reference error.
            # Preserve its source record; never dispatch or rename this capability.
            if task == 'fill_pen_holder' and any(
                    lane.get('primitive') == 'Place' and
                    lane.get('object') == 'the pen holder' and
                    lane.get('reference') == 'into the pen holder'
                    for lane in lanes.values() if isinstance(lane, dict)):
                continue
            instruction = record['instruction']
            identity = 'memory:' + hashlib.sha256(json.dumps(
                [task, action, instruction], sort_keys=True).encode()).hexdigest()
            provenance = {
                'memory_manifest': str(Path(root) / 'release_manifest.json'),
                'split': provenance_split,
                'capability_status': ('ESTIMATED_NOT_VALIDATED' if provenance_split == 'video_transfer' else 'source_train'),
                'task': task, 'episode': episode.get('source_episode', episode.get('episode', 0)),
                **({'interval': record['interval']} if record.get('interval') is not None else {}),
            }
            if identity in entries:
                previous = entries[identity]
                if provenance not in previous.source_provenance:
                    entries[identity] = replace(previous, source_provenance=previous.source_provenance + (provenance,))
                continue
            step = MemoryConditionStep(identity, lanes.get('left'), lanes.get('right'), instruction)
            step.validate()
            entries[identity] = RoboDojoPlannedCondition(
                step=step, condition=instruction, released_step_id=identity,
                arm='both' if len(lanes) == 2 else next(iter(lanes)),
                source_step_id=identity,
                source_provenance=(provenance,))
    if not entries:
        raise ValueError(f'Memory contains no executable train conditions for {task}')
    return list(entries.values())


def preflight_memory(root: Path, task: str | None = None):
    from awam.contracts.common import file_sha256, project_path
    from awam.planner.primitives import PrimitiveConditionRegistry, action_lane_models
    memory = LayeredPlannerMemory(root, benchmark='robodojo')
    memory.verify_integrity()
    counts = {}
    for name in [task] if task else sorted(memory.tasks):
        steps = load_memory_conditions(root, name)
        registry = PrimitiveConditionRegistry(steps)
        for call in registry.public_calls:
            registry.resolve(**action_lane_models(call))
        counts[name] = len(registry.condition_ids)
    return {'status': 'PASS', 'catalog_source': 'published_memory', 'catalog_split': 'train_or_explicit_video_transfer',
            'memory': project_path(root), 'memory_manifest_sha256': file_sha256(root / 'release_manifest.json'),
            'source_dataset_manifest_sha256': memory.manifest['source_release_manifest_sha256'],
            'task_conditions': counts, 'training_dataset_read': False, 'live_evaluation': 'NOT_RUN'}


def bind_language_classification_conditions(steps, instruction: str):
    """Bind the published video-transfer estimate to public episode categories.

    This supplies estimated Grasp/Place slots, not verified object geometry or
    simulator identities. The Planner still selects and tracks scene instances.
    """
    import re
    from awam.contracts.robodojo import composition
    from awam.planner.primitives import display_action_lanes

    if not steps or any(not row.source_provenance or
                        row.source_provenance[0].get('split') != 'video_transfer'
                        for row in steps):
        raise ValueError('language category binding requires published video-transfer evidence')
    match = re.fullmatch(
        r'Put ([A-Za-z_]+) objects into the left basket, ([A-Za-z_]+) objects '
        r'into the middle basket, and ([A-Za-z_]+) objects into the right basket, '
        r'then reset the robot arm\.', instruction)
    if not match or len(set(match.groups())) != 3:
        raise ValueError('unrecognized language classification category assignment')
    categories = [value.replace('_', ' ') for value in match.groups()]
    # Both standalone operations must already be supported by the video prior.
    available = {(side, lane['primitive']) for row in steps
                 for side in ('left', 'right')
                 if (lane := getattr(row.step, side)) is not None}
    if not all((side, op) in available for side in ('left', 'right')
               for op in ('Grasp', 'Place')):
        raise ValueError('published estimate lacks independent Grasp/Place support')
    bound = []
    calls = []
    for category, destination in zip(categories, ('left', 'middle', 'right')):
        for side in ('left', 'right'):
            for primitive, target, reference in (
                ('Grasp', f'a {category} on the table', None),
                ('Place', f'the {category}', f'into the {destination} basket'),
                ('Place', f'the {category}', 'in the middle of the table'),
            ):
                args = {'target': target}
                if reference is not None:
                    args['placement_relation'] = reference
                source = {'primitive': primitive, 'arguments': args}
                rendered, lanes, _ = composition(
                    source if side == 'left' else None,
                    source if side == 'right' else None)
                from awam.planner.primitives import source_primitive_action
                action = source_primitive_action(lanes['left'], lanes['right'], benchmark='robodojo')
                public = display_action_lanes(action)
                identity = 'instruction-transfer:' + hashlib.sha256(
                    json.dumps([instruction, action, rendered], sort_keys=True).encode()).hexdigest()
                step = MemoryConditionStep(identity, public.get('left'), public.get('right'), rendered)
                step.validate()
                bound.append(RoboDojoPlannedCondition(
                    step=step, condition=rendered, released_step_id=identity, arm=side,
                    source_step_id=identity, source_provenance=({
                        **steps[0].source_provenance[0],
                        'binding_source': 'public_task_instruction',
                        'task_instruction_sha256': hashlib.sha256(instruction.encode()).hexdigest(),
                    },)))
                calls.append(action)
    description = (
        'Current-episode estimated transfer capabilities (ESTIMATED_NOT_VALIDATED). '
        'These bind the published Grasp/Place transfer estimate to categories and '
        'destinations in the current task instruction. Use the exact object and '
        'reference slots below; identify individual category members from images. '
        'Tabletop staging leaves the category goal unfinished. The video example '
        'categories are not the current episode bindings.\n' +
        '\n'.join(json.dumps(call, ensure_ascii=False) for call in calls))
    return bound, description


def bind_pickup_target_conditions(steps, instruction: str):
    """Bind the general-pickup video estimate to its public language target.

    Retain the published arms/operations/references. This is semantic transfer,
    not a claim that the checkpoint has learned every target category.
    """
    import re
    match = re.fullmatch(r'Pick up (?:the )?(.+?) by 10 cm\.', instruction.strip())
    if not match or not steps:
        raise ValueError('unrecognized general-pickup target instruction')
    target = match.group(1).strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _-]*', target):
        raise ValueError('invalid general-pickup target name')
    bound, calls = [], []
    from awam.contracts.robodojo import composition
    from awam.planner.primitives import display_action_lanes, source_primitive_action
    for row in steps:
        if not row.source_provenance or row.source_provenance[0].get('split') != 'video_transfer':
            raise ValueError('general-pickup binding requires video-transfer evidence')
        sides = {}
        for side in ('left', 'right'):
            lane = getattr(row.step, side)
            if lane is None:
                sides[side] = None
                continue
            if lane['primitive'] not in {'Grasp', 'Carry'} or lane['object'] != 'the doll':
                raise ValueError('unexpected general-pickup template')
            args = dict(target='the '+target)
            if lane.get('reference'):
                args['destination'] = lane['reference']
            sides[side] = dict(primitive=lane['primitive'], arguments=args)
        rendered, lanes, _ = composition(sides['left'], sides['right'])
        action = source_primitive_action(lanes['left'], lanes['right'], benchmark='robodojo')
        public = display_action_lanes(action)
        identity = 'instruction-transfer:' + hashlib.sha256(
            json.dumps([instruction, action], sort_keys=True).encode()).hexdigest()
        step = MemoryConditionStep(identity, public.get('left'), public.get('right'), rendered)
        step.validate()
        provenance = tuple(dict(p, binding_source='public_task_instruction',
            capability_status='ESTIMATED_NOT_VALIDATED',
            task_instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest())
            for p in row.source_provenance)
        bound.append(replace(row, step=step, condition=rendered,
                             released_step_id=identity, source_provenance=provenance))
        calls.append(action)
    description = ('Current-episode target bindings (ESTIMATED_NOT_VALIDATED). '
        'The public task target replaces the video example doll; published arms, '
        'operations and references are retained. Track this target from the images.\n' +
        '\n'.join(json.dumps(c, ensure_ascii=False) for c in calls))
    return bound, description


def bind_task_conditions(conditions, task, instruction):
    """Share public instruction grounding between online policy and collection."""
    if task == 'classify_objects_by_language':
        return bind_language_classification_conditions(conditions, instruction)
    if task == 'general_pickup':
        return bind_pickup_target_conditions(conditions, instruction)
    return conditions, None
