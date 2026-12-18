"""Source-bound BiCoord label corrections; preserve numeric trajectories and splits."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import os
import uuid

from awam.contracts.conditions import compose, instruction_issues, contract_issues
from train_wam.data.artifacts import write_json
from train_wam.data.construction.bicoord_revision import compile_revision_record, _sample_rows, _eligible_windows, REVISION_ONTOLOGY
from train_wam.data.construction.bicoord_semantics import _project_lane, split_for
from awam.contracts.common import copy_verified_file
from awam.contracts.common import file_sha256 as sha

SCHEMA = "primitivewam-v13-corrected-bicoord-release/v1"
TASKS = ("match_blocks_with_signs", "divide_block_tower",
         "handover_block_with_bowls", "extract_bottom_block_to_top", "exchange_pots")


def render_card(card):
    """Rebuild every model-visible projection after editing a source lane."""
    step = {"schema_version": "12.0", "ontology": REVISION_ONTOLOGY,
            "instruction_template": "primitivewam.bimanual_composition/v2",
            "dependency": card['dependency'],
            **{s: _project_lane(card.get(s), s) for s in ('left', 'right')}}
    text = compose(step)
    if not text or instruction_issues(step) or contract_issues(step):
        raise ValueError(f"invalid corrected composition: {card['interval']}")
    step['local_execution_goal'] = text
    step['step_id'] = hashlib.sha256(json.dumps(
        step, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    card.update(step=step, exact_wam_instruction=text, executable_condition=text)


def correct_record(record):
    """Only apply established repairs; ambiguous physical boundaries stay unknown."""
    r = deepcopy(record)
    task, changes = r['task'], []
    if task == 'divide_block_tower':
        first = {}
        for side in ('left', 'right'):
            first[side] = next((c['step'][side].get('target') for c in r['cards']
                if (c['step'].get(side) or {}).get('primitive') == 'Grasp'), None)
        for c in r['cards']:
            changed = False
            for side in ('left', 'right'):
                projected = c['step'].get(side) or {}
                old = projected.get('destination')
                if (projected.get('primitive') == 'Place'
                        and old in ('the first block', 'the second block')
                        and first[side] in ('the first block', 'the second block')
                        and old != first[side]):
                    lane = c[side]
                    lane['destination'] = {'referring_expression': first[side],
                        'binding_status': 'SAME_EPISODE_FIRST_ROUND_BASE_IDENTITY'}
                    lane['placement_relation'] = {'instruction': 'on top of ' + first[side]}
                    lane['reference_relation'] = 'on top of'
                    changes.append(dict(kind='DIVIDE_BASE_REFERENCE', card=c['card'],
                                        arm=side, before=old, after=first[side]))
                    changed = True
            if changed:
                render_card(c)
    elif task == 'handover_block_with_bowls':
        for c in r['cards']:
            right = c.get('right') or {}
            # Both the source stage's move/catch goal and measured motion were
            # independently audited. Do not classify all moving Holds this way.
            if (right.get('primitive') == 'Hold'
                    and (c.get('left') or {}).get('primitive') == 'Pour'
                    and 'catch' in json.dumps(right.get('hold_relation', '')).lower()
                    and any('catch' in s.get('right', '').lower()
                            and 'move' in s.get('right', '').lower()
                            for s in r.get('stage_instructions', []))):
                right.update(primitive='Carry', destination={'referring_expression': 'the middle in the air'},
                    reference_relation='to', position_goal={'instruction': 'reach the receiving region while retaining bowl control'})
                for key in ('hold_relation', 'hold_interval'):
                    right.pop(key, None)
                render_card(c)
                changes.append(dict(kind='RECEIVER_POSITION_ESTABLISHMENT', card=c['card'],
                                    before='Hold', after='Carry',
                                    evidence='same-episode native move-to-middle/catch goal and audited receiver displacement'))
    elif task == 'exchange_pots':
        # Phase-dependent expressions remain observable; immutable identity is
        # separate from their current left/right descriptions.
        for c in r['cards']:
            for side in ('left', 'right'):
                lane = c.get(side)
                if not lane:
                    continue
                target = lane.get('target')
                expression = target.get('referring_expression') if isinstance(target, dict) else target
                first = expression in ('the pot on the left', 'the pot on the right')
                second = expression == 'the pot above'
                if not (first or second):
                    continue
                lane['target'] = dict(referring_expression=expression,
                    instance_uid=f"{r['id']}/original-pot/{'first' if first else 'second'}",
                    binding_status='SOURCE_PROGRAM_RELOCATION_IDENTITY_NOT_LIVE_STATE')
            render_card(c)
        changes.append(dict(kind='POT_RELOCATION_IDENTITY',
                            evidence='first pot relocated to temporary right then reacquired; pot-above is other original pot'))
    if task in TASKS:
        r['label_correction'] = dict(changes=changes,
            physical_completion='UNKNOWN_UNLESS_SEPARATELY_RECORDED',
            boundary_policy=('RETAINED_UNVERIFIED_ACQUISITION_EXTRACTION_BOUNDARIES'
                             if task == 'extract_bottom_block_to_top' else 'SOURCE_BOUND'))
        if changes:
            r['ontology'] = REVISION_ONTOLOGY
        r.setdefault('annotation_evidence', {})['physical_result_inheritance'] = 'DISABLED'
        r['gates']['physical_termination'] = 'UNKNOWN_RECAPTURE_REQUIRES_PHYSICAL_REVIEW'
    r['window_candidates'] = _eligible_windows(r['id'], r['cards'])
    return r, changes


def build(base: Path, corrected_match: Path, output: Path, *, replay_audit: Path):
    base, corrected_match, output = map(Path, (base, corrected_match, output))
    if output.exists():
        raise FileExistsError(output)
    parent = json.loads((base/'dataset_manifest.json').read_text())
    paths = sorted(corrected_match.glob('*.annotation.json'))
    corrections = {int(json.loads(p.read_text())['episode']): p for p in paths}
    if len(paths) != 100 or set(corrections) != set(range(100)):
        raise ValueError('corrected match source must contain exactly episodes0..99')
    output.mkdir(parents=True)
    replay = json.loads(Path(replay_audit).read_text())
    split_counts, task_counts, changes, records = Counter(), Counter(), [], []
    for path in sorted((base/'annotations').glob('*/*.json')):
        r = json.loads(path.read_text())
        original = r
        if r['task'] == 'match_blocks_with_signs':
            source = corrections[r['episode']]
            r = compile_revision_record(json.loads(source.read_text()), source,
                known_hashes={r['id']: {k: r[k] for k in ('source_sha256', 'annotation_source_sha256')}})
            r['label_correction'] = dict(changes=[dict(kind='USER_CORRECTED_MATCH_SOURCE',
                source=str(source), sha256=sha(source))], physical_completion='UNKNOWN')
            r['gates']['physical_termination'] = 'UNKNOWN_RECAPTURE_REQUIRES_PHYSICAL_REVIEW'
            edits = r['label_correction']['changes']
        else:
            r, edits = correct_record(r)
        if r['task'] in TASKS:
            receipts = replay.get(r['task'], {}).get('entries', [])
            receipt = next((v for v in receipts if v['episode'] == r['episode']), {})
            r['recapture_outcome'] = dict(task_success=receipt.get('native_replay_success'),
                source_sha256=r['source_sha256'], evidence=receipt.get('evidence', []),
                policy='trajectory-only; native failure does not label every Primitive failed')
            # A physical replay failure cannot remain a certified expert-success
            # or positive termination assertion inherited from the old scene.
            for card in r['cards']:
                for side in ('left', 'right'):
                    lane = card.get(side)
                    if lane and 'physical_termination' in lane:
                        lane['physical_termination']['status'] = 'UNKNOWN_RESULT_MASKED'
            if edits:
                changes.append(dict(task=r['task'], episode=r['episode'], changes=edits))
        if r['source_sha256'] != original['source_sha256']:
            raise ValueError('label repair must not rewrite numeric/camera sources')
        dest = output/'annotations'/r['task']/path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_json(dest, r)
        records.append(r)
        print('ANNOTATION', r['task'], r['episode'], flush=True) if len(records)%100 == 0 else None
    with (output/'samples.jsonl').open('w') as f:
        for r in records:
            for row in _sample_rows(r):
                # This is dataset authorization, not physical-success ground truth.
                row['training_eligible'] = row['split'] == 'train'
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':'))+'\n')
                split_counts[row['split']] += 1
                task_counts[row['task']] += 1
    write_json(output/'review_records.json', dict(schema='primitivewam-v13-review-records/v1',
        status='PARTIAL_SEMANTIC_REPAIR_PHYSICAL_RESULTS_MASKED', episodes=records))
    for name in ('normalization.json', 'registries.json', 'ontology_contract.json', 'exclusions.json'):
        copy_verified_file(base/name, output/name)
    write_json(output/'lineage.json', dict(episodes=[dict(task=r['task'], episode=r['episode'],
        id=r['id'], lineage=f"bicoord:{r['task']}:clean:{r['episode']}",
        split=split_for(r['task'], r['episode']), source=r['source'],
        source_sha256=r['source_sha256'], annotation_source=r['annotation_source'],
        annotation_source_sha256=r['annotation_source_sha256']) for r in records]))
    write_json(output/'label_corrections.json', dict(schema='bicoord-source-bound-label-repair/v1',
        corrected_match_source=str(corrected_match), changes=changes,
        unresolved=['extract physical-control/extraction boundaries',
                    '20 divide routes not classifiable by first/second base rule',
                    'recapture RGB/object-state versus copied numeric-state physical parity'],
        changed_numeric_sources=False, physical_task_success_required=False))
    manifest = deepcopy(parent)
    for key in ('indices', 'reviews', 'condition_cache', 'condition_cache_inventory',
                'condition_cache_inventory_sha256', 'reader_smoke', 'review_registry', 'reviews'):
        manifest.pop(key, None)
    manifest.update(schema=SCHEMA, schema_version='13.0', status='PASS',
        base_release=dict(path=str(base), manifest_sha256=sha(base/'dataset_manifest.json')),
        dataset_hash=sha(output/'samples.jsonl'), episodes=len(records), tasks=sorted(task_counts),
        samples=sum(split_counts.values()), split_counts=dict(split_counts),
        asset_status='NORMALIZATION_READY_TEXT_CACHE_PENDING',
        normalization_sha256=sha(output/'normalization.json'),
        training_authorized=True, training_authorization=dict(
            basis='explicit_user_dataset13_label_correction_and_memory_publication',
            scope='trajectory-only dataset construction; no training launched',
            physical_task_success_required=False),
        release_gates=dict(structural_label_repair='PASS',
            corrected_match='USER_SUPPLIED_SOURCE_COMPILED_WITH_NATIVE_TRANSFER_EVENTS',
            human_review='PARTIAL_SOURCE_PAIRS_ONLY', physical_semantic_parity='UNVERIFIED',
            uncertain_extract_boundaries='RETAINED_NOT_CERTIFIED',
            trajectory_only_release='USER_AUTHORIZED', reader_smoke='PENDING'),
        revision_source=dict(path=str(corrected_match), files={str(p):sha(p) for p in paths}))
    manifest['artifacts_sha256'] = {str(p.relative_to(output)):sha(p)
        for p in output.rglob('*') if p.is_file()}
    write_json(output/'dataset_manifest.json', manifest)
    return manifest


def finalize_assets(root: Path, base: Path):
    """Reuse hash-checked embeddings, encode new text, then bind final identities."""
    from train_wam.data.assets import _cache, _bind
    from train_wam.data.catalog import build as catalog
    root, base = Path(root), Path(base)
    cache = root/'text_cache'
    cache.mkdir(exist_ok=True)
    inventory_path = base/'condition_cache_inventory.json'
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text())
        for entry in inventory['entries']:
            source, target = base/'text_cache'/entry['name'], cache/entry['name']
            if sha(source) != entry['sha256']:
                raise ValueError(f'parent embedding hash mismatch: {source}')
            if not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    copy_verified_file(source, target)
    _cache(root, Path('data_public/data_models/Wan2.2-TI2V-5B').resolve(),
        Path('data_public/data_models/Wan2.1-T2V-1.3B/google/umt5-xxl').resolve(),
        8, exclude_confirmation=True)
    m = _bind(root)
    view = json.loads((root/'training_all_frames_manifest.json').read_text())
    m['indices']['train'] = dict(path=view['index'], samples=view['sample_count'],
        sha256=view['index_sha256'], samples_path=view['samples'],
        samples_sha256=view['samples_sha256'], policy=view['selection'])
    m['release_gates']['text_cache_non_confirmation'] = 'PASS'
    m['artifacts_sha256']['condition_cache_inventory.json'] = sha(root/'condition_cache_inventory.json')
    # A catalog binds the dataset manifest, never the reverse (no hash cycle).
    m['artifacts_sha256'] = {k:v for k,v in m['artifacts_sha256'].items()
                             if not k.startswith('condition_catalog_v1/')}
    write_json(root/'dataset_manifest.json', m)
    temporary = root/('.catalog-'+uuid.uuid4().hex)
    catalog(root, temporary)
    destination = root/'condition_catalog_v1'
    destination.mkdir(exist_ok=True)
    os.replace(temporary/'catalog.json', destination/'catalog.json')
    temporary.rmdir()
    return m
