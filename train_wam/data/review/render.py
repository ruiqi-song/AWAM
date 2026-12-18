"""Read-only dataset review of current Primitive conditions and native timelines."""
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from awam.execution.observation import build_three_camera_mosaic, THREE_CAMERA_LAYOUT_ID
from train_wam.data.artifacts import write_json
from train_wam.data.native_observation import open_native_hdf5, decode_camera_frame
from train_wam.data.replay.evidence import exact as exact_replay
from train_wam.data.review.timeline import render_timeline, skill_intervals
from awam.contracts.conditions import instruction_issues, language_arguments, expression
from awam.contracts.common import file_sha256 as sha


def encoded(value):
    return escape(str(value), quote=True)


def task_category(task):
    """Review-navigation grouping, not a training label or semantic repair."""
    if task.startswith('blocks_ranking_') or task == 'match_blocks_with_signs':
        return '排序与匹配'
    if task.startswith(('stack_bowls', 'stack_blocks')) or task in {
            'collect_pens', 'pick_dual_bottles', 'pick_diverse_bottles', 'place_dual_shoes',
            'put_bottles_dustbin', 'place_cans_plasticbox', 'divide_block_tower',
            'build_tower_with_blocks', 'extract_bottom_block_to_top'}:
        return '同类多实例'
    if task.startswith(('handover_', 'exchange_')):
        return '双臂交接与交换'
    if task in {'build_bridge', 'jigsaw'}:
        return '组装与结构'
    if task.startswith(('open_', 'turn_', 'rotate_')):
        return '开合与旋转'
    if task in {'balance_roller', 'beat_block_hammer', 'click_alarmclock',
                'click_bell', 'clean_table', 'cook', 'fetch_block_with_roller',
                'press_stapler', 'scan_object', 'shake_bottle',
                'shake_bottle_horizontally', 'stamp_seal', 'sweep_block'}:
        return '工具与功能交互'
    if task.startswith(('place_', 'pick_', 'put_', 'move_', 'grab_', 'lift_', 'dump_')):
        return '纯抓放与搬运'
    return '其他／待细分'


def details(title, value):
    return f'<details><summary>{encoded(title)}</summary><pre>{encoded(json.dumps(value, ensure_ascii=False, indent=2))}</pre></details>'


def arm_action_alignment(card):
    """Readable instruction-to-native-lane evidence; never upgrades visual acceptance."""
    rows = []
    for arm in ('left', 'right'):
        lane = card.get('step', {}).get(arm)
        if not lane:
            continue
        target = lane.get('target') or lane.get('source') or lane.get('target_part') or {}
        binding = target.get('binding_evidence', {}) if isinstance(target, dict) else {}
        controller = language_arguments(lane, arm).get('controller')
        controller = expression(controller)
        contradiction = lane.get('primitive') == 'Grasp' and controller not in (None, arm)
        event = (binding.get('close_command') or binding.get('open_command')
                 or binding.get('closing_components') or binding.get('opening_components'))
        rows.append({
            'arm': arm, 'primitive': lane.get('primitive'),
            'instruction_controller': controller or arm,
            'target': expression(target), 'interval': card.get('interval'),
            'annotation_status': lane.get('annotation_status'),
            'native_event': event, 'contact_counts': binding.get('contact_counts'),
            'status': ('FAIL_CONTROLLER_LANE_MISMATCH' if contradiction else
                       'EVENT_BOUND_PENDING_VISUAL_REVIEW' if event else
                       'LANE_BOUND_PENDING_VISUAL_REVIEW'),
        })
    return rows


def picture_indices(record):
    indices = {0, record['frames'] - 1}
    compact = 'sampled_rows' in record
    if not record['cards'] and not record.get('build_disposition'):
        indices.update(int(x) for x in np.linspace(0, record['frames']-1, 8))
    if not compact:
        indices.update(record.get('annotation_evidence', {}).get('visual_audit', {}).get('frames', []))
    for card in record['cards']:
        frames = card['interval'] if compact else (*card['interval'], sum(card['interval'])//2)
        indices.update(t for t in frames if 0 <= t < record['frames'])
    return sorted(indices)


def pictures(record, output, inventory, cache):
    if record.get('build_disposition') == 'EXCLUDED_MISSING_REQUIRED_REPLAY':
        return {}
    cameras = record.get('cameras')
    if not cameras:
        return {}
    indices = picture_indices(record)
    result, missing = {}, []
    for frame in sorted(indices):
        relative = f'assets/{record["id"]}__f{frame}.jpg'
        prior = cache.get(relative, {})
        path = output / relative
        if (prior.get('source_sha256') == record['source_sha256']
                and prior.get('source') == record['source']
                and path.is_file() and sha(path) == prior.get('sha256')):
            result[frame] = relative
            inventory.append(prior)
        else:
            missing.append((frame, relative))
    if missing:
        with open_native_hdf5(record['source']) as handle:
            for frame, relative in missing:
                arrays = [decode_camera_frame(handle, cameras[key], frame)
                          for key in ('external_rgb', 'left_wrist_rgb', 'right_wrist_rgb')]
                # OpenCV decode restores the original BiCoord/RoboTwin numeric RGB.
                mosaic = build_three_camera_mosaic(*arrays)
                path = output / relative
                Image.fromarray(np.asarray(mosaic, dtype=np.uint8), 'RGB').save(path, quality=90)
                result[frame] = relative
                inventory.append({'path': relative, 'sha256': sha(path), 'source': record['source'],
                                  'source_sha256': record['source_sha256'], 'source_frame': frame,
                                  'layout': THREE_CAMERA_LAYOUT_ID, 'role': 'native_rgb_comparison',
                                  'size_wh': [320, 384]})
    return result


def figure(path, caption):
    if not path:
        return '<p class="gap">无可用源图像</p>'
    return f'<figure><figcaption>{encoded(caption)}</figcaption><img loading="lazy" width="320" height="384" src="{encoded(path)}" alt="{encoded(caption)}"></figure>'


def image_pair(images, interval):
    a, b = interval
    return '<div class="comparison">' + figure(images.get(a), f'Start · frame {a}') + figure(images.get(b), f'End · frame {b}') + '</div>'


def timeline(record, output, assets):
    skills = skill_intervals(record['cards'])
    primitives = []
    for index, card in enumerate(record['cards']):
        a, b = card['interval']
        if not 0 <= a <= b < record['frames']:
            continue
        segment = {'start_frame': a, 'end_frame': b}
        for arm in ('left', 'right'):
            lane = card['step'].get(arm) or {}
            segment[arm] = ('unreviewed' if card.get('origin') == 'rejected_template_annotation'
                            else lane.get('primitive', 'inactive'))
            # Unknown instance identity cannot justify merging same-name commands.
            annotation_lane = card.get(arm) or {}
            segment[arm + '_identity'] = annotation_lane.get('primitive_id') or f'{arm}:{index}'
        primitives.append(segment)
    relative = f'assets/{record["id"]}__timeline.png'
    render_timeline(output / relative, f'{record["benchmark"]} / {record["task"]} / {record["episode"]}',
                    record['frames'], skills, primitives, [
                        {'frame': r['frame_index'], 'valid': r['target']['action_ref']['valid_length'],
                         'sample_kind': r['sampling_bucket']} for r in record.get('sampled_rows', [])])
    assets.append({'path': relative, 'sha256': sha(output / relative), 'source_record': record['id'],
                   'role': 'sampling_timeline' if record.get('sampled_rows') else 'annotation_timeline',
                   'training_rows': 0, 'preview_rows': len(record.get('sampled_rows', []))})
    return f'<img class="timeline" width="1500" src="{encoded(relative)}" alt="Skill and bimanual Primitive timeline">'


ARGUMENT_LABELS = {
    'target': '目标对象', 'destination': '目的地', 'support': '支撑参照',
    'position_goal': '目标位置关系', 'placement_relation': '放置关系',
    'clearance_goal': '净空目标', 'orientation_goal': '目标姿态',
    'reference_frame': '姿态参照系', 'hold_relation': '保持关系', 'hold_interval': '保持结束条件',
    'transfer_id': '交接实例 ID', 'giver_arm': '交付臂', 'receiver_arm': '接收臂',
    'contents': '待倾倒内容物', 'transfer_goal': '转移目标', 'oscillation_goal': '振荡目标',
    'push_goal': '推动目标', 'pull_goal': '牵引目标',
}


def instruction_gap(step, issues=None, prefix='未生成指令：'):
    reasons = []
    for issue in instruction_issues(step) if issues is None else issues:
        arm = {'left': '左臂', 'right': '右臂'}.get(issue.get('arm'), '')
        if issue.get('fields'):
            fields = '、'.join(f'{ARGUMENT_LABELS.get(k, k)}（{k}）' for k in issue['fields'])
            problem = '缺少' if issue['code'] == 'MISSING_ARGUMENTS' else '缺少自然语言描述：'
            reasons.append(f'{arm} {issue.get("primitive", "")} {problem}{fields}')
        else:
            reasons.append(f'{arm} {issue["code"]}')
    return prefix + '；'.join(reasons) if reasons else '指令尚未生成，请刷新文本构建产物'


def card_text(card, skill=None):
    a, b = card['interval']
    if card.get('origin') == 'rejected_template_annotation':
        return (f'<b>frames {a}–{b}</b><p class="gap">旧模板标注已拒绝，需重新逐卡核对。此处不提供可执行指令，也不计入类别覆盖。</p>'
                + details('旧错误标签（仅作对照）', {'step': card['step'], 'skill': card.get('skill_name'),
                        'skill_instruction': card.get('skill_instruction'), 'quality': card.get('quality_review')}))
    if (card.get('kind') == 'observation' or card.get('origin') == 'image_event_reviewed_candidate') and not any(card['step'].get(x) for x in ('left', 'right')):
        return (f'<b>frames {a}–{b}</b><p>观察等待区间：双臂没有执行标注动作。</p>'
                '<p>Left: inactive · Right: inactive</p><p>不生成 PrimitiveWAM 指令或动作训练窗口。</p>')
    text = f'<b>frames {a}–{b}</b><p>Skill: <code>{encoded(card.get("skill_name") or "未绑定")}</code></p>'
    if card.get('origin') == 'legacy_physical_proposal':
        text += '<p class="gap">旧自动候选，尚未采纳为当前标注；不计入类别 Included tasks。</p>'
    text += f'<p>Skill instruction: {encoded(card.get("skill_instruction") or "未绑定")}</p>'
    if skill:
        text += f'<p>所属 Skill 实例：frames {skill["start_frame"]}–{skill["end_frame"]}；当前卡片仅为内部 composition。</p>'
    for arm in ('left', 'right'):
        lane = card['step'].get(arm) or {}
        bindings = language_arguments(lane, arm)
        target = bindings.get('target') or bindings.get('source')
        label = lane.get('primitive', 'inactive') + (' · ' + str(expression(target) or lane.get('entity') or '') if lane else '')
        if bindings.get('tool'):
            label += ' · tool: ' + str(expression(bindings['tool']) or '未绑定')
        text += f'<p>{arm.title()}: {encoded(label)}</p>'
    text += f'<p>Dependency: {encoded(card["step"].get("dependency"))}</p>'
    text += f'<p>PrimitiveWAM: {encoded(card.get("executable_condition") or instruction_gap(card["step"]))}</p>'
    if card.get('executable_condition') and card.get('contract_issues'):
        text += '<p class="gap">指令已生成，执行契约仍待补充；不表示物理验证通过。</p>'
        text += details('执行契约缺项', {'summary': instruction_gap(card['step'], card['contract_issues'], prefix=''),
                                        'issues': card['contract_issues']})
    if card.get('condition'):
        # The historical HTML parser also retained the adjacent identity disclosure.
        # Keep that raw provenance, but do not display it as part of the WAM command.
        condition = card['condition'].partition('Object identity reference:')[0].strip()
        text += f'<p>Base PrimitiveWAM: {encoded(condition)}</p>'
    return text


def skill_text(skill):
    evidence = skill.get('boundary_evidence')
    completion = '<p>Goal completion: 尚未验证；此处末帧是参考实例区间末端，不代表已证明目标完成。</p>'
    if evidence:
        native = evidence.get('provider') == 'native_event_semantic_search_region'
        caption = '原生夹爪／停顿边界候选' if native else '支撑与释放证据'
        limitation = ('运动事件用于定位候选，尚未证明对象关系及目标完成。' if native else
                      '候选阈值待审查，支撑释放证据不替代缺失的目标参数。')
        completion = (f'<p>{caption}：frames {encoded(evidence["verification_interval"])}；'
                      f'Goal completion: {encoded(skill["goal_completion"])}。'
                      + limitation + '</p>'
                      + details('Goal boundary evidence', {'evidence': evidence, 'unresolved': skill.get('unresolved')}))
    return (f'<b>Skill frames {skill["start_frame"]}–{skill["end_frame"]}</b>'
            f'<p>Skill: <code>{encoded(skill["skill_name"])}</code></p>'
            f'<p>Goal: {encoded(skill["instruction"])}</p>'
            f'<p>包含 {len(skill["composition_indices"])} 段 composition，共用同一目标实例。</p>'
            + completion)


def sampling_panel(record, images):
    rows = record.get('sampled_rows', [])
    if not rows:
        return '<p class="gap">当前 episode 无满足采样结构契约的窗口；保留标注与阻塞原因。</p>'
    metadata = []
    for index, row in enumerate(rows):
        frame = row['frame_index']
        valid = row['target']['action_ref']['valid_length']
        video = row['video_target']
        references = {'sample_id': row['sample_id'], 'step': row['model_visible']['step'],
                      'proprio_ref': row['model_visible']['proprio_ref'],
                      'action_ref': row['target']['action_ref'], 'video_target': video,
                      'sampling_memberships': row.get('sampling_memberships', [])}
        text = (f'<b>D{index+1} · input {frame} → actions {frame+1}–{frame+valid}</b>'
                f'<p>{encoded(row["wam_condition"])}</p>'
                f'<p>{encoded(row["sampling_bucket"])} · {encoded(row["split"])} · '
                f'valid {valid}/32 · padding {32-valid}/32 · draws {row["schedule_draws"]}</p>'
                f'<p>Action mask: <code>{"".join(map(str,row["target"]["prefix_valid_mask"]))}</code></p>'
                f'<p>Video mask: <code>{"".join(map(str,video["prefix_valid_mask"]))}</code></p>'
                + details('取帧索引、选择依据与精确数据引用', references))
        metadata.append(f'<details id="{encoded(row["sample_id"])}"><summary>D{index+1} · '
                        f'{frame}–{frame+valid} · {encoded(row["sampling_bucket"])} · valid {valid}/32</summary>'
                        + text + '</details>')
    return ('<p>采样位置和覆盖仅在上方 episode timeline 中审查；此处不展示模型 video 帧。</p>'
            + f'<details class="sample-windows"><summary>全部 {len(rows)} 个窗口数据引用</summary>'
            + ''.join(metadata) + '</details>')


def replay_available(record, data_root=None):
    if record.get('gates', {}).get('replay') == 'PASS':
        return True
    recorded = record.get('replay')
    if (recorded and (Path(recorded) / 'manifest.json').is_file()
            and record.get('episode_semantic_rebinding', {}).get('status') == 'PASS'):
        # Selection needs only known same-episode initial evidence; exact full
        # replay validation is not a 2,500-episode page-selection operation.
        return True
    if data_root is None:
        return False
    episode = int(record['episode'])
    root = Path(data_root) / f'{record["benchmark"]}_replay' / record['task']
    replay = (root / record['variant'] / f'episode{episode}'
              if record['benchmark'] == 'robotwin' else root / f'episode{episode}')
    return exact_replay(replay, record['benchmark'], episode, record['variant'])


def select_review_episodes(records, seed=20260910, data_root=None, count_per_task=1):
    """One reproducible episode per task, preferring existing verified replay.

    Replay preference is an evidence-availability rule, not quality filtering.  A
    task with no replay-backed released record remains visible using native
    evidence instead of disappearing from the 68-task denominator.
    """
    import random
    grouped = defaultdict(list)
    for record in records:
        grouped[(record['benchmark'], record['task'])].append(record)
    selected = []
    for key, values in sorted(grouped.items()):
        rng = random.Random(f'{seed}:{key[0]}:{key[1]}')
        replay_with_samples = [r for r in values
                               if replay_available(r, data_root) and r.get('sampled_rows')]
        replay = [r for r in values if replay_available(r, data_root)]
        sampled = [r for r in values if r.get('sampled_rows')]
        pool = sorted(replay_with_samples or replay or sampled or values,
                      key=lambda r: r['id'])
        if len(pool) < count_per_task:
            raise ValueError(f'{key} has only {len(pool)} review episodes; need {count_per_task}')
        selected.extend(rng.sample(pool, count_per_task))
    return selected


def _render_direct(dataset, output, *, replace=False, extra_sample=None,
                   all_selected_episodes=False, one_per_task=False,
                   episodes_per_task=1):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    release_manifest_path = dataset / 'dataset_manifest.json'
    release_manifest = (json.loads(release_manifest_path.read_text())
                        if release_manifest_path.is_file() else {})
    review_records_name = release_manifest.get('review_records', 'review_records.json')
    review_records_path = dataset / review_records_name
    registry_name = release_manifest.get('review_registry', 'registries.json')
    registry_path = dataset / registry_name
    previous = {}
    if output.exists():
        previous = json.loads((output / 'manifest.json').read_text()) if replace else {}
        if previous.get('schema') != 'primitivex-annotation-review-v1':
            raise ValueError('Only this generator\'s review for the same dataset can be replaced')
        if previous.get('dataset') != str(dataset.resolve()):
            # A new derived snapshot may reuse this read-only page and its
            # hash-checked RGB cache, only for the identical frozen sources.
            def selection(root):
                root = Path(root)
                root_manifest = (json.loads((root/'dataset_manifest.json').read_text())
                                 if (root/'dataset_manifest.json').is_file() else {})
                records_path = root / root_manifest.get('review_records', 'review_records.json')
                records = json.loads(records_path.read_text())['episodes']
                return sorted((r['id'], r.get('source_sha256')) for r in records)
            previous_dataset = Path(previous['dataset'])
            if previous_dataset.is_dir():
                unchanged = selection(previous_dataset) == selection(dataset)
            else:
                # A semantic-only derived dataset may intentionally change the
                # review-record hash while retaining byte-identical native RGB
                # sources.  When the historical dataset path moved, reuse its
                # immutable image cache only if the selected episode IDs and
                # every cached source hash still match the current records.
                records = json.loads((dataset / 'review_records.json').read_text())['episodes']
                selected = select_review_episodes(records, data_root=dataset.parent)
                current = {row['id']: row.get('source_sha256') for row in selected}
                previous_ids = previous.get('episode_selection', {}).get('episode_ids', [])
                cached = previous.get('assets', [])
                unchanged = (set(previous_ids) == set(current)
                             and all(item.get('source_record', '').split('__timeline')[0] in current
                                     if item.get('role') == 'sampling_timeline'
                                     else item.get('source_sha256') in set(current.values())
                                     for item in cached))
            if not unchanged:
                raise ValueError('Review replacement changed frozen source selection')
    else:
        output.mkdir(parents=True)
    (output / 'assets').mkdir(exist_ok=True)
    data = json.loads(review_records_path.read_text())['episodes']
    overlay_name = release_manifest.get('review_sample_rows')
    overlay_path = dataset / overlay_name if overlay_name else None
    overlay_rows = None
    if overlay_path is not None:
        retained_episode_ids = set()
        overlay_rows = 0
        with overlay_path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                retained_episode_ids.add(row['global_lineage_id'].replace(':', '__'))
                overlay_rows += 1
        for record in data:
            if record['id'] not in retained_episode_ids:
                record['sampled_rows'] = []
    preview_path = dataset / 'sampling_preview.jsonl'
    # A finalized release may retain sampled_rows in review_records while
    # pruning the intermediate preview JSONL.  Preserve its one-task-one-view
    # review contract instead of accidentally rendering every source episode.
    sampled = (preview_path.is_file()
               or release_manifest.get('sampling', {}).get('mode') == 'REVIEW_PREVIEW_ONLY')
    all_data = data
    selection_note = None
    if extra_sample is not None:
        import random
        baseline_path = Path(extra_sample['baseline_manifest']).resolve()
        baseline = json.loads(baseline_path.read_text())
        if baseline.get('dataset') != str(dataset) or baseline.get('render_status') != 'PASS':
            raise ValueError('Baseline review must be a rendered review of this dataset')
        prior_ids = set(baseline['episode_selection']['episode_ids'])
        tasks = sorted(set(extra_sample['tasks']))
        count = int(extra_sample['count'])
        if not tasks or count < 1:
            raise ValueError('Extra review requires tasks and a positive per-task count')
        chosen = []
        for task in tasks:
            pool = sorted((r for r in all_data if r['benchmark'] == 'robotwin'
                           and r['task'] == task and r['id'] not in prior_ids),
                          key=lambda r: r['id'])
            if len(pool) < count:
                raise ValueError(f'Only {len(pool)} unshown retained episodes for {task}')
            chosen.extend(random.Random(f'{extra_sample["seed"]}:{task}').sample(pool, count))
        data = sorted(chosen, key=lambda r: (r['task'], r['episode']))
        selection_note = {'policy': 'fixed-seed sample without replacement from retained episodes not shown in baseline',
                          'seed': extra_sample['seed'], 'count_per_task': count, 'tasks': tasks,
                          'baseline_review_manifest': str(baseline_path),
                          'baseline_review_manifest_sha256': sha(baseline_path)}
    elif (sampled or one_per_task) and not all_selected_episodes:
        if overlay_path is not None:
            import random
            grouped_for_selection = defaultdict(list)
            for record in all_data:
                if record['id'] in retained_episode_ids:
                    grouped_for_selection[(record['benchmark'], record['task'])].append(record)
            data = []
            for key, values in sorted(grouped_for_selection.items()):
                pool = sorted(values, key=lambda record: record['id'])
                if len(pool) < episodes_per_task:
                    raise ValueError(f'{key} has only {len(pool)} retained review episodes')
                data.extend(random.Random(f'20260910:{key[0]}:{key[1]}').sample(
                    pool, episodes_per_task))
        else:
            data = select_review_episodes(all_data, data_root=dataset.parent,
                                          count_per_task=episodes_per_task)
    if overlay_path is not None:
        selected_by_id = {record['id']: record for record in data}
        for record in data:
            record['sampled_rows'] = []
        with overlay_path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                record = selected_by_id.get(row['global_lineage_id'].replace(':', '__'))
                if record is not None:
                    record['sampled_rows'].append(row)
    benchmarks = sorted({r['benchmark'] for r in data})
    benchmark_label = ' + '.join(benchmarks)
    registry = json.loads(registry_path.read_text())
    assets, render_issues, images = [], [], {}
    grouped = defaultdict(list)
    cache = {a['path']: a for a in previous.get('assets', [])}
    for record in data:
        grouped[(record['benchmark'], record['task'])].append(record)
        try:
            images[record['id']] = pictures(record, output, assets, cache)
        except Exception as error:
            images[record['id']] = {}
            render_issues.append({'episode': record['id'], 'error': f'{type(error).__name__}: {error}'})
    membership = {k: defaultdict(lambda: defaultdict(set)) for k in ('skills', 'primitives')}
    pending = {k: defaultdict(lambda: defaultdict(list)) for k in membership}
    occurrences = {k: defaultdict(lambda: defaultdict(list)) for k in membership}
    examples = {k: {} for k in membership}
    skills_by_episode = {r['id']: skill_intervals(r['cards']) for r in data}
    for record in data:
        for index, card in enumerate(record['cards']):
            names = {'skills': card.get('skill_names') or [card.get('skill_name')], 'primitives': [
                (card['step'].get(a) or {}).get('primitive') for a in ('left', 'right')]}
            for kind, values in names.items():
                for name in filter(None, values):
                    key = record['benchmark'], record['task']
                    witness = f'{record["id"]}__c{index}'
                    if card.get('origin') in {'legacy_physical_proposal', 'rejected_template_annotation'}:
                        pending[kind][name][key].append(witness)
                        continue
                    membership[kind][name][key].add('current_annotation')
                    occurrences[kind][name][key].append(witness)
                    if kind == 'primitives':
                        examples[kind].setdefault((name, key), (record, card))
        for skill in skills_by_episode[record['id']]:
            if (skill['status'] == 'REFERENCE_INSTANCE' and skill['skill_name'] and all(
                    record['cards'][i].get('origin') not in {'legacy_physical_proposal', 'rejected_template_annotation'} for i in skill['composition_indices'])):
                key = (skill['skill_name'], (record['benchmark'], record['task']))
                examples['skills'].setdefault(key, (record, skill))
    sections, library_nav = [], []
    for kind, title in [('skills', 'Skill Library'), ('primitives', 'Primitive Library')]:
        entries, links = [], []
        definitions = {d['name']: d for d in registry[kind]}
        for name in sorted(set(definitions) | set(membership[kind])):
            definition = definitions.get(name, {'goal': '未注册，需单独讨论', 'status': 'unregistered'})
            tasks, samples = membership[kind][name], []
            anchor = f'{kind}-{name}'
            links.append(f'<a href="#{encoded(anchor)}">{encoded(name)}</a>')
            included = []
            for key in sorted(tasks):
                benchmark, task = key
                witness = occurrences[kind][name][key][0]
                included.append(f'<a href="#{encoded(witness)}">{encoded(task)}</a>')
                example = examples[kind].get((name, key))
                if example:
                    record, card = example
                    interval = [card['start_frame'], card['end_frame']] if kind == 'skills' else card['interval']
                    text = skill_text(card) if kind == 'skills' else card_text(card)
                    samples.append('<article>' + image_pair(images[record['id']], interval)
                                   + f'<div><p><b>{encoded(task)} · episode {record["episode"]}</b></p>'
                                   + text + '</div></article>')
            candidates = [f'<a href="#{encoded(anchors[0])}">{encoded(key[1])}</a>'
                          for key, anchors in sorted(pending[kind][name].items())]
            candidate_text = ('<p>旧自动候选／已拒绝模板（不计入 Included tasks）：' + ', '.join(candidates) + '</p>') if candidates else ''
            goal_text = definition.get('goal') or definition.get('semantics') or '未注册，需单独讨论'
            entries.append(f'<section class="library-entry" id="{encoded(anchor)}"><h2><code>{encoded(name)}</code></h2>'
                           f'<p><b>Goal:</b> {encoded(goal_text)}</p><p><b>Arguments:</b> {encoded(", ".join(definition.get("arguments", [])))}</p>'
                           f'<p><b>Included tasks ({len(tasks)}):</b> {", ".join(included) or "当前标注未包含"}</p>'
                           + candidate_text + f'<p>{encoded(definition.get("status", "registered"))} · 仅索引下方任务中的当前标注，旧 base 不参与计数；图文见对应任务卡片。</p>'
                           + ''.join(samples) + '</section>')
        sections.append(f'<section class="library-group" id="{kind}"><header class="benchmark-header"><h1>{title}</h1><span class="count">definitions + all included tasks</span></header>' + ''.join(entries) + '</section>')
        library_nav.append(f'<div class="side-group"><a class="side-title" href="#{kind}">{title}</a>' + ''.join(links) + '</div>')
    tasks_html, task_links, coverage = [], [], []
    categorized_links = defaultdict(list)
    task_categories = {}
    for (benchmark, task), records in sorted(grouped.items()):
        anchor = f'task-{benchmark}-{task}'
        task_links.append(f'<a href="#{encoded(anchor)}">{encoded(task)}</a>')
        category = task_category(task)
        task_categories[f'{benchmark}/{task}'] = category
        categorized_links[category].append(f'<a href="#{encoded(anchor)}">{encoded(task)}</a>')
        current = [r for r in records if any(c.get('origin') not in ('rejected_template_annotation', 'legacy_physical_proposal') for c in r['cards'])]
        eligible = sum(r.get('build_disposition') != 'EXCLUDED_MISSING_REQUIRED_REPLAY' for r in records)
        coverage.append(f'<tr><td>{encoded(task)}</td><td>{len(records)}</td><td>{eligible}</td><td>{len(current)}</td>'
                        f'<td>{sum(r["gates"]["timeline"] == "PASS" for r in current)}</td></tr>')
        episodes = []
        for record in records:
            header = f'<section class="episode" id="{encoded(record["id"])}"><h3>episode {record["episode"]}</h3><p>{benchmark} · {record["variant"]} · schema 4.0 · {len(record["cards"])} compositions</p>'
            if record.get('build_disposition') == 'EXCLUDED_MISSING_REQUIRED_REPLAY':
                episodes.append(header + '<p>已排除：缺少标注所需的 replay 物理证据，不参与数据集构建或训练样本统计。保留来源身份供追溯。</p>' + details('排除依据', record['annotation_evidence']) + '</section>')
                continue
            skills = skills_by_episode[record['id']]
            rejected = sum(c.get('origin') == 'rejected_template_annotation' for c in record['cards'])
            if rejected:
                header += f'<p class="gap">{rejected} 段旧模板标签已撤回，时间线显示 unreviewed。源图像完整保留；结构覆盖不是标注质量通过。</p>'
            if record.get('annotation_evidence', {}).get('status'):
                header += details('生成、审查与发布状态', {'generation': record['annotation_evidence']['status'], 'gates': record['gates']})
            if record.get('image_text_audit'):
                header += '<p>图文验收：'+encoded(record['gates']['image_text_review'])+' · '+encoded(record['image_text_audit']['reason'])+'</p>'
            if record.get('quality_audit'):
                header += details('逐卡质量检查与原生夹爪／停顿', {
                    'image_text_review': record['gates'].get('image_text_review', 'NOT_RUN'),
                    'visual_audit': record.get('annotation_evidence', {}).get('visual_audit'),
                    'cards': record['quality_audit'], 'motion_regions': record.get('motion_regions'),
                    'events': {arm: {k: v for k, v in values.items() if k in ('gripper', 'pauses')}
                               for arm, values in record.get('native_events', {}).items()}})
            proposed = sum(c.get('origin') == 'legacy_physical_proposal' for c in record['cards'])
            if proposed:
                header += f'<p class="gap">其中 {proposed} 段为旧自动候选，下面的候选时间线和卡片仅供核对，不计入当前类别覆盖。</p>'
            unbound = sum(not c.get('active_skill_ids') for c in record['cards'])
            header += f'<p>{len(skills)} 个 Skill 目标实例；{unbound} 段 composition 尚未绑定 Skill。Skill 内部切换 Primitive 不切分目标实例；完成状态见各实例证据。</p>'
            if record.get('goal_transfer'):
                header += '<p>依据 review 2 episode 0 提炼目标层级，按本 episode 证据重新定位边界。</p>'
                header += details('参考规律与迁移依据', record['goal_transfer'])
            skill_for_card = {i: skill for skill in skills for i in skill['composition_indices']}
            if record['issues']:
                header += '<p class="gap">存在待核对项；详见检查依据。</p>' + details('检查依据与新旧差异', {'issues': record['issues'], 'changes': record['changes']})
            if record.get('frames'):
                header += timeline(record, output, assets)
            if sampled:
                header += sampling_panel(record, images[record['id']])
            cards = []
            for index, card in enumerate(record['cards']):
                windows = [w for w in record['window_candidates'] if w['card'] == index]
                alignment = arm_action_alignment(card)
                alignment_html = ('<div class="alignment"><b>Instruction ↔ 实际手臂动作证据</b><table>'
                    '<thead><tr><th>手臂</th><th>指令</th><th>实际 lane / event</th><th>状态</th></tr></thead><tbody>'
                    + ''.join(f'<tr><td>{encoded(row["arm"])}</td>'
                              f'<td>{encoded(row["primitive"])} · {encoded(row["target"])}</td>'
                              f'<td>{encoded(row["interval"])} · {encoded(row["native_event"] or row["annotation_status"] or "no independent event")}</td>'
                              f'<td>{encoded(row["status"])}</td></tr>' for row in alignment)
                    + '</tbody></table></div>')
                identity_audit = {}
                for arm in ('left', 'right'):
                    lane = card.get(arm) or {}
                    target = lane.get('target') or {}
                    reference = lane.get('reference') or {}
                    identity_audit[arm] = None if not lane else {
                        'primitive': lane.get('primitive'),
                        'physical_termination': lane.get('physical_termination'),
                        'target_expression': expression(target) or lane.get('semantic_target'),
                        'target_instance_uid': (target.get('instance_uid') or target.get('instance_id')
                                                if isinstance(target, dict) else None),
                        'target_binding_status': (target.get('binding_status')
                                                  if isinstance(target, dict) else None),
                        'reference_expression': expression(reference),
                        'reference_instance_uid': (reference.get('instance_uid') or reference.get('instance_id')
                                                   if isinstance(reference, dict) else None),
                        'ownership_provenance': lane.get('ownership_provenance'),
                    }
                text = card_text(card, skill_for_card.get(index)) + alignment_html + details(
                    'Grounding and execution contract',
                    {'step': card['step'], 'issues': card['issues'], 'windows': windows,
                     'instruction_action_alignment': alignment,
                     'lane_identity_audit': identity_audit})
                if not sampled and card.get('origin') in {'image_event_reviewed_candidate', 'robotwin_evidence_rule'}:
                    middle = sum(card['interval']) // 2
                    text += '<details><summary>逐卡核对补充：中间帧</summary>' + figure(images[record['id']].get(middle), f'frame {middle}') + '</details>'
                if not sampled:
                    text += '<details><summary>Object identity reference: initial image, frame 0</summary>' + figure(images[record['id']].get(0), 'Initial identity reference') + '</details>'
                cards.append(f'<article id="{encoded(record["id"])}__c{index}">' + image_pair(images[record['id']], card['interval']) + '<div>' + text + '</div></article>')
            if not cards and record.get('frames'):
                cards.append('<article>' + image_pair(images[record['id']], [0, record['frames']-1]) + '<div><p>标注被以下证据问题阻塞：</p>' + details('具体原因', record.get('annotation_evidence', {}).get('issues') or record['issues']) + '<details><summary>原生动作过程（未通过标注）</summary>' + ''.join(figure(path, f'frame {frame}') for frame, path in sorted(images[record['id']].items())) + '</details></div></article>')
            episodes.append(header + ''.join(cards) + '</section>')
        tasks_html.append(f'<section class="task-section" id="{encoded(anchor)}" data-search="{encoded((task+" "+category).lower())}"><header class="task-header"><span class="eyebrow">{benchmark} · {encoded(category)}</span><h2>{encoded(task)}</h2><a class="back" href="#tasks">Back to tasks</a></header>' + ''.join(episodes) + '</section>')
    overview = (f'<section class="overview" id="top"><h1>PrimitiveWAM · {encoded(benchmark_label)} smoke</h1>'
                '<p>展示当前候选标注、同步三相机画面与时间线证据。</p>'
                f'<div class="metrics"><div class="metric"><b>{len(grouped)}</b>Tasks</div><div class="metric"><b>{len(data)}</b>Episodes</div>'
                f'<div class="metric"><b>{len(registry["skills"])}</b>Skills</div><div class="metric"><b>{len(registry["primitives"])}</b>Primitives（14 core）</div></div>'
                '<p>候选构建状态与训练资格分别记录；当前仍有标注缺口，未发布训练样本。</p></section>')
    if sampled:
        count = (overlay_rows if overlay_rows is not None else
                 sum(len(r.get('sampled_rows', [])) for r in all_data))
        replay_count = sum(replay_available(r, dataset.parent) for r in data)
        review_count = release_manifest.get('review_episode_policy', {}).get(
            'maximum_episodes_per_task', episodes_per_task)
        overview += (f'<p>构建保留全部 {len(all_data)} 条轨迹；图文按冻结 seed 每任务抽 {review_count} 条，共 {len(data)} 条；'
                     f'优先选择本 episode replay 初始证据（{replay_count}/{len(data)}），整任务没有 replay-backed 记录时才保留原生证据。'
                     '类别索引与下方覆盖表仅代表抽查范围，不代表全量验收。</p>')
        overview = overview.replace(' smoke</h1>', ' · 合并采样审查</h1>')
        overview += (f'<section class="overview"><h2>已冻结 {count} 个采样预览窗口</h2>'
                     '<p>当前为候选数据：源标注未发布。D 行对应每个实际窗口；黑点为输入 t，绿色为随机起点后的 stride-8 均匀采样，紫色为 Primitive 起点向后及终点向前的边界窗口。Skill、左右 Primitive 与全部 D 行共用 episode 横轴。</p>'
                     '<p>采样只在 timeline 显示位置与有效目标范围。图文卡用于审查 Skill、Primitive、grounding、dependency 和 instruct；模型 video 帧不在本页面展示。</p></section>')
    exclusions_path = dataset / 'exclusions.json'
    if exclusions_path.is_file():
        excluded_payload = json.loads(exclusions_path.read_text())
        excluded_by_task = Counter(row['record_id'].split('__')[1]
                                   for row in excluded_payload.get('episodes', []))
        overview += ('<section class="overview" id="excluded-episodes"><h2>本 episode 证据排除</h2>'
                     f'<p>原始 {excluded_payload.get("selected", 0)} 条；排除 '
                     f'{excluded_payload.get("excluded", 0)} 条；保留 '
                     f'{excluded_payload.get("retained", 0)} 条。下方缺失任务仍属于原始分母，'
                     '不能按已展示任务数量声称全量通过。</p><table><thead><tr>'
                     '<th>任务</th><th>排除 episode</th><th>审查页状态</th></tr></thead><tbody>'
                     + ''.join(f'<tr><td>{encoded(task)}</td><td>{count}</td><td>'
                               + ('部分保留' if ('robotwin', task) in grouped else '全部排除／待重标')
                               + '</td></tr>' for task, count in sorted(excluded_by_task.items()))
                     + '</tbody></table></section>')
    coverage_gaps_path = dataset / 'coverage_gaps.json'
    if coverage_gaps_path.is_file():
        gaps = json.loads(coverage_gaps_path.read_text())
        missing = gaps.get('missing_tasks', [])
        overview += ('<section class="overview" id="coverage-gaps"><h2>联合任务覆盖缺口</h2>'
                     f'<p class="gap">期望 {gaps.get("expected_tasks", 0)} 项，当前保留 '
                     f'{gaps.get("retained_tasks", 0)} 项，缺失 {len(missing)} 项。缺失任务不从分母移除。</p>'
                     '<table><thead><tr><th>Benchmark / task</th><th>状态</th><th>原因</th></tr></thead><tbody>'
                     + ''.join(f'<tr><td>{encoded(row["benchmark"]+"/"+row["task"])}</td>'
                               f'<td>GAP</td><td>{encoded(row.get("reason", "no retained episode"))}</td></tr>'
                               for row in missing) + '</tbody></table></section>')
    if any('image_text_review' in r['gates'] for r in data):
        checked = sum(r['gates'].get('image_text_review') == 'KEYFRAMES_CHECKED' for r in data)
        rejected_count = sum(r['gates'].get('semantics') == 'REJECTED_TEMPLATE_REQUIRES_REANNOTATION' for r in data)
        unannotated = sum(r['gates'].get('semantics') == 'UNANNOTATED_REQUIRES_IMAGE_TEXT_REVIEW' for r in data)
        excluded = sum(r.get('build_disposition') == 'EXCLUDED_MISSING_REQUIRED_REPLAY' for r in data)
        generated = sum(r.get('annotation_evidence', {}).get('status') == 'GENERATED_FROM_CURRENT_EVIDENCE' for r in data)
        reviewed_rejected = sum(r['gates'].get('image_text_review') == 'REVIEWED_REJECTED' for r in data)
        overview += (f'<p class="gap">选取 {len(data)} 条，缺少必要 replay 已排除 {excluded} 条；通用证据规则生成：{generated}/{len(data)-excluded} 条；'
                     f'已记录逐卡图像核对：{checked} 条；无有效时间线、图文核对后拒收：{reviewed_rejected} 条；尚待核对的无标注数据：{unannotated} 条；'
                     f'撤回旧模板：{rejected_count} 条。生成、图文审查和发布资格独立记录。</p>')
    overview += '<section class="library-group" id="coverage"><header class="benchmark-header"><h1>Smoke coverage</h1></header><div class="task-section"><table><thead><tr><th>Task</th><th>原始选取</th><th>实际构建范围</th><th>当前候选 episode（排除撤回）</th><th>当前候选时间线完整</th></tr></thead><tbody>' + ''.join(coverage) + '</tbody></table></div></section>'
    navigation = '<input class="search" id="task-search" placeholder="Filter tasks…" aria-label="Filter tasks">' + ''.join(library_nav)
    navigation += f'<div class="side-group"><a class="side-title" href="#tasks">{encoded(benchmark_label)} · {len(grouped)} tasks</a>'
    for category, links in sorted(categorized_links.items()):
        navigation += f'<span class="side-title">{encoded(category)} · {len(links)}</span>' + ''.join(links)
    navigation += '</div>'
    css = Path(__file__).with_name('style.css').read_text()
    script = "const q=document.getElementById('task-search');q.addEventListener('input',()=>{const v=q.value.trim().toLowerCase();document.querySelectorAll('.task-section[data-search]').forEach(x=>x.hidden=Boolean(v&&!x.dataset.search.includes(v)));});"
    page = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WAM dataset review</title><style>'+css+'</style></head><body>'
    page += '<nav class="topbar"><span class="brand">WAM · 数据审查</span><a href="#top">Overview</a><a href="#coverage">Coverage</a><a href="#skills">Skills</a><a href="#primitives">Primitives</a><a href="#tasks">Dataset</a></nav><div class="shell"><aside>'+navigation+'</aside><main>'+overview+''.join(sections)+f'<section class="benchmark-section" id="tasks"><header class="benchmark-header"><h1>{encoded(benchmark_label)} · {len(grouped)} tasks</h1></header>'+''.join(tasks_html)+'</section></main></div><script>'+script+'</script></body></html>'
    (output / 'index.html').write_text(page)
    project_root = Path.cwd().resolve()
    data_entry = project_root / 'data'
    try:
        dataset_identity = str(dataset.relative_to(project_root))
    except ValueError:
        try:
            dataset_identity = str(Path('data') / dataset.relative_to(data_entry.resolve()))
        except ValueError:
            dataset_identity = str(dataset)
    review = {'schema': 'primitivex-annotation-review-v1', 'dataset': dataset_identity,
              'dataset_sha256': sha(review_records_path), 'review_records': review_records_name,
              'registry_sha256': sha(registry_path), 'review_registry': registry_name,
              'html_sha256': sha(output / 'index.html'),
              'generator_sha256': {name: sha(Path(__file__).with_name(name)) for name in ('render.py', 'style.css', 'timeline.py')},
              'render_status': 'PASS' if not render_issues else 'GAP', 'browser_validation': 'NOT_RUN',
              'human_review': 'NOT_RUN', 'model_input_acceptance': 'NOT_RUN', 'tasks': len(grouped),
              'task_categories': task_categories,
              'episodes': len(data), 'source_episodes': len(all_data),
              'episode_selection': {'policy': selection_note['policy'] if selection_note else 'all episodes in scoped candidate' if all_selected_episodes else ('one deterministic episode per task; prefer replay PASS; '
                                                'require sampled rows when a replay-backed sampled record exists; '
                                                'native fallback only when the task has no replay-backed record')
                                               if (sampled or one_per_task) else 'all',
                  'seed': selection_note['seed'] if selection_note else 20260910 if (sampled or one_per_task) and not all_selected_episodes else None,
                  'count_per_task': episodes_per_task if (sampled or one_per_task) and not all_selected_episodes else None,
                  'extra_sample': selection_note, 'episode_ids': [r['id'] for r in data],
                  'replay_backed_initial_evidence': sum(
                      replay_available(r, dataset.parent) for r in data),
                  'native_fallback_ids': [r['id'] for r in data
                      if not replay_available(r, dataset.parent)]},
              'sampling_preview_rows': sum(len(r.get('sampled_rows', [])) for r in data),
              'sampling_preview_sha256': sha(preview_path) if preview_path.is_file() else None,
              'sampling_preview_source': ('sampling_preview.jsonl' if preview_path.is_file()
                                          else str(overlay_name) if overlay_name
                                          else f'{review_records_name} embedded sampled_rows' if sampled else None),
              'image_policy': 'semantic composition endpoints; no sampled video strips' if sampled else 'annotation keyframes',
              'assets': assets, 'render_issues': render_issues, 'read_only': True,
              'skill_intervals': skills_by_episode,
              'skill_boundary_basis': 'reference skill_id; never composition boundaries or class name alone',
              'category_tasks': {k: {name: [{'benchmark': b, 'task': t, 'origins': sorted(origins)}
                  for (b, t), origins in sorted(tasks.items())] for name, tasks in values.items()}
                  for k, values in membership.items()},
              'category_occurrences': {k: {name: [{'benchmark': b, 'task': t, 'card_anchors': sorted(set(anchors))}
                  for (b, t), anchors in sorted(tasks.items())] for name, tasks in values.items()}
                  for k, values in occurrences.items()},
              'proposal_category_tasks': {k: {name: [{'benchmark': b, 'task': t, 'card_anchors': sorted(set(anchors))}
                  for (b, t), anchors in sorted(tasks.items())] for name, tasks in values.items()}
                  for k, values in pending.items()},
              'layout': THREE_CAMERA_LAYOUT_ID, 'raw_native_jpeg_passthrough': False,
              'rgb_codec': 'robotwin-opencv-jpeg-numeric-rgb-to-browser-rgb-v1'}
    write_json(output / 'manifest.json', review)
    return review


def render(dataset, output, *, replace=False, extra_sample=None,
           all_selected_episodes=False, one_per_task=False,
           episodes_per_task=1):
    """Render a review transactionally, leaving no partial target on failure.

    A prior interrupted render may leave an output directory without a manifest.
    Such a directory is not a valid replacement/cache source.  Build in a sibling
    staging directory and publish it only after the HTML and manifest both exist.
    """
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists() and not replace:
        raise FileExistsError(f'refusing to overwrite existing review: {output}')
    prior_manifest = output / 'manifest.json'
    valid_prior = output.is_dir() and prior_manifest.is_file()
    output.parent.mkdir(parents=True, exist_ok=True)
    transaction = Path(tempfile.mkdtemp(prefix=f'.{output.name}.render-',
                                        dir=output.parent))
    staged = transaction / 'review'
    backup = transaction / 'previous'
    try:
        if valid_prior:
            shutil.copytree(output, staged)
            result = _render_direct(dataset, staged, replace=True, extra_sample=extra_sample,
                                    all_selected_episodes=all_selected_episodes,
                                    one_per_task=one_per_task,
                                    episodes_per_task=episodes_per_task)
        else:
            result = _render_direct(dataset, staged, replace=False, extra_sample=extra_sample,
                                    all_selected_episodes=all_selected_episodes,
                                    one_per_task=one_per_task,
                                    episodes_per_task=episodes_per_task)
        if output.exists():
            output.rename(backup)
        staged.rename(output)
        shutil.rmtree(backup, ignore_errors=True)
        return result
    except BaseException:
        # If publication itself failed, restore the complete old tree.
        if backup.exists() and not output.exists():
            backup.rename(output)
        raise
    finally:
        shutil.rmtree(transaction, ignore_errors=True)
