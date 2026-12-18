"""Audit RoboDojo annotation rules/data and render source RGB evidence."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from html import escape
import re
import json
from pathlib import Path

import h5py
from PIL import Image

from awam.execution.observation import build_three_camera_mosaic
from train_wam.data.native_observation import _camera_refs, decode_camera_frame
from train_wam.data.review.timeline import render_timeline
from awam.contracts.common import file_sha256 as digest
import os
import random
import secrets
from train_wam.data.construction.robodojo_slots import annotation_segments
from train_wam.data.review.render import image_pair, task_category

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LABELS = ROOT / "data/datasets/robodojo_label"
DEFAULT_RULES = ROOT / "data/datasets/robodojo_anno/HTMINE-manu 数据标注规范.md"
DEFAULT_OUTPUT = ROOT / "outputs/robodojo_annotation_review"
PRIMITIVES = {"Grasp", "Carry", "Close", "Handover", "Hold", "Place", "Pour",
              "Twist", "Press", "Push", "Strike", "Insert", "Use_tool",
              "operate_device", "Observe", "Reset", "inactive"}
SKILLS = {"acquire_objects", "arrange_objects", "close_object", "handover",
          "place_objects", "pour_contents", "press_object", "push_objects",
          "twist_objects", "use_tool", "observe", "reset"}
QUIET = {"Reset", "inactive", "Observe"}
CAMERAS = ("external_rgb", "left_wrist_rgb", "right_wrist_rgb")


def rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def source_path(root: Path, task: str, episode: int, robot: str = "arx_x5") -> Path:
    return root / "data/RoboDojo" / task / robot / "data" / f"episode_{episode:07d}.hdf5"


def add(issues: list[dict], code: str, *, lane: str = "", frame: int | None = None,
        detail: str = "", severity: str = "review") -> None:
    issues.append({"code": code, "severity": severity, "lane": lane,
                   "frame": frame, "detail": detail})


def _check_lane(segments: list[dict], frames: int, lane: str, issues: list[dict]) -> None:
    if not segments or segments[0]["start_frame"] != 0 or segments[-1]["end_frame"] != frames - 1:
        add(issues, "INCOMPLETE_COVERAGE", lane=lane, severity="error")
    for index, segment in enumerate(segments):
        start, end = segment["start_frame"], segment["end_frame"]
        if not 0 <= start <= end < frames:
            add(issues, "BAD_INTERVAL", lane=lane, frame=start, severity="error")
        if index and start != segments[index - 1]["end_frame"] + 1:
            add(issues, "GAP_OR_OVERLAP", lane=lane, frame=start, severity="error")
        if lane == "skill":
            name = segment["skill_name"]
            if name not in SKILLS:
                add(issues, "UNKNOWN_SKILL", lane=lane, frame=start, detail=name, severity="error")
            args = segment.get("arguments") or {}
            if name == "arrange_objects":
                expected = f'Arrange {args.get("objects", "")} {args.get("relation", "")}.'
                if segment.get("instruction") != expected:
                    add(issues, "INSTRUCTION_MISMATCH", lane=lane, frame=start, detail=expected)
            continue
        name = segment["primitive"]
        if name not in PRIMITIVES:
            add(issues, "UNKNOWN_PRIMITIVE", lane=lane, frame=start, detail=name, severity="error")
        if name in QUIET:
            continue
        args = segment.get("arguments") or {}
        if "collaborate" not in args:
            add(issues, "MISSING_COLLABORATE", lane=lane, frame=start)
        if args.get("arm", lane) not in (lane, "both") and name != "Handover":
            add(issues, "ARM_LANE_MISMATCH", lane=lane, frame=start, severity="error")
        if name in ("Grasp", "Place") and not args.get("target"):
            add(issues, "MISSING_TARGET", lane=lane, frame=start, severity="error")
        if name == "Place" and not args.get("placement_relation"):
            add(issues, "MISSING_PLACEMENT_RELATION", lane=lane, frame=start, severity="error")
        if name == "Place" and args.get("placement_relation") in ("table", "first", "third", "last"):
            add(issues, "AMBIGUOUS_DESTINATION", lane=lane, frame=start,
                detail=str(args["placement_relation"]))


def audit_annotation(path: Path, source_root: Path, *, check_skills: bool = True,
                     allow_terminal_observation_omission: bool = False) -> dict:
    data = json.loads(path.read_text())
    issues: list[dict] = []
    frames = data["total_frames"]
    if data.get("benchmark") != "robodojo" or frames <= 0:
        add(issues, "BAD_IDENTITY", severity="error")
    for lane in ("left", "right"):
        _check_lane(data["lanes"][lane], frames, lane, issues)
    if check_skills:
        _check_lane(data["skills"], frames, "skill", issues)
    primitive_ends = {s["end_frame"] for lane in data["lanes"].values() for s in lane}
    for skill in data["skills"] if check_skills else []:
        if skill["end_frame"] not in primitive_ends:
            add(issues, "SKILL_BOUNDARY_UNANCHORED", lane="skill",
                frame=skill["end_frame"], severity="error")
    native = source_path(source_root, data["task"], data["episode"])
    evidence = {"path": rel(native), "status": "MISSING"}
    if not native.is_file():
        add(issues, "SOURCE_MISSING", detail=rel(native), severity="error")
    else:
        try:
            with h5py.File(native, "r") as handle:
                cameras = _camera_refs(handle, str(native))
                lengths = {key: int(handle[key].shape[0]) for key in (
                    "state/left_ee_joint_states", "state/right_ee_joint_states",
                    "state/left_ee_poses", "state/right_ee_poses",
                    "action/left_arm_joint_states", "action/right_arm_joint_states") if key in handle}
                lengths.update({key: cameras[key]["length"] for key in cameras})
                frequency = int(handle["additional_info/frequency"][()]) if "additional_info/frequency" in handle else None
                evidence = {"path": rel(native), "status": "OPENED", "lengths": lengths,
                            "frequency_hz": frequency, "size_bytes": native.stat().st_size}
                if set(cameras) != set(CAMERAS):
                    add(issues, "CAMERA_MISSING", detail=str(sorted(set(CAMERAS) - set(cameras))), severity="error")
                if any(length != frames for length in lengths.values()):
                    if allow_terminal_observation_omission and lengths and set(lengths.values()) == {frames + 1}:
                        add(issues, "TERMINAL_OBSERVATION_UNANNOTATED", detail=str(lengths), severity="info")
                    else:
                        add(issues, "NATIVE_LENGTH_MISMATCH", detail=str(lengths), severity="error")
                if frequency != data.get("frequency_hz"):
                    add(issues, "FREQUENCY_MISMATCH", detail=f'{frequency} vs {data.get("frequency_hz")}', severity="error")
        except (OSError, KeyError, ValueError) as exc:
            add(issues, "SOURCE_READ_ERROR", detail=str(exc), severity="error")
            evidence["status"] = "READ_ERROR"
    return {"annotation": rel(path), "annotation_sha256": digest(path),
            "task": data["task"], "episode": data["episode"], "frames": frames,
            "source": evidence, "issues": issues,
            "status": "ERROR" if any(x["severity"] == "error" for x in issues) else "REVIEW_REQUIRED"}


def _mosaic(handle: h5py.File, cameras: dict, frame: int, target: Path) -> None:
    # Match train_wam.data.review.render: RoboDojo's encoded source values decode
    # to the RGB numeric convention expected by the existing review mosaic.
    rgb = [decode_camera_frame(handle, cameras[key], frame) for key in CAMERAS]
    Image.fromarray(build_three_camera_mosaic(*rgb)).save(target, quality=88)


EXCLUDE = ("Reset", "inactive")

def _select(labels: Path, source: Path) -> list[dict]:
    tasks: dict[str, list[tuple[dict, Path]]] = defaultdict(list)
    for path in sorted(labels.glob("*.annotation.json")):
        data = json.loads(path.read_text())
        tasks[data["task"]].append((data, path))
    result = []
    for task, candidates in sorted(tasks.items()):
        data, path = min(candidates, key=lambda item: item[0]["episode"])
        native = source_path(source, task, data["episode"])
        active = [s for lane in data["lanes"].values() for s in lane if s["primitive"] not in EXCLUDE]
        result.append({"task": task, "episode": data["episode"],
                       "annotation_path": str(path),
                       "annotation_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "source_path": str(native), "source_exists": native.is_file(),
                       "source_size": native.stat().st_size if native.is_file() else None,
                       "source_mtime_ns": native.stat().st_mtime_ns if native.is_file() else None,
                       "segments": len(active), "by_primitive": dict(Counter(s["primitive"] for s in active)),
                       "excluded_segments": sum(s["primitive"] in EXCLUDE for lane in data["lanes"].values() for s in lane)})
    return result

def _issues(row: dict) -> list[str]:
    if row.get("status") == "NOT_RUN":
        return ["尚未完成"]
    if row.get("status") == "SOURCE_CHANGED":
        return ["来源已变化"]
    if row.get("status") != "REVIEWED":
        return ["调用失败"]
    review = row.get("review") or {}
    categories = set()
    if review.get("content", {}).get("verdict") == "contradicted" or review.get("boundary", {}).get("verdict") == "contradicted":
        categories.add("标注疑点")
    if any(review.get(axis, {}).get("verdict") == "insufficient_evidence" for axis in ("content", "boundary")):
        categories.add("证据不足")
    if review.get("object_id", {}).get("verdict") in {"ambiguous", "unobservable"}:
        categories.add("槽位难识别")
    if row.get("id_mismatch"):
        categories.add("标注疑点")
    for name, value in review.get("slots", {}).items():
        spec = row.get("request", {}).get("slot_contract", {}).get(name, {})
        if value.get("recognizability") in {"ambiguous", "unobservable"}:
            categories.add("槽位难识别")
        if value.get("annotation_match") == "inconsistent" or (
                value.get("annotation_match") == "missing" and not spec.get("optional")):
            categories.add("标注疑点")
    if row.get("slot_claim_audit"):
        categories.add("模型结论待复核")
    return sorted(categories)

def _slot_contract(rules: str, primitive: str, segment: dict) -> dict:
    excerpt = _rule_excerpt(rules, primitive)
    match = re.search(r"^- 槽位：(.+)$", excerpt, re.M)
    names = []
    optional = set()
    if match and "无" not in match.group(1):
        for field in match.group(1).split("。", 1)[0].split(","):
            token = re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)", field)
            if token:
                names.append(token.group(1))
                if "可选" in field:
                    optional.add(token.group(1))
    # Appendix B defines collaborate for every primitive.
    names.append("collaborate")
    args = segment.get("arguments") or {}
    return {name: {"present": name in args, "annotated_value": args.get(name),
                   "optional": name in optional,
                   "default": False if name == "precise" else None,
                   "has_default": name == "precise"}
            for name in names}

def _rule_excerpt(rules: str, primitive: str) -> str:
    rules = rules.replace("\\_", "_")
    if primitive == "inactive":
        lines = [line for line in rules.splitlines()
                 if "inactive" in line and ("边界" in line or "静默" in line or "没有做" in line)]
        return "\n".join(lines[:8])
    pattern = re.compile(r"^### \*\*\d+\\\. " + re.escape(primitive) + r"\*\*", re.M)
    hit = pattern.search(rules)
    if not hit:
        return f"规范未找到 {primitive} 的专属章节"
    end = re.search(r"^### \*\*\d+\\\.", rules[hit.end():], re.M)
    section = rules[hit.start():hit.end() + end.start() if end else len(rules)]
    section = section.split("\n---", 1)[0]
    return "\n".join(line for line in section.splitlines()
                     if not line.startswith("![") and line.strip())[:4500]


EXCLUDE = {"Reset", "inactive"}


def _navigation(tasks: list[str], skill_links: str, primitive_links: str, first_episodes: dict | None = None) -> str:
    """Use the original dataset review's library and categorized task navigation."""
    navigation = '<input class="search" id="task-search" placeholder="Filter tasks…" aria-label="Filter tasks">'
    navigation += '<div class="side-group"><a class="side-title" href="#skill-library">Skill Library</a>' + skill_links + '</div>'
    navigation += '<div class="side-group"><a class="side-title" href="#library">Primitive Library</a>' + primitive_links + '</div>'
    navigation += f'<div class="side-group"><a class="side-title" href="#tasks">robodojo · {len(tasks)} tasks</a>'
    categories = defaultdict(list)
    for task in sorted(tasks):
        categories[task_category(task)].append(f'<a href="#task-{escape(task)}__{(first_episodes or {}).get(task, 0)}">{escape(task)}</a>')
    for category, links in sorted(categories.items()):
        navigation += f'<span class="side-title">{escape(category)} · {len(links)}</span>' + ''.join(links)
    return navigation + '</div>'


def _instruction(arm: str, segment: dict) -> str:
    from awam.contracts.robodojo import normalize, phrase
    name = segment['primitive']
    if name == 'Observe':
        return 'Observe.'
    if name in EXCLUDE:
        return ''
    try:
        args = normalize(segment, arm)
    except ValueError as error:
        return f"无效标注：{error}"
    text = ('use both arms to ' + phrase(name, args) if args.get('arm') == 'both'
            else phrase(name, args, arm))
    return text[0].upper() + text[1:] + '.'


def render_robodojo(labels: Path, source: Path, output: Path, agent_root: Path, all_episodes: bool = False, sample_size: int | None = None,
           seed: int | None = None, rules: Path = DEFAULT_RULES, release: Path | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    primitive_only = bool(release is not None and (release / 'audit_report.json').exists()
                          and json.loads((release / 'audit_report.json').read_text()).get('primitive_only'))
    terminal_omission = bool(release is not None and (release / 'annotation_coverage.json').exists()
                            and json.loads((release / 'annotation_coverage.json').read_text()).get('allow_terminal_observation_omission'))
    published = {}
    if release is not None:
        for line in (release / 'compositions.jsonl').open():
            item = json.loads(line)
            published[(item['task'], item['episode'], *item['interval'])] = item
    selection_path = agent_root / "selection.json"
    selected = (json.loads(selection_path.read_text())["tasks"]
                if selection_path.is_file() else _select(labels, source))
    population = sorted(labels.glob("*.annotation.json"))
    if all_episodes or sample_size is not None:
        paths = population
        if sample_size is not None:
            if all_episodes or not 1 <= sample_size <= len(population):
                raise ValueError("sample_size must fit the annotation population and excludes all_episodes")
            seed = secrets.randbits(32) if seed is None else seed
            by_task = defaultdict(list)
            for path in population:
                by_task[json.loads(path.read_text())["task"]].append(path)
            rng = random.Random(seed)
            paths = []
            for task, candidates in sorted(by_task.items()):
                if len(candidates) < sample_size:
                    raise ValueError(f"{task}: requires {sample_size} episodes, found {len(candidates)}")
                paths.extend(rng.sample(candidates, sample_size))
        selected = []
        for path in paths:
            data = json.loads(path.read_text())
            native = source_path(source, data["task"], data["episode"])
            selected.append({"task": data["task"], "episode": data["episode"],
                             "annotation_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "source_path": str(native), "source_mtime_ns": native.stat().st_mtime_ns,
                             "source_size": native.stat().st_size})
    for chosen in selected:
        chosen["source_path"] = rel(source_path(source, chosen["task"], chosen["episode"]))
    from train_wam.data.review.physical_head import load_windows, representatives, render_card, render_page
    phead_windows, phead_source_hash = load_windows(release, selected, published) if release is not None else ({}, None)
    task_names = sorted({s["task"] for s in selected})
    prior_path = output / "review_manifest.json"
    prior = json.loads(prior_path.read_text()) if prior_path.is_file() else {}
    prior_selection = {(item["task"], item["episode"]): item for item in prior.get("selection", [])}
    prior_assets = {item["path"]: item for item in prior.get("assets", [])}
    style = (ROOT / "train_wam/data/review/style.css").read_text()
    tasks, assets = [], []
    phead_cards = []
    library = defaultdict(list)
    skill_library = defaultdict(list)
    totals = Counter()
    for chosen in selected:
        task, episode = chosen["task"], chosen["episode"]
        annotation = labels / f"robodojo__{task}__arx_x5__{episode}.annotation.json"
        if hashlib.sha256(annotation.read_bytes()).hexdigest() != chosen["annotation_sha256"]:
            raise ValueError(f"source annotation changed since selection: {task}")
        data = json.loads(annotation.read_text())
        if primitive_only:
            data['skills'] = []  # Display projection only; source stays unchanged.
        native = source_path(source, task, episode)
        earlier = prior_selection.get((task, episode), {})
        reusable = (earlier.get("annotation_sha256") == chosen["annotation_sha256"]
                    and earlier.get("episode") == episode
                    and rel(Path(earlier.get("source_path", ""))) == rel(native)
                    and earlier.get("source_mtime_ns") == native.stat().st_mtime_ns
                    and earlier.get("source_size") == native.stat().st_size)
        def cached(path: Path) -> bool:
            item = prior_assets.get(str(path.relative_to(output)), {})
            return bool(reusable and path.is_file() and item.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest())
        rows = annotation_segments(data)
        shown = [row for row in rows if any(row[arm]["primitive"] not in EXCLUDE for arm in ("left", "right"))]
        episode_id = f"{task}__{episode}"
        asset_dir = output / "assets" / episode_id
        asset_dir.mkdir(parents=True, exist_ok=True)
        frames = sorted({frame for row in shown for frame in (
            row["start"], row["end"], max(0, row["start"] - 3), min(data["total_frames"] - 1, row["end"] + 3))}
            | {frame for skill in data["skills"] if skill["skill_name"].lower() != "reset"
               for frame in (skill["start_frame"], skill["end_frame"])})
        frames = sorted(set(frames) | {frame for row in shown
            for window in representatives(phead_windows.get((task,episode,row['start'],row['end']),[]))
            for frame in (window['binding']['observation_interval'][0],
                          sum(window['binding']['observation_interval'])//2,
                          window['binding']['observation_interval'][1])})
        images = {}
        with h5py.File(native, "r") as handle:
            cameras = _camera_refs(handle, str(native))
            for frame in frames:
                path = asset_dir / f"frame_{frame:06d}.jpg"
                if not cached(path):
                    _mosaic(handle, cameras, frame, path)
                images[frame] = str(path.relative_to(output))
                assets.append({"path": str(path.relative_to(output)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "task": task, "episode": episode, "source_frame": frame,
                               "camera_layout": "head_above_left_and_right_wrist"})
        timeline_rows = [{"start_frame": row["start"], "end_frame": row["end"],
                          **{arm: row[arm]["primitive"] for arm in ("left", "right")},
                          **{arm + "_identity": f'{row[arm]["start_frame"]}:{row[arm]["end_frame"]}'
                             for arm in ("left", "right")}} for row in rows]
        timeline_path = asset_dir / "timeline.png"
        if not cached(timeline_path):
            render_timeline(timeline_path, f"RoboDojo / {task} / {episode}", data["total_frames"], data["skills"], timeline_rows, [])
        assets.append({"path": str(timeline_path.relative_to(output)), "sha256": hashlib.sha256(timeline_path.read_bytes()).hexdigest(),
                       "task": task, "episode": episode, "role": "annotation_timeline"})
        cards = []
        for row in shown:
            anchor = f'{episode_id}__c{row["card"]}'
            if release is not None:
                item = published[(task, episode, row['start'], row['end'])]
                if item['annotation_sha256'] != chosen['annotation_sha256']:
                    raise ValueError('release annotation differs from displayed annotation')
                instruction = item['instruction'] or f"未纳入训练：{item['status']}"
            else:
                from awam.contracts.robodojo import composition
                instruction = composition(row['left'], row['right'])[0] or 'Observe.'
            text = [f'<p><b>Instruction:</b> {escape(instruction)}</p>']
            if release is not None and item.get('primitive_action'):
                text.append(f'<p><b>Primitive action:</b> <code>{escape(json.dumps(item["primitive_action"],ensure_ascii=False))}</code></p>')
            for arm in ('left','right'):
                segment = row[arm]
                slots = json.dumps(segment.get('arguments'), ensure_ascii=False)
                text.append(f'<p><b>{arm.title()}: {escape(segment["primitive"])}</b><br>'
                            f'<code>{escape(slots)}</code></p>')
            for skill in data['skills']:
                if skill['start_frame'] <= row['end'] and skill['end_frame'] >= row['start']:
                    slots = json.dumps(skill.get('arguments'), ensure_ascii=False)
                    text.append(f'<p><b>Skill:</b> {escape(skill["skill_name"])}<br>'
                                f'<code>{escape(slots)}</code><br>'
                                f'<b>Skill Instruction:</b> {escape(skill.get("instruction") or "未标注")}</p>')
            windows = phead_windows.get((task,episode,row['start'],row['end']),[])
            if windows:
                heading = (f'<p><b>Composition {row["card"]} · frames {row["start"]}–{row["end"]}</b></p>'
                           f'<p><b>Instruction:</b> {escape(instruction)}</p>'
                           + ''.join(f'<p><b>{arm.title()}: {escape(row[arm]["primitive"])}</b></p>' for arm in ('left','right')))
                phead_cards.append((task, episode, anchor, heading + render_card(windows, images)))
            cards.append(f'<article id="{anchor}">{image_pair(images, [row["start"], row["end"]])}<div>{"".join(text)}</div></article>')
        for arm in ("left", "right"):
            for index, segment in enumerate(data["lanes"][arm], 1):
                if segment["primitive"] in EXCLUDE:
                    continue
                totals["primitive_instances"] += 1
                witness = next(row for row in shown if row[arm] == segment)
                anchor = f'{episode_id}__c{witness["card"]}'
                # Library evidence shows the complete original single-arm interval.
                interval_images = {}
                for frame in (segment["start_frame"], segment["end_frame"]):
                    if frame not in images:
                        raise ValueError(f"missing original primitive boundary: {task}/{arm}/{index}")
                    interval_images[frame] = images[frame]
                library[segment["primitive"]].append({"task": task, "episode": episode, "arm": arm,
                    "anchor": anchor, "segment": segment, "images": interval_images})
        skill_rows = ''.join(f'<tr><td>{escape(s["skill_name"])}</td><td>{s["start_frame"]}–{s["end_frame"]}</td>'
                             f'<td>{escape(s.get("instruction", ""))}</td></tr>' for s in data["skills"])
        for skill in data["skills"]:
            if skill["skill_name"].lower() != "reset":
                skill_library[skill["skill_name"]].append({"task": task, "episode": episode,
                    "skill": skill, "images": images})
        annotation_link = os.path.relpath(annotation, output)
        tasks.append(f'<section class="task-section" id="task-{task}__{episode}"><div class="task-header"><h2>{escape(task)}</h2>'
                     f'<a href="#overview">返回总览</a></div><section class="episode" id="episode-{episode_id}">'
                     f'<h3>Episode {episode} · {data["total_frames"]} frames</h3><p><a href="{escape(annotation_link)}">源标注 JSON</a>'
                     f' · SHA-256 <code>{chosen["annotation_sha256"]}</code></p><h3>Skill summary</h3>'
                     f'<table><tr><th>Skill</th><th>Frames</th><th>Instruction</th></tr>{skill_rows}</table>'
                     f'<h3>Timeline · Skill / Left / Right</h3><img class="timeline" src="{timeline_path.relative_to(output)}" alt="{escape(task)} timeline">'
                     f'<h3>逐 composition 起止图与槽位 · {len(shown)} 段</h3>{"".join(cards)}</section></section>')
        totals["compositions"] += len(shown)
        print(f"rendered {task}: {len(shown)} compositions", flush=True)
    library_sections, library_nav = [], []
    for primitive, instances in sorted(library.items()):
        library_nav.append(f'<a href="#primitive-{escape(primitive)}">{escape(primitive)}</a>')
        examples = {}
        for instance in instances:
            examples.setdefault(instance["task"], instance)
        samples = []
        for task, instance in examples.items():
            segment = instance["segment"]
            samples.append('<article>' + image_pair(instance["images"], [segment["start_frame"], segment["end_frame"]])
                           + f'<div><b>{escape(task)} · {instance["arm"]} · Episode {instance["episode"]}</b>'
                           f'<p>{escape(_instruction(instance["arm"], segment))}</p>'
                           f'<p><code>{escape(json.dumps(segment.get("arguments"), ensure_ascii=False))}</code></p>'
                           f'<a href="#{instance["anchor"]}">查看完整 episode 对应实例</a></div></article>')
        library_sections.append(f'<section class="library-entry" id="primitive-{escape(primitive)}"><h2>{escape(primitive)}</h2>'
                                f'<p>{len(instances)} 个单臂实例 · {len(examples)} 个任务；每任务展示一个代表实例，完整实例见任务区。</p>{"".join(samples)}</section>')
    agent_link = os.path.relpath(agent_root / "index.html", output)
    agent_navigation = f'<a href="{escape(agent_link)}">DS 问题汇总</a>' if (agent_root / "index.html").is_file() else ""
    skill_sections, skill_nav = [], []
    for name, instances in sorted(skill_library.items()):
        skill_nav.append(f'<a href="#skill-{escape(name)}">{escape(name)}</a>')
        examples = {}
        for instance in instances:
            examples.setdefault(instance["task"], instance)
        samples = []
        for task, instance in examples.items():
            skill = instance["skill"]
            samples.append('<article>' + image_pair(instance["images"], [skill["start_frame"], skill["end_frame"]])
                           + f'<div><b>{escape(task)} · Episode {instance["episode"]}</b>'
                           f'<p>Skill instruction: {escape(skill.get("instruction", ""))}</p>'
                           f'<p><code>{escape(json.dumps(skill.get("arguments"), ensure_ascii=False))}</code></p>'
                           f'<a href="#episode-{task}__{instance["episode"]}">查看完整 episode</a></div></article>')
        skill_sections.append(f'<section class="library-entry" id="skill-{escape(name)}"><h2>{escape(name)}</h2>'
                              f'<p>{len(instances)} 个 Skill 段 · {len(examples)} 个任务；每任务一个代表实例。</p>{"".join(samples)}</section>')
    css = style + '\n.episode h3{margin-top:20px!important}'
    navigation = _navigation(task_names, ''.join(skill_nav), ''.join(library_nav), {task: next(s['episode'] for s in selected if s['task'] == task) for task in task_names})
    search_script = "const q=document.getElementById('task-search');q.addEventListener('input',()=>{const v=q.value.trim().toLowerCase();document.querySelectorAll('.task-section[id^=\"task-\"]').forEach(x=>x.hidden=Boolean(v&&!x.id.toLowerCase().includes(v)));});"
    rule_text = rules.read_text()
    audits, slot_issues = [], []
    primitive_counts, missing_instructions = Counter(), 0
    for chosen in selected:
        path = labels / f"robodojo__{chosen['task']}__arx_x5__{chosen['episode']}.annotation.json"
        audits.append(audit_annotation(path, source, check_skills=not primitive_only,
                                       allow_terminal_observation_omission=terminal_omission))
        data = json.loads(path.read_text())
        for arm, lane in data['lanes'].items():
            for segment in lane:
                primitive_counts[segment['primitive']] += 1
                if segment['primitive'] in {'Reset', 'inactive', 'Observe'}:
                    continue
                missing_instructions += not bool(segment.get('instruction'))
                for name, contract in _slot_contract(rule_text, segment['primitive'], segment).items():
                    if not contract['optional'] and not contract['has_default'] and contract['annotated_value'] in (None, ''):
                        slot_issues.append(dict(task=chosen['task'], episode=chosen['episode'], arm=arm,
                                                frame=segment['start_frame'], primitive=segment['primitive'], slot=name))
    issue_counts = Counter(issue['code'] for row in audits for issue in row['issues'])
    analysis = dict(sample_size=len(selected), population_size=len(population), random_seed=seed, samples_per_task=sample_size,
                    rules_path=rel(rules), rules_sha256=hashlib.sha256(rules.read_bytes()).hexdigest(),
                    source_root=rel(source), primitive_counts=dict(primitive_counts), issue_counts=dict(issue_counts),
                    required_slot_findings=slot_issues, missing_primitive_instructions=missing_instructions,
                    episodes=audits, human_review='NOT_RUN')
    (output / 'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + '\n')
    distribution = ''.join(f'<tr><td>{escape(name)}</td><td>{count}</td></tr>' for name, count in primitive_counts.most_common())
    template_path = output.parent / "instruction_templates/index.html"
    template_navigation = (f'<a href="{escape(os.path.relpath(template_path, output))}">指令模板规范</a>'
                           if template_path.is_file() else '')
    tensor_navigation = ('<a href="tensor_smoke.html">实际输入 Tensor 核对</a>'
                         if (output/'tensor_smoke.html').is_file() else '')
    analysis_html = (f'<section id="analysis"><h1>抽样审查分析</h1><p>从 {len(population)} 条标注中抽取 {len(selected)} 条，每任务随机抽取 {sample_size} 条，随机种子 {seed}。'
                     f'结构检查问题 {sum(issue_counts.values())} 项，必填槽位问题 {len(slot_issues)} 项；'
                     f'{missing_instructions} 个 active 单臂段缺少原始 primitive instruction，页面仅按槽位预览。</p>'
                     f'<p>规范：{escape(rel(rules))}；源数据：{escape(rel(source))}。</p>'
                     '<p>规范 4.2 的含端点区间共用边界与无重叠要求冲突；本次结构检查按 next.start = previous.end + 1 解释。'
                     '图像用于核对动作、对象、reference 和边界，抽样结果不代表全量人工验收通过。'
                     '发布指令按当前共享 RoboDojo Primitive 合同生成；Reset、Observe 等控制器动作不作为 WAM 操作指令。</p>'
                     f'<table><tr><th>Primitive</th><th>单臂段数</th></tr>{distribution}</table>'
                     '<p><a href="analysis.json">逐条审计与问题定位</a></p></section>')
    phead_navigation = '<a href="phead.html">Physical Head 审查</a>' if phead_cards else ''
    if phead_cards:
        (output/'phead.html').write_text(render_page(phead_cards, style, sum(len(w) for w in phead_windows.values())))
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoboDojo Primitive 数据集审查 · {len(task_names)} tasks</title><style>{css}</style></head><body>
<nav class="topbar"><span class="brand">Primitive 数据审查 · RoboDojo</span><a href="#overview">总览</a><a href="#skill-library">Skill Library</a><a href="#library">Primitive Library</a><a href="#tasks">{len(task_names)} 任务</a>{template_navigation}{tensor_navigation}{phead_navigation}{agent_navigation}</nav>
<div class="shell"><aside aria-label="Primitive 数据集审查导航">{navigation}</aside><main>
<section class="overview" id="overview"><span class="eyebrow">ROBODOJO · SOURCE DATA REVIEW</span><h1>{len(task_names)} 个任务的 Primitive 数据可视化审查</h1><p>沿用 Primitive 数据集审查布局：Primitive Library、Skill summary、三泳道 Timeline、composition 起止图、指令预览与原始槽位。本页共 {len(selected)} 条 episode；所有 active 数据均展示。Reset、inactive 保留在时间轴及另一臂上下文中，双臂均为这两类的段不单独展示。</p>
<div class="metrics"><div class="metric"><b>{len(task_names)} / {len(selected)}</b>tasks / episodes</div><div class="metric"><b>{len(library)}</b>primitive types</div><div class="metric"><b>{totals["primitive_instances"]}</b>单臂 primitive 实例</div><div class="metric"><b>{totals["compositions"]}</b>双臂 composition</div></div><p>每张图：Head 在上，Left Wrist 左下，Right Wrist 右下。图像来自对应原生 HDF5。Instruction 是按槽位的预览；DS 意见附在实例下，尚未经人工确认。</p></section>
{analysis_html}<section id="library" class="library-group"><h1>Primitive Library</h1>{"".join(library_sections)}</section><section id="skill-library" class="library-group"><h1>Skill Library</h1>{"".join(skill_sections)}</section><section id="tasks" class="benchmark-section"><div class="benchmark-header"><h1>RoboDojo · {len(task_names)} Tasks</h1><span class="count">{len(selected)} episodes</span></div>{"".join(tasks)}</section></main></div>
<script>{search_script}</script></body></html>'''
    (output / "index.html").write_text(page)
    manifest = {"tasks": len(task_names), "episodes": [[s["task"], s["episode"]] for s in selected],
                "primitive_types": len(library), "skill_types": len(skill_library), **dict(totals), "assets": assets,
                "random_seed": seed, "samples_per_task": sample_size, "population_size": len(population), "source_root": rel(source), "rules_path": rel(rules),
                "physical_head_targets_sha256": phead_source_hash,
                "physical_head_review_windows": sum(len(w) for w in phead_windows.values()),
                "release": str(release) if release is not None else None,
                "release_compositions_sha256": hashlib.sha256((release/'compositions.jsonl').read_bytes()).hexdigest() if release is not None else None,
                "release_samples_sha256": hashlib.sha256((release/'samples.jsonl').read_bytes()).hexdigest() if release is not None else None, "selection": selected, "layout": "primitive_dataset_review", "human_review": "NOT_RUN"}
    manifest['review_pages'] = {name: hashlib.sha256((output/name).read_bytes()).hexdigest()
                                for name in ('index.html','phead.html') if (output/name).is_file()}
    (output / "review_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest
