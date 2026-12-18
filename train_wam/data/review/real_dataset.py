"""Piper Primitive review using the established BiCoord dataset presentation."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from html import escape
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

from awam.adapters.real import TASKS
from awam.execution.observation import build_three_camera_mosaic
from train_wam.data.native_observation import decode_camera_frame
from train_wam.data.construction.real_primitive_builder import CAMERAS
from train_wam.data.artifacts import relative, sha256, write_json
from train_wam.data.review.render import image_pair, details
from train_wam.data.review.timeline import render_timeline
import torch
import pyarrow.parquet as pq
import av
from collections import Counter
from awam.execution.observation import compose_primitive_cameras
from train_wam.data.real_dataset import RealPrimitiveWAMDataset


def e(value):
    return escape(str(value), quote=True)


def _key(record):
    return hashlib.sha256(record["source_hdf5"].encode()).hexdigest()[:20]


def _assets(job):
    record, output = job
    out = Path(output)
    key = _key(record)
    directory = out / "assets" / key
    directory.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if sha256(Path(record["source_hdf5"])) != record["materialized_sha256"]:
        raise ValueError("review source changed")
    frames = sorted(
        {f for p in record["compositions"] if p["instruction"] for f in p["interval"]}
    )
    if not frames:
        frames = [0, record["frames"] - 1]
    inventory = []
    with h5py.File(record["source_hdf5"], "r") as h:
        for frame in frames:
            path = directory / f"frame_{frame:06d}.jpg"
            views = [
                decode_camera_frame(
                    h, dict(dataset=f"/cameras/{c}", encoding="jpeg_rgb"), frame
                )
                for c in CAMERAS
            ]
            mosaic = np.asarray(build_three_camera_mosaic(*views), dtype=np.uint8)
            Image.fromarray(mosaic).save(path, quality=95)
            inventory.append(
                dict(
                    path=str(path.relative_to(out)),
                    sha256=sha256(path),
                    frame=frame,
                    source_frame=frame * record.get("source_frame_stride", 1),
                    source_sha256=record["materialized_sha256"],
                )
            )
    primitives = []
    for p in record["compositions"]:
        a, b = p["interval"]
        if b <= a:
            continue
        primitives.append(
            dict(
                start_frame=a,
                end_frame=b - 1,
                **{
                    arm: (p["lanes"].get(arm) or {}).get("primitive", "inactive")
                    for arm in ("left", "right")
                },
                **{
                    arm + "_identity": json.dumps(p["lanes"].get(arm), sort_keys=True)
                    for arm in ("left", "right")
                },
            )
        )
    timeline = directory / "timeline.png"
    render_timeline(
        timeline,
        f"Piper / {record['task']} / {record['episode']}",
        record["frames"],
        [],
        primitives,
        [],
        show_data_lane=False,
    )
    inventory.append(
        dict(
            path=str(timeline.relative_to(out)),
            sha256=sha256(timeline),
            role="primitive_timeline",
        )
    )
    return dict(
        key=key,
        images={i["frame"]: i["path"] for i in inventory if "frame" in i},
        timeline=str(timeline.relative_to(out)),
        assets=inventory,
    )


def _card(record, part, index, images, prefix=""):
    a, b = part["interval"]
    instruction = part["instruction"]
    length = max(0, b - a)
    if not instruction:
        return ""
    mapped = {f: prefix + p for f, p in images.items()}
    fps = record.get("_review_fps", 30)
    minimum = record.get("_review_minimum", 8)
    eligible = part.get("training_eligible") is not False
    windows = max(0, length - minimum + 1) if eligible else 0
    text = f"<b>frames {a}–{b}</b><p>Primitive instruction: {e(instruction)}</p>"
    for arm in ("left", "right"):
        lane = part["primitive_action"].get(arm)
        text += f"<p>{arm.title()}: <code>{e(json.dumps(lane,ensure_ascii=False)) if lane else 'inactive / controller lane'}</code></p>"
    text += f"<p>{fps} Hz · {length} 个有效 transition / {windows} 个窗口起点 · 最短 {minimum} steps</p><p>32×14 action；不足32步重复 endpoint；train 的32行均参与 action loss。</p>"
    if not eligible:
        text += "<p>源标注 training_eligible=false：仅保留时间轴与来源证据，不生成训练或验证窗口。</p>"
    text += details(
        "全量逐帧训练覆盖（无起窗间隔）",
        dict(
            observation_start_inclusive=a,
            observation_stop_exclusive=max(a, b - minimum + 1) if eligible else a,
            stride=1,
            window_count=windows,
            minimum_valid_steps=minimum,
            action_horizon=32,
            train_loss_rows=32,
            validation_metric="valid rows only",
        ),
    )
    text += details(
        "原始槽位与帧映射",
        dict(
            source_interval=part.get("source_interval"),
            source_lanes=part.get("source_lanes"),
            normalized_lanes=part["lanes"],
            source_frame_stride=record.get("source_frame_stride", 1),
        ),
    )
    return (
        f"<article id='{_key(record)}__c{index}'>"
        + image_pair(mapped, [a, b])
        + f"<div>{text}</div></article>"
    )


def _page(title, body, navigation, prefix=""):
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>{e(title)}</title><link rel='stylesheet' href='{prefix}assets/style.css'></head><body><nav class='topbar'><span class='brand'>Primitive 数据审查 · Piper</span><a href='{prefix}index.html#overview'>总览</a><a href='{prefix}index.html#library'>Primitive Library</a><a href='{prefix}index.html#skill-library'>Skill Library</a><a href='{prefix}index.html#tasks'>Tasks</a></nav><div class='shell'><aside aria-label='Primitive 数据集审查导航'>{navigation}</aside><main>{body}</main></div></body></html>"""


def select_review_episodes(episodes, per_task=3):
    """Deterministic small panel favoring distinct actions and source partitions."""
    if per_task < 1:
        raise ValueError("episodes per task must be positive")
    groups = defaultdict(list)
    for record in episodes:
        if any(p["instruction"] for p in record["compositions"]):
            groups[record["task"]].append(record)
    selected = []
    for task, rows in sorted(groups.items()):
        remaining = sorted(
            rows, key=lambda r: hashlib.sha256(r["lineage_id"].encode()).hexdigest()
        )
        seen = set()
        partitions = set()
        splits = set()

        def actions(r):
            return {
                json.dumps(p["primitive_action"], sort_keys=True)
                for p in r["compositions"]
                if p["instruction"]
            }

        for _ in range(min(per_task, len(remaining))):
            record = max(
                remaining,
                key=lambda r: (
                    len(actions(r) - seen),
                    r["source_partition"] not in partitions,
                    r["split"] not in splits,
                ),
            )
            selected.append(record)
            remaining.remove(record)
            seen.update(actions(record))
            partitions.add(record["source_partition"])
            splits.add(record["split"])
    return selected


def render(root, output, workers=8, episodes_per_task=3):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "assets").mkdir(exist_ok=True)
    (output / "tasks").mkdir(exist_ok=True)
    m = json.loads((root / "dataset_manifest.json").read_text())
    if m["schema"] != "piper-real-primitive-release/v1":
        raise ValueError("requires Piper release")
    if sha256(root / "episodes.jsonl") != m["artifacts_sha256"]["episodes.jsonl"]:
        raise ValueError("episode inventory changed")
    episodes = [json.loads(line) for line in (root / "episodes.jsonl").open()]
    task_definitions = {
        task: spec
        for task, spec in TASKS.items()
        if any(r["task"] == task for r in episodes)
    }
    total_episodes = len(episodes)
    episodes = select_review_episodes(episodes, episodes_per_task)
    for record in episodes:
        record.update(
            _review_fps=m["fps"], _review_minimum=m.get("minimum_valid_steps", 8)
        )
    style = Path(__file__).with_name("style.css")
    (output / "assets/style.css").write_bytes(style.read_bytes())
    assets = []
    materialized = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record, asset in zip(
            episodes,
            pool.map(_assets, [(r, str(output)) for r in episodes], chunksize=1),
        ):
            materialized[_key(record)] = asset
            assets.extend(asset["assets"])
            if len(materialized) % 100 == 0:
                print(
                    f"primitive cards {len(materialized)}/{len(episodes)}", flush=True
                )
    by_task = defaultdict(list)
    library = defaultdict(list)
    for r in episodes:
        by_task[r["task"]].append(r)
        for i, p in enumerate(r["compositions"]):
            if p["instruction"]:
                for name in {
                    (v or {}).get("primitive") for v in p["primitive_action"].values()
                } - {None}:
                    library[name].append((r, p, i))

    def nav(prefix=""):
        return (
            '<div class="side-group"><a class="side-title" href="'
            + prefix
            + 'index.html#library">Primitive Library</a>'
            + "".join(
                f'<a href="{prefix}index.html#primitive-{e(n)}">{e(n)}</a>'
                for n in sorted(library)
            )
            + '</div><div class="side-group"><a class="side-title" href="'
            + prefix
            + 'index.html#tasks">Real Robot · tasks</a>'
            + "".join(
                f'<a class="task-nav-item" href="{prefix}tasks/{e(t)}.html">{e(t)} · {len(by_task[t])}</a>'
                for t in task_definitions
            )
            + "</div>"
        )

    for task, definition in task_definitions.items():
        content = f'<section class="task-section"><header class="task-header"><h2>{e(task)}</h2></header><p>{e(definition["instruction"])}</p>'
        rows = by_task[task]
        for r in rows:
            asset = materialized[_key(r)]
            key = asset["key"]
            cards = "".join(
                _card(r, p, i, asset["images"], "../")
                for i, p in enumerate(r["compositions"])
            )
            video = output / "assets" / f"{key}.mp4"
            evidence = (
                f'<details><summary>完整源 episode 视频（辅助证据）</summary><video controls preload="none" width="320" src="../assets/{key}.mp4"></video></details>'
                if video.exists()
                else ""
            )
            content += (
                f'<details class="episode" id="{key}"'
                + (" open" if r is rows[0] else "")
                + f'><summary>{e(r["source_partition"])} / episode {r["episode"]} · {r["split"]}</summary><section class="episode"><h3>episode {r["episode"]}</h3><p>{e(r["lineage_id"])} · {r["frames"]} frames · {m["fps"]} Hz</p><img loading="lazy" class="timeline" src="../{asset["timeline"]}" alt="Primitive timeline">'
                + cards
                + (
                    "<p>只有 Reset / inactive，无操作训练窗口。</p>"
                    if not cards
                    else ""
                )
                + evidence
                + "</section></details>"
            )
        if not rows:
            content += '<p class="gap">无数据，占位；未生成 Primitive 样本。</p>'
        content += "</section>"
        (output / "tasks" / f"{task}.html").write_text(
            _page(task, content, nav("../"), "../")
        )
    entries = []
    for name, items in sorted(library.items()):
        selected = []
        seen = set()
        for r, p, i in items:
            if r["task"] not in seen:
                selected.append((r, p, i))
                seen.add(r["task"])
            if len(selected) >= 5:
                break
        entries.append(
            f'<section class="library-entry" id="primitive-{e(name)}"><h2>{e(name)}</h2><p>{len(items)} compositions · Included tasks: {e(", ".join(sorted({r["task"] for r,_,_ in items})))}</p>'
            + "".join(
                _card(r, p, i, materialized[_key(r)]["images"]) for r, p, i in selected
            )
            + "</section>"
        )
    tasks = "".join(
        f'<tr><td><a href="tasks/{e(t)}.html">{e(t)}</a></td><td>{len(by_task[t])}</td><td>{e(d["instruction"])}</td></tr>'
        for t, d in task_definitions.items()
    )
    body = (
        f'<section class="overview" id="overview"><span class="eyebrow">REAL ROBOT · PRIMITIVE DATA REVIEW</span><h1>Primitive 数据集可视化审查</h1><p>沿用 BiCoord 原生 Primitive 审查样式、composition 起止三相机图与双臂 Timeline。{m["fps"]} Hz · 最短{m.get("minimum_valid_steps",8)}步 · endpoint padding 全32行参与 train action loss。{total_episodes} episodes（审查页每任务最多 {episodes_per_task} 条，共 {len(episodes)} 条；训练数据保持全量） · train {m["counts"]["train"]} 窗口 · 固定验证1000窗口。人工标注验收未执行；训练状态见对应运行记录。</p></section><section id="library" class="library-group"><h1>Primitive Library</h1>'
        + "".join(entries)
        + '</section><section id="skill-library" class="library-group"><h1>Skill Library</h1><p>本版发布的是 Primitive 数据集，未构建独立 Skill 标注或 Skill 训练样本。</p></section><section id="tasks" class="benchmark-section"><h1>Real Robot · {len(task_definitions)} Tasks</h1><table><thead><tr><th>Task</th><th>Episodes</th><th>Task instruction（背景）</th></tr></thead><tbody>'
        + tasks
        + "</tbody></table></section>"
    )
    (output / "index.html").write_text(_page("Piper Primitive 数据集审查", body, nav()))
    write_json(
        output / "review_manifest.json",
        dict(
            status="PASS",
            presentation="native-bicoord-primitive-dataset-review",
            dataset=relative(root),
            dataset_manifest_sha256=sha256(root / "dataset_manifest.json"),
            episodes=total_episodes,
            reviewed_episodes=len(episodes),
            episodes_per_task=episodes_per_task,
            selection="deterministic action/source/split coverage; labeled manipulation episodes only",
            selected_lineages=[r["lineage_id"] for r in episodes],
            fps=m["fps"],
            minimum_valid_steps=m.get("minimum_valid_steps", 8),
            shared_components=["style.css", "image_pair", "render_timeline"],
            human_review="NOT_RUN",
            assets=assets,
        ),
    )
    print(relative(output / "index.html"))


def audit_sampling(root, output):
    torch.set_num_threads(4)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    fps = manifest["fps"]
    minimum = manifest.get("minimum_valid_steps", 8)
    assert fps in {15, 30} and 1 <= minimum <= 32
    episodes = [json.loads(x) for x in (root / "episodes.jsonl").open()]
    lookup = {(e["source_partition"], e["episode"]): e for e in episodes}
    image_count = state_count = 0
    command_mismatches = []
    for n, e in enumerate(episodes):
        assert sha256(Path(e["source_hdf5"])) == e["materialized_sha256"]
        if fps == 30:
            files = e["source_hashes"]
            parquet = next(Path(p) for p in files if p.endswith(".parquet"))
            for name, digest in files.items():
                assert sha256(Path(name)) == digest
            raw = pq.read_table(parquet).to_pydict()
            states = np.concatenate(
                [
                    np.asarray(raw[f"states.{arm}_arm"], np.float32)
                    for arm in ("left", "right")
                ],
                axis=1,
            )
            actions = np.concatenate(
                [
                    np.asarray(raw[f"actions.{arm}_arm"], np.float32)
                    for arm in ("left", "right")
                ],
                axis=1,
            )
            if not np.array_equal(actions[:-1], states[1:]):
                difference = np.abs(actions[:-1] - states[1:])
                recorded = e.get("vector_audit", {})
                assert manifest.get("source_selection_policy", {}).get("all_data"), e[
                    "lineage_id"
                ]
                assert recorded.get("excluded") is False, e["lineage_id"]
                assert (
                    recorded.get("resolution")
                    == "retained; supervised actual observed next state"
                ), e["lineage_id"]
                assert recorded.get("reason") == "native_next_state_action_mismatch", e[
                    "lineage_id"
                ]
                assert (
                    recorded.get("rows")
                    == np.flatnonzero(np.any(difference != 0, axis=1)).tolist()
                ), e["lineage_id"]
                assert recorded.get("max_error") == float(difference.max()), e[
                    "lineage_id"
                ]
                assert recorded.get("parquet_sha256") == sha256(parquet), e[
                    "lineage_id"
                ]
                command_mismatches.append(recorded)
            assert np.array_equal(raw["frame_index"], np.arange(len(states)))
            assert np.max(np.abs(np.diff(raw["timestamp"]) - 1 / 30)) < 1e-4
            with h5py.File(e["source_hdf5"], "r") as h:
                assert np.array_equal(h["joint_action/vector"][:], states)
                assert h.attrs["fps"] == 30
                state_count += len(states)
                for c in CAMERAS:
                    assert len(h[f"cameras/{c}"]) == len(states)
                    image_count += len(states)
        else:
            assert sha256(Path(e["parent_hdf5"])) == e["parent_materialized_sha256"]
            with h5py.File(e["source_hdf5"], "r") as dst, h5py.File(
                e["parent_hdf5"], "r"
            ) as src:
                frames = np.arange(0, e["source_frames"], 2)
                assert np.array_equal(dst["source_frame_index"][:], frames)
                assert np.array_equal(
                    dst["joint_action/vector"][:], src["joint_action/vector"][:][::2]
                )
                state_count += len(frames)
                for c in CAMERAS:
                    key = f"cameras/{c}"
                    source = src[key][:]
                    target = dst[key][:]
                    assert len(target) == len(frames)
                    for j, i in enumerate(frames):
                        assert np.array_equal(target[j], source[i]), (
                            e["lineage_id"],
                            c,
                            j,
                            int(i),
                        )
                        image_count += 1
        if (n + 1) % 100 == 0:
            print(f"Native RGB/state source audit {n+1}/{len(episodes)}", flush=True)
    representatives = {}
    counts = Counter()
    row_count = 0
    for line in (root / "samples.jsonl").open():
        row = json.loads(line)
        ref = row["target"]["action_ref"]
        valid = ref["valid_length"]
        t = row["frame_index"]
        end = row["composition_interval"][1]
        ep = lookup[row["source_partition"], row["episode"]]
        part = ep["compositions"][row["card"]]
        assert ref["start"] == t + 1 and valid == min(32, end - t)
        stride = ep.get("source_frame_stride", 1)
        interval = part.get("source_interval", part["interval"])
        assert (
            stride * t >= interval[0]
            and stride * (t + valid) <= interval[1]
            and valid >= minimum
        )
        for k, offset in enumerate(range(0, 33, 4)):
            # Video[0]=current state. Video[k] matches target[4*k-1], clipped to endpoint.
            video_source = stride * min(t + offset, end)
            if k:
                assert video_source == stride * (t + min(offset, valid))
        counts[valid] += 1
        row_count += 1
        if valid in {minimum, minimum + 1, 16, 31, 32}:
            representatives.setdefault((row["task"], valid), row["sample_id"])
    dataset = RealPrimitiveWAMDataset(
        root,
        index="train_index.jsonl",
        normalization=root / "normalization.json",
        review_only=True,
        encode_text_online=True,
        supervise_endpoint_padding=True,
    )
    wanted = set(representatives.values())
    proof = []
    # Include validation representatives using a second reader only if necessary.
    readers = [dataset]
    missing = wanted - {sid for _, sid, _ in dataset.schedule}
    if missing:
        readers.append(
            RealPrimitiveWAMDataset(
                root,
                index="validation_index.jsonl",
                normalization=root / "normalization.json",
                review_only=True,
                encode_text_online=True,
                supervise_endpoint_padding=False,
            )
        )
    for ds in readers:
        for index, (_, sid, _) in enumerate(ds.schedule):
            if sid not in wanted:
                continue
            row = ds.row(index)
            sample = ds[index]
            ep = lookup[row["source_partition"], row["episode"]]
            t = row["frame_index"]
            end = row["composition_interval"][1]
            valid = row["target"]["action_ref"]["valid_length"]
            stride = ep.get("source_frame_stride", 1)
            cameras = [[] for _ in CAMERAS]
            source_frames = [stride * min(t + o, end) for o in range(0, 33, 4)]
            with h5py.File(ep.get("parent_hdf5", ep["source_hdf5"]), "r") as src:
                state = torch.from_numpy(src["joint_action/vector"][stride * t])
                targets = np.asarray(
                    src["joint_action/vector"][
                        stride * (t + 1) : stride * (t + valid) + 1 : stride
                    ],
                    np.float32,
                )
                raw = torch.from_numpy(
                    np.concatenate(
                        [targets, np.repeat(targets[-1:], 32 - valid, axis=0)]
                    )
                )
                assert torch.equal(ds.raw_action_target(index), raw)
                assert torch.equal(
                    sample["action"], ds.normalizer.normalize_action(raw)
                )
                assert torch.equal(
                    sample["proprio"][0], ds.normalizer.normalize_proprio(state)
                )
                for i, c in enumerate(CAMERAS):
                    for f in source_frames:
                        rgb = decode_camera_frame(
                            src, dict(dataset=f"/cameras/{c}", encoding="jpeg_rgb"), f
                        )
                        cameras[i].append(
                            torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
                        )
            expected = compose_primitive_cameras([torch.stack(x) for x in cameras])
            assert torch.equal(expected, sample["video"])
            assert sample["image_is_pad"].tolist() == [
                t + o > end for o in range(0, 33, 4)
            ]
            assert (
                not sample["action_is_pad"].any()
                if ds.supervise_endpoint_padding
                else int((~sample["action_is_pad"]).sum()) == valid
            )
            proof.append(
                dict(
                    sample_id=sid,
                    valid_steps=valid,
                    video_source_frames=source_frames,
                    action_source_start=stride * (t + 1),
                    action_source_stop=stride * (t + valid),
                    tensor_max_error=0,
                )
            )
            wanted.remove(sid)
    assert not wanted
    result = dict(
        status="PASS",
        dataset=str(root),
        dataset_manifest_sha256=sha256(root / "dataset_manifest.json"),
        episodes=len(episodes),
        all_sampled_state_rows=state_count,
        all_sampled_camera_frames=image_count,
        all_windows=row_count,
        retained_source_command_mismatches=command_mismatches,
        window_valid_steps=dict(sorted(counts.items())),
        production_tensor_proofs=proof,
        temporal_mapping=f"state(t)=raw_state[{30//fps}t]; action[j]=raw_state[{30//fps}(t+j+1)]; video[k]=raw_RGB[{30//fps}min(t+4k,end)], endpoint clipped",
        camera_verification=(
            "full JPEG byte parity to parent"
            if fps == 15
            else "all source video hashes and materialized frame counts; production tensor parity"
        ),
        frame_period_seconds=1 / fps,
        video_period_seconds=4 / fps,
        padding="last valid endpoint; training all32 loss rows; video padding masks unchanged",
    )
    write_json(output, result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "production_tensor_proofs"},
            indent=2,
        )
    )


def audit_timing(path):
    data = pq.read_table(path).to_pydict()
    n = len(data["timestamp"])
    times = np.asarray(data["timestamp"], np.float64)
    row = dict(
        episode=int(path.stem.split("_")[-1]),
        frames=n,
        frame_index_gaps=np.flatnonzero(np.diff(data["frame_index"]) != 1).tolist(),
        global_index_gaps=np.flatnonzero(np.diff(data["index"]) != 1).tolist(),
        timestamp_gaps=np.flatnonzero(np.abs(np.diff(times) - 1 / 30) > 1e-4).tolist(),
        timestamp_grid_max_error=float(np.max(np.abs(times - np.arange(n) / 30))),
        mismatches=[],
        videos=[],
    )
    for arm in ("left", "right"):
        state = np.asarray(data[f"states.{arm}_arm"], np.float64)
        action = np.asarray(data[f"actions.{arm}_arm"], np.float64)
        difference = np.abs(action[:-1] - state[1:])
        for t in np.flatnonzero(np.any(difference != 0, axis=1)):
            target = action[t]
            nearest = np.max(np.abs(state - target), axis=1)
            record = dict(
                arm=arm,
                row=int(t),
                max_action_next_state_difference=float(difference[t].max()),
                expected_next_action=target.tolist(),
                current_state=state[t].tolist(),
                recorded_next_state=state[t + 1].tolist(),
                closest_state_row=int(nearest.argmin()),
                closest_state_max_difference=float(nearest.min()),
                exact_target_exists_in_state=bool(np.any(nearest == 0)),
            )
            # A missing intermediate point can lie on the observed jump. This
            # is evidence of lost temporal samples, not proof of capture cause.
            delta = state[t + 1] - state[t]
            denominator = float(delta @ delta)
            alpha = (
                float((target - state[t]) @ delta / denominator)
                if denominator
                else None
            )
            record["interpolation_fraction"] = alpha
            record["interpolation_residual"] = (
                float(np.linalg.norm(target - state[t] - alpha * delta))
                if alpha is not None
                else None
            )
            row["mismatches"].append(record)
    for camera in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
        video = (
            path.parent.parent / "preview_video" / f"{path.stem}_colors.{camera}.mp4"
        )
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            pts = []
            duplicate_pairs = []
            previous = None
            for i, frame in enumerate(container.decode(stream)):
                pts.append(
                    float(frame.pts * frame.time_base)
                    if frame.pts is not None
                    else None
                )
                image = frame.to_ndarray(format="gray")
                if previous is not None and np.array_equal(previous, image):
                    duplicate_pairs.append(i - 1)
                previous = image
            valid_pts = all(t is not None for t in pts)
            gaps = (
                np.flatnonzero(np.abs(np.diff(pts) - 1 / 30) > 1e-4).tolist()
                if valid_pts
                else None
            )
            row["videos"].append(
                dict(
                    camera=camera,
                    decoded_frames=len(pts),
                    metadata_frames=stream.frames,
                    average_rate=str(stream.average_rate),
                    frame_count_matches_parquet=len(pts) == n,
                    pts_gaps=gaps,
                    exact_duplicate_pairs=duplicate_pairs,
                )
            )
    return row
