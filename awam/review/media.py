"""Native conversation review assets, execution media and Primitive timelines."""
from __future__ import annotations

import html

import json

import re

import shutil

import subprocess

from fractions import Fraction

from pathlib import Path

from typing import Any, Iterable

from PIL import Image

from awam.contracts.common import copy_verified_file
from awam.contracts.common import ContractError, file_sha256, project_path

def _asset_source(path: str | Path, source_manifest: Path) -> Path:
    candidate = Path(path)
    options = [candidate, Path(__file__).resolve().parents[2] / candidate,
               source_manifest.parent / candidate,
               source_manifest.parent / candidate.name,
               source_manifest.parent / "assets" / candidate.name]
    for option in options:
        if option.is_file():
            return option.resolve()
    raise ContractError(f"review image is missing: {path}")

def _copy_review_asset(source: Path, target: Path) -> None:
    """Preserve unchanged resources so static-server watchers do not reload."""
    if (target.is_file() and source.stat().st_size == target.stat().st_size
            and file_sha256(source) == file_sha256(target)):
        return
    copy_verified_file(source, target)

def _copy_image(source: Path, target: Path) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    _copy_review_asset(source, target)
    with Image.open(target) as image:
        width, height = image.size
    return {"path": project_path(target), "source": project_path(source),
            "sha256": file_sha256(target),
            "width": width, "height": height}

def _copy_review_views(images: dict[str, Any], source_manifest: Path,
                       assets: Path, stem: str,
                       asset_records: list[dict[str, Any]]) -> str | None:
    """Render Head with synchronized Left/Right Wrist evidence below it."""
    required = ("head", "left_wrist", "right_wrist")
    if not all(images.get(view) for view in required):
        return None
    sources = {view: _asset_source(images[view], source_manifest)
               for view in required}
    names = {}
    for view in required:
        name = f"{stem}_{view}.png"
        record = _copy_image(sources[view], assets / name)
        record["evidence_role"] = f"primitive_step_{view}_camera"
        asset_records.append(record)
        names[view] = name
    return (
        '<div class="step-views">'
        '<figure class="main-view"><div class="camera-frame">'
        f'<img src="assets/{names["head"]}">'
        '<figcaption>Head Cam</figcaption></div></figure>'
        '<div class="support-views">'
        '<figure><div class="camera-frame">'
        f'<img src="assets/{names["left_wrist"]}"><figcaption>Left Wrist Cam</figcaption></div></figure>'
        '<figure><div class="camera-frame">'
        f'<img src="assets/{names["right_wrist"]}"><figcaption>Right Wrist Cam</figcaption></div></figure>'
        '</div></div>')

def _copy_video(source: Path, target: Path,
                metadata: dict[str, Any]) -> dict[str, Any]:
    """Copy a hash-bound execution video into the self-contained review."""
    expected = metadata.get("sha256")
    actual = file_sha256(source)
    if expected and expected != actual:
        raise ContractError(
            f"execution video hash mismatch: {actual!r} != {expected!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Native RoboDojo recordings use mp4v/MPEG-4 Part 2, unsupported by many
    # browsers. Derive a H.264 review asset; preserve the original recording.
    probe = {}
    if shutil.which("ffprobe"):
        info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                               "-show_streams", "-of", "json", str(source)],
                              capture_output=True, text=True)
        if info.returncode == 0:
            probe = (json.loads(info.stdout).get("streams") or [{}])[0]
    if probe.get("codec_name") == "mpeg4" and shutil.which("ffmpeg"):
        stamp = target.with_suffix('.source.sha256')
        if not (target.is_file() and stamp.is_file() and stamp.read_text() == actual + '\n' + file_sha256(target)):
            temporary = target.with_name(target.stem + '.tmp.mp4')
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
                            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                            "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(temporary)], check=True, capture_output=True)
            temporary.replace(target)
            stamp.write_text(actual + '\n' + file_sha256(target))
    else:
        _copy_review_asset(source, target)
    return {
        "path": project_path(target), "source": project_path(source),
        "sha256": file_sha256(target), "source_sha256": actual,
        "evidence_role": f'awam_execution_{str(metadata.get("camera") or "head_camera")}_video',
        "camera": str(metadata.get("camera") or "head_camera"),
        "fps": float(metadata.get("fps") or Fraction(probe.get("avg_frame_rate") or "0")),
        "frame_count": int(metadata.get("frame_count") or probe.get("nb_frames") or 0),
        "width": int(metadata.get("width") or probe.get("width") or 0),
        "height": int(metadata.get("height") or probe.get("height") or 0),
    }

_TIMELINE_LAYOUT_SCRIPT = """
<script>
(() => {
  const layout = board => {
    const weights = JSON.parse(board.dataset.weights || "[]");
    if (!weights.length) return;
    const lanes = [...board.querySelectorAll(".lane")];
    const axis = board.querySelector(".axis");
    const labelWidth = board.querySelector(".lane-label")?.getBoundingClientRect().width || 145;
    const columnGap = Number.parseFloat(getComputedStyle(board).columnGap) || 9;
    const wrapperStyle = getComputedStyle(board.parentElement);
    const wrapperPadding = (Number.parseFloat(wrapperStyle.paddingLeft) || 0)
      + (Number.parseFloat(wrapperStyle.paddingRight) || 0);
    // clientWidth includes the wrapper padding.  Subtract it here; otherwise
    // the final timeline column and terminal tick are clipped by exactly the
    // right-hand padding width.
    const viewport = Math.max(1, board.parentElement.clientWidth - wrapperPadding
      - labelWidth - columnGap);
    const totalWeight = weights.reduce((a, b) => a + b, 0) || 1;
    const widths = weights.map(weight => Math.max(8, viewport * weight / totalWeight));
    // Paired GT/Pred boards opt into one strict pixels-per-step scale. Text is
    // truncated there instead of independently widening one board and silently
    // destroying cross-board alignment.
    if (!board.closest("[data-shared-timeline]"))
      board.querySelectorAll(".segment").forEach(segment => {
        const start = Number(segment.dataset.start) - 1;
        const end = Number(segment.dataset.end) - 1;
        const required = segment.querySelector("b").scrollWidth + 12;
        const current = widths.slice(start, end).reduce((a, b) => a + b, 0);
        if (required > current) {
          const spanWeight = weights.slice(start, end).reduce((a, b) => a + b, 0) || 1;
          for (let i = start; i < end; i += 1)
            widths[i] += (required - current) * weights[i] / spanWeight;
        }
      });
    const minimum = widths.reduce((a, b) => a + b, 0);
    if (minimum < viewport)
      widths.forEach((_, i) => widths[i] += (viewport - minimum) * weights[i] / totalWeight);
    const template = widths.map(width => `${Math.ceil(width)}px`).join(" ");
    lanes.forEach(lane => { lane.style.gridTemplateColumns = template; });
    axis.style.width = `${widths.reduce((a, b) => a + b, 0)}px`;
    let offset = 0;
    axis.querySelectorAll(".tick").forEach((tick, index) => {
      tick.style.left = `${offset}px`;
      if (index < widths.length) offset += widths[index];
    });
  };
  const layoutAll = () => document.querySelectorAll(".timeline-grid[data-weights]").forEach(layout);
  layoutAll();
  new ResizeObserver(layoutAll).observe(document.body);
})();
</script>
"""

def _skill_name(row: dict[str, Any]) -> str | None:
    """Return an evidence-backed Skill class without using instruction prose."""
    step = row.get("released_step") or {}
    explicit = row.get("skill_name") or step.get("skill_name")
    if explicit:
        return str(explicit)
    skill_id = row.get("skill_id") or step.get("skill_id")
    if not skill_id:
        return None
    slot = str(skill_id).rstrip("/").rsplit("/", 1)[-1]
    return re.sub(r"_\d+$", "", slot) or None

def _segments(rows: Iterable[dict[str, Any]], *, gt: bool) -> str:
    rows = list(rows)
    if not rows:
        return '<div class="gap">Timeline unavailable.</div>'
    if not gt:
        chunk_rows: list[dict[str, Any]] = []
        for tool_index, row in enumerate(rows, 1):
            chunks = row.get("chunks") or []
            counts = [int(chunk.get("executed_rows") or
                          len(chunk.get("executed_action_ids") or []))
                      for chunk in chunks]
            if not counts:
                chunk_rows.append(row)
                continue
            for chunk_index, count in enumerate(counts, 1):
                chunk_row = dict(row)
                chunk_row["executed_steps"] = count
                chunk_row["executed_action_steps"] = count
                chunk_row["executed_rows"] = count
                chunk_row["wam_chunk_index"] = chunk_index
                chunk_row["tool_call_index"] = tool_index
                chunk_row["condition"] = (
                    f'{row.get("condition") or ""} · WAM chunk {chunk_index} · '
                    f'{count} executed actions')
                chunk_rows.append(chunk_row)
        rows = chunk_rows
    weights = []
    for row in rows:
        interval = row.get("source_interval") or [0, 0]
        weight = (max(1, int(row.get("timeline_weight") or
                             (int(interval[1]) - int(interval[0]) + 1)))
                  if gt else max(
            0, int(row.get("recorded_steps") or row.get("executed_steps") or row.get("executed_rows") or
                   row.get("executed_action_steps") or 0)))
        weights.append(weight)
    # Preserve the actual action-axis geometry. Only a genuine zero-action tool
    # event needs a small visual slot so it remains inspectable; a normal
    # 28-action WAM call is real execution, not a 32-action placeholder.
    display_weights = weights if gt else [weight if weight > 0 else 32 for weight in weights]
    def value(row: dict[str, Any], lane: str) -> str:
        # Released v9 review records expose left/right directly, while online
        # executions and v10 bindings keep them below released_step.
        step = row.get("released_step") or row
        if lane == "skill":
            if row.get("kind") == "timeline_padding":
                return "—"
            if row.get("kind") in {"recovery", "recover", "reset", "switch_arm"}:
                return "Auxiliary Tool"
            name = str(_skill_name(row) or "Unbound Skill")
            name = name.replace("_", " ")
            return name[:1].upper() + name[1:]
        if lane == "recovery":
            if row.get("kind") in {"recovery", "recover"}:
                return "Recover"
            if row.get("kind") == "reset":
                return "Reset"
            return "—"
        if lane == "switch_arm":
            return "Switch Arm" if row.get("kind") == "switch_arm" else "—"
        if lane in {"left", "right"} and (
                row.get("kind") == "reset" or
                (isinstance(step.get(lane), dict) and
                 step[lane].get("primitive") == "Reset") or any(
                    isinstance(step.get(side), dict) and
                    step[side].get("primitive") == "Reset"
                    for side in ("both", "dual_arm"))):
            return "Reset"
        if lane in {"left", "right"} and (
                row.get("kind") == "observe" or
                (isinstance(step.get(lane), dict) and
                 step[lane].get("primitive") == "Observe") or any(
                    isinstance(step.get(side), dict) and
                    step[side].get("primitive") == "Observe"
                    for side in ("both", "dual_arm"))):
            return "Obs"
        arm = step.get(lane)
        if arm:
            primitive = str(arm.get("primitive") or "Unknown")
            return "PPlace" if primitive == "place_precise" else primitive
        if row.get("kind") == "recovery" and lane in row.get("affected_lanes", []):
            return "Recover"
        return "—"

    def blocks(lane: str) -> str:
        entries: list[tuple[str, int, int, str, int]] = []
        column = 1
        for index, (row, weight, display_weight) in enumerate(
                zip(rows, weights, display_weights), 1):
            label = value(row, lane)
            if lane == "action":
                label = "—" if row.get("kind") == "timeline_padding" else str(weight)
            condition = str(row.get("released_wam_condition") if gt else
                            row.get("condition") or "")
            if lane == "skill" and entries and entries[-1][0] == label and weight:
                old_label, start, end, old_condition, old_index = entries[-1]
                entries[-1] = (old_label, start, column + 1,
                               old_condition or condition, old_index)
            else:
                entries.append((label, column, column + 1, condition, index))
            column += 1
        rendered = []
        for label, start, end, condition, index in entries:
            inactive = " inactive" if label == "—" else ""
            rendered.append(
                f'<div class="segment {"skill" if lane == "skill" else "action" if lane == "action" else "primitive"}{inactive}" '
                f'data-start="{start}" data-end="{end}" '
                f'style="grid-column:{start}/{end}" title="{html.escape(condition)}">'
                f'<b>{html.escape(label)}</b></div>')
        return "".join(rendered)

    lane_specs = [("skill", "Skill"), ("left", "Primitive Left"),
                  ("right", "Primitive Right")]
    if not gt:
        lane_specs.append(("recovery", "Recovery Tool"))
    lane_specs.append(("action", "Action Step"))
    lanes = "".join(
        f'<div class="lane-label">{label}</div><div class="lane">{blocks(key)}</div>'
        for key, label in lane_specs)
    actual_cumulative = [0]
    display_cumulative = [0]
    for weight, display_weight in zip(weights, display_weights):
        actual_cumulative.append(actual_cumulative[-1] + weight)
        display_cumulative.append(display_cumulative[-1] + display_weight)
    if gt and all('annotation_end_frame' in row for row in rows):
        actual_cumulative = [int(rows[0]['source_interval'][0])] + [
            int(row['annotation_end_frame']) for row in rows]
    ticks = "".join(
        f'<span class="tick" data-boundary="{index}">{actual_value}</span>'
        for index, actual_value in enumerate(actual_cumulative))
    weight_data = html.escape(json.dumps(display_weights), quote=True)
    return (f'<div class="timeline-wrap"><div class="timeline timeline-grid" '
            f'data-weights="{weight_data}">{lanes}'
            f'<div class="lane-label" aria-label="Time Step"></div>'
            f'<div class="axis">{ticks}</div></div></div>')

def execution_instruction(command: dict, audits: list[dict]) -> str | None:
    """Join private instructions by complete operation arguments, never by row count."""
    def lanes(value):
        return {side: {key: item for key, item in value[side].items() if item is not None}
                for side in ('left', 'right', 'dual_arm')
                if isinstance(value.get(side), dict)}
    requested = lanes(command)
    if not requested:
        return None
    instructions = {row['canonical_instruction'] for row in audits
                    if row.get('canonical_instruction') and lanes(row.get('requested_primitive') or {}) == requested}
    return next(iter(instructions)) if len(instructions) == 1 else None


def _ordered_actions(run: dict[str, Any]) -> list[dict[str, Any]]:
    executions = iter(run.get("executions") or [])
    recoveries = iter(run.get("analytic_recoveries") or [])
    actions = []
    tool_trace = run.get("tool_trace") or []
    if tool_trace:
        for event in tool_trace:
            command = event.get("command") or {}
            name = command.get("action")
            if name == "execute_primitive":
                row = dict(next(executions, {}))
                if row:
                    row["kind"] = "primitive"
                    actions.append(row)
            elif name in {"recover", "recover_primitive", "switch_arm"}:
                # switch_arm executes a real alternate-arm Grasp and therefore
                # owns one execution record; consume it here to preserve trace
                # alignment while retaining its instruction/images for review.
                result = (dict(next(executions, {}))
                          if name == "switch_arm" else {})
                result.update(event.get("result") or {})
                result.update(
                    state_step_idx=event.get("step_idx"),
                    kind="recovery" if name in {"recover", "recover_primitive"}
                    else "switch_arm",
                    primitive="Recover" if name in {"recover", "recover_primitive"}
                    else "Switch Arm",
                    condition=(result.get("condition") or result.get("strategy")
                               or (result.get("robot_motion_summary") or {}).get("strategy")
                               or name.replace("_", " ")),
                    affected_lanes=result.get("affected_lanes") or [])
                actions.append(result)
        actions.extend(dict(row, kind="primitive") for row in executions)
        return actions
    decisions = [row for row in run.get("planner_trace") or []
                 if row.get("decision") in {"execute_primitive", "recover_primitive"}]
    if not decisions:
        return [dict(row, kind="primitive") for row in run.get("executions") or []]
    for decision in decisions:
        if decision["decision"] == "recover_primitive":
            row = dict(next(recoveries, {}))
            if row:
                row.update(kind="recovery", primitive="Recover",
                           condition=row.get("strategy") or "registered recovery")
                actions.append(row)
        else:
            row = dict(next(executions, {}))
            if row:
                row["kind"] = "primitive"
                actions.append(row)
    actions.extend(dict(row, kind="primitive") for row in executions)
    actions.extend(dict(row, kind="recovery", primitive="Recover",
                        condition=row.get("strategy") or "registered recovery")
                   for row in recoveries)
    return actions

def _camera_path(observation: dict[str, Any], source_manifest: Path) -> Path | None:
    camera = (observation.get("cameras") or {}).get("head_camera") or {}
    if not camera.get("path"):
        return None
    try:
        return _asset_source(camera["path"], source_manifest)
    except ContractError:
        return None

def _execution_visual_steps(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand recorded chunks without substituting neighboring observations."""
    visual_steps = []
    for tool_index, action in enumerate(actions, 1):
        if action.get("kind") not in {"primitive", "recovery", "switch_arm"}:
            continue
        chunks = action.get("chunks") or []
        if not chunks:
            step = dict(action)
            step["tool_call_index"] = tool_index
            visual_steps.append(step)
            continue
        for chunk_index, chunk in enumerate(chunks, 1):
            step = dict(action)
            executed = int(chunk.get("executed_rows") or
                           len(chunk.get("executed_action_ids") or []))
            final_images = chunk.get("final_images") or {}
            # Full AWAM records the post-tool observation on the execution;
            # GT-step evaluation may record it on each chunk.  The last chunk
            # owns the execution-level final observation when no chunk-local
            # image is present.
            if not final_images and chunk_index == len(chunks):
                final_images = action.get("final_images") or {}
            step.update(
                images=chunk.get("images") or {},
                final_images=final_images,
                action_heatmap=chunk.get("action_heatmap"),
                executed_steps=executed,
                wam_chunk_index=chunk_index,
                wam_chunk_count=len(chunks),
                tool_call_index=tool_index)
            visual_steps.append(step)
    return visual_steps

def _physical_head_captions(run, source_manifest):
    """Join diagnostics to native states by persisted action step, never card order."""
    specification = run.get("physical_head_diagnostics")
    if not specification:
        return {}
    trace = _asset_source(specification["path"], source_manifest)
    if file_sha256(trace) != specification["sha256"]:
        raise ContractError("Physical Head diagnostic trace hash mismatch")
    predictions = {}
    records = {}
    decisions = {}
    review_spec = run.get("physical_head_reviews")
    if review_spec:
        review_path = _asset_source(review_spec["path"], source_manifest)
        if file_sha256(review_path) != review_spec["sha256"]:
            raise ContractError("Physical Head review trace hash mismatch")
        for line in review_path.read_text().splitlines():
            review = json.loads(line)
            index = review["diagnostic"]["call_index"]
            if index in decisions or review["decision"] not in {"pass", "reject", "uncertain"}:
                raise ContractError("Ambiguous Physical Head review decision")
            decisions[index] = review
    for line in trace.read_text().splitlines():
        row = json.loads(line)
        index = row["call_index"]
        if (
            index in predictions
            or type(row.get("prediction_controls_execution")) is not bool
        ):
            raise ContractError("ambiguous or non-diagnostic Physical Head record")
        if row["prediction_controls_execution"]:
            review = decisions.get(index)
            if review is None or review["diagnostic"] != row:
                raise ContractError("Physical Head forecast lacks its review binding")
        predictions[index] = row["prediction"]
        records[index] = row
    gt_spec = run.get("physical_head_ground_truth")
    if gt_spec:
        gt_path = _asset_source(gt_spec["path"], source_manifest)
        if file_sha256(gt_path) != gt_spec["sha256"]:
            raise ContractError("Physical Head GT trace hash mismatch")
        seen = set()
        for line in gt_path.read_text().splitlines():
            row = json.loads(line)
            diagnostic = row["context"].get("diagnostic") or {}
            index = diagnostic.get("call_index")
            if index is None:
                continue
            if index in seen or index not in predictions:
                raise ContractError("Physical Head GT invocation binding mismatch")
            seen.add(index)
            if row.get("prediction") != predictions[index]:
                raise ContractError("Physical Head GT prediction identity mismatch")
            predictions[index] = {
                **predictions[index],
                "_gt": {"target": row["target"], "mask": row["mask"]},
            }
    receipts = source_manifest.parent / "actions" / "execution.jsonl"
    by_step = {}
    if not receipts.is_file():
        return by_step
    for line in receipts.read_text().splitlines():
        receipt = json.loads(line)
        chunk = receipt.get("chunk", "")
        if not chunk.startswith("chunk_"):
            continue
        diagnostic = receipt.get("physical_head_diagnostic")
        index = diagnostic["call_index"] if diagnostic else int(Path(chunk).stem.removeprefix("chunk_"))
        step = receipt["action_step"]
        if step in by_step or index not in predictions:
            raise ContractError("Physical Head execution binding mismatch")
        if diagnostic is not None and diagnostic != records[index]:
            raise ContractError("Physical Head executed diagnostic identity mismatch")
        if records[index]["prediction_controls_execution"] and (
            diagnostic is None or decisions[index]["decision"] != "pass"
        ):
            raise ContractError("Unaccepted Physical Head forecast cannot label execution")
        if "executed_rows" in receipt and receipt["executed_rows"] <= 0:
            continue
        by_step[step] = predictions[index]
    return by_step


def _physical_head_caption(prediction):
    if prediction is None:
        return "PHead: —"
    fields = [
        ("S", "success"),
        ("I", "intermediate"),
        ("F", "failure"),
        ("C", "forbidden_collision"),
        ("R", "interaction_formed"),
    ]
    caption = "PHead: " + " · ".join(
        label + "=" + ("?" if prediction.get(key) is None else f"{prediction[key]:.2f}")
        for label, key in fields
    )
    gt = prediction.get("_gt")
    if gt:
        caption += " | GT: " + "/".join(
            str(int(value)) if known else "?"
            for value, known in zip(gt["target"], gt["mask"])
        )
    return caption


def render_execution_media(run: dict[str, Any], source_manifest: Path,
                           destination: Path, *,
                           visual_steps: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Render reusable observation cards and video, without a report document."""
    head_by_action_step = _physical_head_captions(run, source_manifest)
    strict_media = run.get("review_media_contract") == "complete_images_and_video/v1"
    if visual_steps is None:
        visual_steps = _execution_visual_steps(_ordered_actions(run))
    # Native RPent persists synchronized camera triplets per state, independent
    # of the optional WAM execution-record format used by the offline renderer.
    state_root = source_manifest.parent / "loop" / "states"
    states_path = state_root / "states.json"
    if run.get('benchmark') == 'robodojo' and states_path.is_file():
        state_rows = json.loads(states_path.read_text()).get('steps', [])
        def state_views(row):
            step = row.get('step_idx')
            return {view: str((state_root / f'{view}_rgb.png' / f'{step:02d}.png').resolve())
                    for view in ('head', 'left_wrist', 'right_wrist')
                    if isinstance(step, int) and
                    (state_root / f'{view}_rgb.png' / f'{step:02d}.png').is_file()}
        if not run.get('initial_images') and state_rows:
            run = {**run, 'initial_images': state_views(state_rows[0])}
        if not visual_steps:
            audit_path = state_root / 'execution_audits.jsonl'
            audits = [json.loads(line) for line in audit_path.read_text().splitlines()
                      if line.strip()] if audit_path.is_file() else []
            visual_steps = []
            for row in state_rows[1:]:
                command = row.get('command') or {}
                result = row.get('result') or {}
                count = int(result.get('executed_rows') or result.get('executed_action_steps') or 0)
                lanes = [v for v in command.values() if isinstance(v, dict)]
                wam = any(v.get('primitive') not in {'Reset', 'Recover', 'Observe'} for v in lanes)
                instruction = result.get('canonical_instruction') or execution_instruction(command, audits)
                if not instruction:
                    instruction = ('; '.join(f"{side}: {lane['primitive']}" for side, lane in command.items()
                                   if isinstance(lane, dict) and lane.get('primitive'))
                                   if not wam else 'GAP · actual WAM instruction was not recorded')
                if state_views(row):
                    visual_steps.append(dict(kind='primitive', state_step_idx=row['step_idx'],
                                             tool_call_index=row['step_idx'], final_images=state_views(row),
                                             condition=instruction, executed_steps=count,
                                             physical_head=head_by_action_step.get((row.get('state') or {}).get('action_step'))))
    observations = run.get("planner_observations") or []
    destination.mkdir(parents=True, exist_ok=True)
    assets = destination / "assets"
    asset_records = []

    steps = []
    initial = None
    initial_images = run.get("initial_images") or {}
    initial_html = _copy_review_views(
        initial_images, source_manifest, assets, "step_00_initial", asset_records)
    if strict_media and initial_html is None:
        raise ContractError("strict review media contract: initial three-camera images missing")
    if initial_html is None:
        initial_mosaic = initial_images.get("mosaic")
        if initial_mosaic:
            try:
                initial = _asset_source(initial_mosaic, source_manifest)
            except ContractError:
                initial = None
        if initial is None and observations:
            initial = _camera_path(observations[0], source_manifest)
        if initial:
            record = _copy_image(initial, assets / "step_00_initial.png")
            asset_records.append(record)
            initial_html = '<img src="assets/step_00_initial.png">'
    if initial_html:
        steps.append(f'<article class="step" id="step-0">{initial_html}'
                     '<div class="step-caption"><b>Step 0 · Initial Observation</b>'
                     '<p>PrimitiveWAM has not executed yet.</p></div></article>')

    video_record = None
    video_html = ('<div class="execution-video"><div class="video-unavailable">Obs · ' +
                  html.escape(str(run.get('video_evidence_gap') or 'Video unavailable.')) + '</div></div>')
    execution_video = run.get("execution_video") or {}
    if execution_video.get("path"):
        video_source = _asset_source(execution_video["path"], source_manifest)
        camera_slug = "".join(
            char if char.isalnum() or char == "_" else "_"
            for char in str(execution_video.get("camera") or "head_camera"))
        video_name = f"awam_execution_{camera_slug}.mp4"
        video_record = _copy_video(
            video_source, assets / video_name, execution_video)
        asset_records.append(video_record)
        duration = (video_record["frame_count"] / video_record["fps"]
                    if video_record["fps"] else 0.0)
        video_html = (
            '<div class="execution-video">'
            '<video controls preload="metadata" playsinline '
            f'src="assets/{html.escape(video_name)}">'
            'Video playback is not supported by this browser.</video><small>'
            f'Obs · {html.escape(video_record["camera"])} · '
            f'{video_record["frame_count"]} frames · '
            f'{video_record["fps"]:g} fps · {duration:.1f} s · '
            f'{video_record["width"]}×{video_record["height"]}'
            '</small></div>')
    comparison_summary = run.get("prediction_comparison_video") or run.get("wam_prediction_video")
    if comparison_summary:
        name = "infer_vs_recorded_gt_continuous.mp4" if run.get('recorded_wam_inference') else "infer_vs_online_gt_continuous.mp4"
        record = _copy_video(_asset_source(comparison_summary["path"], source_manifest),
                             assets / name, comparison_summary)
        record["evidence_role"] = comparison_summary.get('evidence_role', "prediction_vs_online_gt_montage")
        asset_records.append(record)
        comparison_label = 'Pred / Recorded GT' if run.get('recorded_wam_inference') else '预测 + 真实执行'
        video_html += ('<div class="execution-video"><video controls preload="metadata" playsinline '
                       f'src="assets/{name}"></video><small>{comparison_label}</small></div>')
    else:
        gap = ('已记录逐块预测；未生成与真实执行的对齐对比。'
               if run.get('physical_head_diagnostics') else
               '预测 + 真实执行 · GAP：本轮未记录预测帧，无法生成对比视频。')
        video_html += '<div class="execution-video"><div class="video-unavailable">' + gap + '</div></div>'
    video_html = '<div class="execution-video-row">' + video_html + '</div>'
    # Online video recording is opt-in. Missing video is an explicit evidence
    # gap, not a reason to hide the persisted conversation and camera frames.
    phead_title = "S: success; I: intermediate; F: failure; C: forbidden collision; R: interaction formed; ?: unknown. "
    phead_title += ("Feedback enabled; predictions are not observations."
                    if (run.get("physical_head_diagnostics") or {}).get("controls_execution")
                    else "Diagnostic only.")
    for index, execution in enumerate(visual_steps, 1):
        image_source = None
        final_images = execution.get("final_images") or {}
        if not final_images and execution.get("kind") == "recovery":
            # RPent saves each action's triplet under its exact state step.
            # Recovery has no WAM execution record; do not borrow an adjacent
            # Primitive image or use the display-card index as a state index.
            state_step = execution.get("state_step_idx")
            if isinstance(state_step, int):
                state_root = source_manifest.parent / "loop" / "states"
                recovered = {view: state_root / f"{view}_rgb.png" /
                             f"{state_step:02d}.png" for view in
                             ("head", "left_wrist", "right_wrist")}
                if all(path.is_file() for path in recovered.values()):
                    final_images = {view: str(path.resolve())
                                    for view, path in recovered.items()}
        image_html = _copy_review_views(
            final_images, source_manifest, assets, f"step_{index:02d}_after",
            asset_records)
        # An interrupted/rejected final action may have no post-call cameras.
        # Keep its gap visible instead of dropping the entire episode review.
        if image_html is None:
            mosaic = final_images.get("mosaic")
            if mosaic and not strict_media:
                try:
                    image_source = _asset_source(mosaic, source_manifest)
                except ContractError:
                    image_source = None
            if not strict_media and image_source is None and index < len(observations):
                image_source = _camera_path(observations[index], source_manifest)
            image_html = '<div class="gap">NOT_RUN：缺少该步执行后图像</div>'
            if image_source:
                name = f"step_{index:02d}_after.png"
                record = _copy_image(image_source, assets / name)
                asset_records.append(record)
                image_html = f'<img src="assets/{name}">'
        kind = str(execution.get("kind") or "primitive")
        instruction = str(execution.get("condition") or
                          (execution.get("robot_motion_summary") or {}).get("strategy") or
                          "未记录")
        heading = ("Recovery Instruction" if kind == "recovery" else
                   "Switch Arm Instruction" if kind == "switch_arm" else
                   "Primitive Instruction")
        tool_call_index = int(execution.get("tool_call_index") or index)
        chunk_index = execution.get("wam_chunk_index")
        execution_label = f"Planner Tool Call {tool_call_index}"
        if chunk_index is not None and int(execution.get("wam_chunk_count") or 0) > 1:
            execution_label += f" · WAM Chunk {int(chunk_index)}"
        steps.append(f'<article class="step" id="step-{index}">{image_html}'
                     '<div class="step-caption">'
                     f'<b>{html.escape(execution_label)} · {html.escape(heading)}</b>'
                     f'<p>{html.escape(instruction)}</p>'
                     + (f'<p class="phead-result" title="{html.escape(phead_title)}">{html.escape(_physical_head_caption(execution.get("physical_head")))}</p>'
                        if run.get('physical_head_diagnostics') else '') +
                     '</div></article>')

    return {"steps": steps, "video_html": video_html, "video": video_record,
            "assets": asset_records, "visual_step_count": len(visual_steps)}
