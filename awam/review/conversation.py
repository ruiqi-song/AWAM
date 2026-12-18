"""Render persisted full-episode evidence as the frozen RPent Conversation Review."""

from __future__ import annotations
from awam.planner.primitives import display_action_lanes, lane_modifier_fields


import hashlib
import html
import json
import keyword
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from awam.review.media import (
    _TIMELINE_LAYOUT_SCRIPT,
    _segments,
    render_execution_media,
    _copy_review_asset,
    execution_instruction,
    _asset_source,
)
from awam.contracts.common import file_sha256 as _sha256

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ONLINE_GT_REPLAY = _PROJECT_ROOT / "data/datasets/awam_planner/bicoord_rpent_EV"
_WAM11_ANNOTATIONS = _PROJECT_ROOT / "data/datasets/primitivewam_11/annotations"
RPENT_CONVERSATION_REVIEW_NAME = "RPent Conversation Review"
RPENT_CONVERSATION_PRESENTATION_CONTRACT = "awam-online-rpent-chat-review-v1"
RPENT_CONVERSATION_COLLECTION_SCHEMA = "awam-online-rpent-chat-collection/v1"

_RPENT_STYLE = """
:root{--bg:#fff;--side:#171717;--line:#e6e6e6;--text:#202123;--muted:#6b6f76;--soft:#f7f7f8;--input:#e9f3ff;--output:#f2f7f4}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 ui-sans-serif,system-ui}.episodes{position:fixed;left:0;top:0;bottom:0;width:250px;background:var(--side);color:#fff;padding:12px;overflow:auto;z-index:5}.episodes h1,.nodes h1{font-size:15px;margin:8px}.episode{display:block;margin-top:8px;padding:11px;border-radius:8px;background:#242424;color:#fff;text-decoration:none;-webkit-user-select:text;user-select:text}.episode.active{background:#3b3b3b;box-shadow:inset 3px 0 #82b6ff}.episode span,.episode small{display:block;-webkit-user-select:text;user-select:text}.episode small{color:#aaa;font-size:11px;margin-top:4px}.nodes{position:fixed;right:0;top:0;bottom:0;width:230px;background:#fafafa;border-left:1px solid var(--line);padding:12px 9px;overflow:auto;z-index:4}.nodes a{display:block;padding:7px 8px;color:#444;text-decoration:none;border-radius:6px;font-size:11px}.nodes a:hover{background:#eceef1}.nodes b,.nodes span{display:block}.nodes b{color:#444;font-size:11px}.nodes span{color:#777;font-size:10px;overflow-wrap:anywhere}main{margin-left:250px;margin-right:230px}.page{padding:18px 30px;width:100%;border-bottom:1px solid var(--line);scroll-margin-top:8px}.system-page{background:#fff}.bootstrap-block{width:82%;min-width:0;margin:0 auto 12px 0;padding:12px 14px;background:var(--input);border:1px solid #d3e5f6;border-radius:12px}.notice{font-size:10px;color:#756630;background:#fff8db;padding:6px;border-radius:5px}.flow-step{max-width:1240px;margin:0 auto;padding:22px 30px}.step-label{margin-bottom:7px;color:#757b83;font-size:11px;font-weight:700;letter-spacing:.04em;text-transform:uppercase}.stage{width:82%;padding:13px 15px;border:1px solid var(--line);border-radius:12px;text-align:left}.stage h3{margin:0 0 8px;font-size:14px}.stage h4{margin:10px 0 3px;color:#68717c;font-size:10px;text-transform:uppercase;letter-spacing:.04em}.qwen-input{margin:0 auto 0 0;background:#eef6ff;border-color:#d3e5f6}.assistant-decision{margin:0 auto 0 0;background:#f7f2ff;border-color:#dfd2f1}.qwen-output{margin:0 0 0 auto;background:#f2f7f4;border-color:#d9e7df}.decision-field+.decision-field{margin-top:10px;padding-top:10px;border-top:1px solid #e3d9ee}.decision-field p{margin:0;white-space:pre-wrap}.contract-result{width:82%;margin:12px 0 0 auto;padding:11px 14px;border:1px solid #e2e2e2;border-radius:10px;background:#fafafa}.contract-result h3{margin:0 0 8px}.contract-result p{margin:7px 0 0;color:var(--muted);font-size:10px}.flow-arrow{height:24px;text-align:center;color:#8d949c;font-size:17px;line-height:24px}.truth-note{margin:0 0 8px;padding:6px 8px;border-radius:5px;background:#fff8db;color:#6d5e2b;font-size:10px}.message-summary{padding:9px 10px;border-radius:7px;background:#fff9;color:#33465a}.tool-call{display:block;margin:8px 0 0;padding:9px 10px;background:#deeee4;border:1px solid #c9dfd1;border-radius:7px;color:#244b32}.verdicts{display:flex;justify-content:flex-start;gap:7px;flex-wrap:wrap}.verdict{min-width:120px;padding:6px 9px;border-radius:7px;background:#f0f1f2;border:1px solid #ddd}.verdict small,.verdict b{display:block}.verdict small{font-size:9px;color:#666}.verdict b{font-size:11px}.verdict.ok{background:#e7f6ec;border-color:#72c58f;color:#176238}.verdict.bad{background:#fff0f0;border-color:#e18484;color:#9a2929}.verdict.muted{color:#777}.cameras{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(92px,1fr);grid-template-rows:1fr;gap:5px;margin-top:8px;overflow-x:auto;padding-bottom:3px}.cameras figure{margin:0;min-width:0;background:#111;border-radius:5px;overflow:hidden}.cameras img{width:100%;display:block;aspect-ratio:4/3;max-height:112px;object-fit:contain}.cameras figcaption{background:#30343b;color:#dfe3e8;text-align:center;font-size:8px;padding:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}details{margin:8px 0}summary{cursor:pointer;color:#385a86;font-size:11px}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:300px;overflow:auto;background:#fff9;padding:9px;border-radius:7px;font:11px/1.45 ui-monospace,monospace}.system-text{max-height:none;overflow:visible}.nodes a.primitive-nav{padding:8px;color:#3f454c;font-weight:650}.nodes a.primitive-nav span{color:#3f454c;font-size:11px}.episode-timelines h2,.episode-timelines h3{margin:7px 0 4px}.timeline-wrap{width:100%;overflow-x:auto;padding:10px;border:1px solid #d4d3ce;border-radius:7px;background:#fafaf8}.timeline.timeline-grid{width:max-content;min-width:100%;display:grid;grid-template-columns:120px max-content;gap:3px 6px;align-items:center}.lane-label{display:flex;width:120px;height:28px;align-items:center;font-family:"Times New Roman",SimHei,"Microsoft YaHei",sans-serif;font-size:14px;font-weight:700}.lane{display:grid;height:28px;background:#f2f3f2}.segment{height:28px;min-width:0;padding:0 4px;border-right:2px solid #fff;display:flex;align-items:center;justify-content:center;color:#fff;font-family:"Times New Roman",SimHei,"Microsoft YaHei",sans-serif;font-size:14px;font-weight:700}.segment b{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.segment.skill{background:#f0a77f}.segment.primitive{background:#4f95d5}.segment.action{background:#94d092}.segment.inactive{background:#e3e6e8;color:#68717a}.axis{position:relative;height:23px;border-top:1px solid #858b91;color:#59616a}.tick{position:absolute;top:-5px;transform:translateX(-50%);font-size:10px}.tick:before{content:"";display:block;width:1px;height:6px;background:#858b91;margin:auto}.tick:first-child{transform:none}.tick:last-child{transform:translateX(-100%)}.instruction-compare{margin-top:9px;padding:8px 10px;border:1px solid #dedfdd;border-radius:7px;background:#fafaf8}.instruction-compare h3{margin:0 0 2px}.instruction-compare p{margin:0 0 6px;color:#737982;font-size:9px}.instruction-grid{display:grid;grid-template-columns:34px minmax(0,1fr) minmax(0,1fr);gap:1px;background:#dfe2e4;border:1px solid #dfe2e4}.instruction-head,.instruction-index,.instruction-cell{padding:4px 6px;background:#fff;font-size:10px;line-height:1.25;overflow-wrap:anywhere}.instruction-head{background:#eef1f3;font-weight:700}.instruction-index{text-align:center;color:#68717a}.gt-instruction{background:#fffaf4}.pred-instruction{background:#f5f9ff}.instruction-gap{grid-column:1/-1;padding:5px 7px;background:#fff8db;color:#756630;font-size:10px}@media(max-width:1050px){.nodes{display:none}main{margin-right:0}}@media(max-width:850px){.stage,.bootstrap-block,.contract-result{width:92%}}@media(max-width:760px){.episodes{position:static;width:auto;height:auto}main{margin-left:0}.flow-step{padding:14px 8px}.stage,.bootstrap-block,.contract-result{width:100%}}
.flow-step{padding-top:10px;padding-bottom:10px}.flow-step.collapsed-turn{padding-top:5px;padding-bottom:5px}.collapsed-turn .turn-details,.collapsed-turn .step-label{margin-top:0;margin-bottom:0}.initial-qwen-input:not([open]),.session-provenance:not([open]){margin:2px 0}.bootstrap-block{margin-bottom:6px;padding-top:10px;padding-bottom:10px}
.episode{position:relative;padding-right:46px;cursor:text}.episode span,.episode small{cursor:text}.episode-open{position:absolute;right:9px;top:50%;transform:translateY(-50%);display:inline-flex;width:26px;height:26px;align-items:center;justify-content:center;border:1px solid #454545;border-radius:50%;background:transparent;color:#9fc7ff;text-decoration:none;line-height:1;-webkit-user-select:none;user-select:none;cursor:pointer;transition:background .15s ease,border-color .15s ease,color .15s ease}.episode-open span{display:inline;color:inherit;font-size:17px;font-weight:400;line-height:1;transition:transform .15s ease}.episode-open:hover,.episode-open:focus-visible{border-color:#82b6ff;background:#414141;color:#fff}.episode-open:hover span,.episode-open:focus-visible span{transform:translateX(2px)}.episode-open:focus-visible{outline:2px solid #82b6ff;outline-offset:2px}.episode.active .episode-open{border-color:#5f6f85;color:#b9d6ff}
"""

_EPISODE_NAV_SCROLL_SCRIPT = r"""
<script>
(() => {
  function loadVisibleFoldImages() {
    document.querySelectorAll("img[data-src]").forEach(img => {
      let parent = img.parentElement;
      while (parent) {
        if (parent.tagName === "DETAILS" && !parent.open) return;
        parent = parent.parentElement;
      }
      img.loading = "lazy";
      img.decoding = "async";
      img.src = img.dataset.src;
      img.removeAttribute("data-src");
    });
  }
  document.addEventListener("toggle", loadVisibleFoldImages, true);
  loadVisibleFoldImages();
  function revealHash() {
    const target = document.getElementById(location.hash.slice(1));
    if (!target) return;
    let node = target;
    while (node) {
      if (node.tagName === "DETAILS") node.open = true;
      node = node.parentElement;
    }
    const fold = target.querySelector(":scope > details.review-fold");
    if (fold) fold.open = true;
    target.scrollIntoView();
  }
  window.addEventListener("hashchange", revealHash);
  if (location.hash) revealHash();
  const nav = document.querySelector(".episodes");
  const requestedCap = new URLSearchParams(location.search).get("cap");
  const capFolds = [...(nav?.querySelectorAll("details[data-capability]") || [])];
  const selectedCap = capFolds.find(fold => fold.dataset.capability === requestedCap);
  if (selectedCap) {
    capFolds.forEach(fold => { fold.open = fold === selectedCap; });
    nav.querySelectorAll("details.episode-capability-domain").forEach(fold => {
      fold.open = fold.contains(selectedCap);
    });
  }
  nav?.querySelectorAll("details.episode-task-group, details.episode-capability-group, details.episode-capability-domain").forEach(fold => {
    const key = "awam-rpent-task-fold-v1:" + fold.dataset.taskGroup;
    try {
      const saved = sessionStorage.getItem(key);
      if (saved !== null && !selectedCap && !fold.querySelector(".episode.active"))
        fold.open = saved === "open";
    } catch (_) {}
    fold.addEventListener("toggle", () => {
      try { sessionStorage.setItem(key, fold.open ? "open" : "closed"); } catch (_) {}
    });
  });
  const active = selectedCap?.querySelector(".episode.active") || nav?.querySelector(".episode.active");
  if (!nav || !active) return;
  const key = "awam-rpent-episode-nav-scroll-v1";
  let restored = false;
  try {
    const saved = sessionStorage.getItem(key);
    if (saved !== null && Number.isFinite(Number(saved))) {
      nav.scrollTop = Number(saved);
      restored = true;
    }
  } catch (_) {}
  if (!restored)
    nav.scrollTop = Math.max(0, active.offsetTop - (nav.clientHeight - active.offsetHeight) / 2);
  nav.querySelectorAll("a.episode-open").forEach(link => link.addEventListener("click", () => {
    try { sessionStorage.setItem(key, String(nav.scrollTop)); } catch (_) {}
  }));
})();
</script>
"""


_AUTO_REFRESH_SCRIPT = r"""
<script id="rpent-auto-refresh">
(() => {
  if (!/^https?:$/.test(location.protocol)) return;
  const key = 'rpent-reading-position:' + location.pathname + location.search;
  if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
  try {
    const saved = JSON.parse(sessionStorage.getItem(key) || 'null');
    if (saved) {
      sessionStorage.removeItem(key);
      document.querySelectorAll('details').forEach((el,i) => { el.open = saved.open.includes(el.id || String(i)); });
      requestAnimationFrame(() => requestAnimationFrame(() => {
        window.scrollTo(0,saved.y);
        const nav = document.querySelector('.episodes');
        if (nav && Number.isFinite(saved.nav)) nav.scrollTop = saved.nav;
      }));
    }
  } catch (_) {}
  let baseline = null, checking = false;
  const check = async () => {
    if (checking || document.hidden) return;
    checking = true;
    try {
      const r = await fetch(location.href.split('#')[0], {method:'HEAD',cache:'no-store'});
      if (!r.ok) return;
      const stamp = [r.headers.get('last-modified'),r.headers.get('content-length'),r.headers.get('etag')].join('|');
      if (baseline === null) { baseline = stamp; return; }
      if (stamp === baseline || [...document.querySelectorAll('video')].some(v => !v.paused && !v.ended)) return;
      const open = [...document.querySelectorAll('details')].flatMap((el,i) => el.open ? [el.id || String(i)] : []);
      try { sessionStorage.setItem(key,JSON.stringify({y:window.scrollY,open,nav:document.querySelector('.episodes')?.scrollTop || 0})); } catch (_) {}
      location.reload();
    } catch (_) {} finally { checking = false; }
  };
  check();
  setInterval(check,30000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) check(); });
})();
</script>
"""
_EPISODE_NAV_SCROLL_SCRIPT += _AUTO_REFRESH_SCRIPT


def _publish_html(path: Path, content: str) -> None:
    """Replace a served page atomically so readers never see a partial write."""
    if path.is_file() and path.read_text() == content:
        return
    temporary = path.with_suffix(".html.tmp")
    temporary.write_text(content)
    temporary.replace(path)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _gt_timeline_rows(episode: dict[str, Any]) -> list[dict[str, Any]]:
    """Project the frozen random-start expert suffix as logical 28-row calls."""
    phases = {phase["condition_id"]: phase for phase in episode["phases"]}
    dispatches = episode.get("gt_dispatches")
    if dispatches is None:
        # Backward-compatible rendering for v2 evidence. Its final unscorable
        # event is still a real GT dispatch; it is only not a J decision.
        dispatches = [
            {
                "condition_id": event["current_condition_id"],
                "phase_index": next(
                    index
                    for index, phase in enumerate(episode["phases"])
                    if (
                        phase["condition_id"] == event["current_condition_id"]
                        and phase["interval"][0]
                        <= event["dispatch_start_frame"]
                        <= phase["interval"][1]
                    )
                ),
                "instruction": event.get("current_instruction"),
                "left": phases[event["current_condition_id"]].get("left"),
                "right": phases[event["current_condition_id"]].get("right"),
                "both": phases[event["current_condition_id"]].get("both"),
                "dual_arm": phases[event["current_condition_id"]].get("dual_arm"),
                "source_start_frame": event["dispatch_start_frame"],
                "source_result_frame": event["frame"],
                "dispatch_rows": 28,
                "valid_action_rows": event.get("valid_action_rows", 28),
                "padding_rows": event.get("padding_rows", 0),
            }
            for event in episode["events"]
        ]
    projected = []
    for dispatch in dispatches:
        phase = (
            episode["phases"][int(dispatch["phase_index"])]
            if "phase_index" in dispatch
            else phases[dispatch["condition_id"]]
        )
        projected.append(
            {
                **display_action_lanes(dispatch),
                "released_wam_condition": dispatch.get("instruction"),
                "executed_steps": int(dispatch["dispatch_rows"]),
                "timeline_weight": int(dispatch["dispatch_rows"]),
                "source_interval": [
                    dispatch["source_start_frame"],
                    dispatch["source_result_frame"],
                ],
                "valid_action_rows": int(dispatch.get("valid_action_rows", 28)),
                "padding_rows": int(dispatch.get("padding_rows", 0)),
                "skill_name": phase.get("skill_name"),
                "skill_id": phase.get("skill_id"),
            }
        )
    return projected


def _timeline_steps(rows: list[dict[str, Any]], *, gt: bool) -> int:
    total = 0
    for row in rows:
        if gt:
            interval = row.get("source_interval") or [0, 0]
            total += max(
                1,
                int(
                    row.get("timeline_weight")
                    or (int(interval[1]) - int(interval[0]) + 1)
                ),
            )
        else:
            total += max(
                0,
                int(
                    row.get("recorded_steps")
                    or row.get("executed_steps")
                    or row.get("executed_rows")
                    or row.get("executed_action_steps")
                    or 0
                ),
            )
    return total


def _aligned_timeline_rows(
    gt_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Pad only the shorter review lane so both boards share one time scale."""
    gt_total = _timeline_steps(gt_rows, gt=True)
    pred_total = _timeline_steps(pred_rows, gt=False)
    shared_total = max(gt_total, pred_total)
    aligned_gt = list(gt_rows)
    aligned_pred = list(pred_rows)
    if gt_total < shared_total:
        aligned_gt.append(
            {
                "kind": "timeline_padding",
                "timeline_weight": shared_total - gt_total,
                "source_interval": [0, shared_total - gt_total - 1],
                "released_wam_condition": "Alignment remainder · no GT dispatch",
                "left": None,
                "right": None,
            }
        )
    if pred_total < shared_total:
        aligned_pred.append(
            {
                "kind": "timeline_padding",
                "executed_steps": shared_total - pred_total,
                "condition": "Alignment remainder · no predicted execution",
                "left": None,
                "right": None,
            }
        )
    return aligned_gt, aligned_pred, shared_total


def _primitive_instruction_compare(
    gt_rows: list[dict[str, Any]] | None,
    pred_rows: list[dict[str, Any]],
    *,
    gt_gap: str | None = None,
) -> str:
    """Render compact ordinal GT/Pred instruction evidence below timelines."""
    gt_values = (
        [str(row.get("released_wam_condition") or "—") for row in gt_rows]
        if gt_rows is not None
        else []
    )
    pred_values = [
        str(row.get("canonical_instruction") or row.get("condition") or "—")
        for row in pred_rows
    ]
    count = max(len(gt_values), len(pred_values))
    rows = []
    for index in range(count):
        gt_value = gt_values[index] if index < len(gt_values) else "—"
        pred_value = pred_values[index] if index < len(pred_values) else "—"
        rows.append(
            f'<div class="instruction-index">{index + 1}</div>'
            f'<div class="instruction-cell gt-instruction">{_text(gt_value)}</div>'
            f'<div class="instruction-cell pred-instruction">{_text(pred_value)}</div>'
        )
    if gt_rows is None:
        rows.insert(
            0,
            '<div class="instruction-gap">GT GAP · '
            f'{_text(gt_gap or "GT instruction evidence unavailable")}</div>',
        )
    rendered_rows = "".join(rows)
    if not rendered_rows:
        rendered_rows = '<div class="instruction-gap">No dispatches recorded.</div>'
    return (
        '<section class="instruction-compare"><h3>Primitive Instr. · GT / Pred</h3>'
        "<p>Rows follow the respective GT windows and Pred calls. Row alignment is not a "
        "claim that the physical phases correspond.</p>"
        '<div class="instruction-grid"><div class="instruction-head">No.</div>'
        '<div class="instruction-head">GT instruct</div>'
        '<div class="instruction-head">Pred instruct</div>'
        f"{rendered_rows}"
        "</div></section>"
    )


def _reference_gt_rows(reference: dict[str, Any], task: str):
    """Read a hash-bound dataset reference, without claiming live scene pairing."""
    if reference.get("memory"):
        root = _PROJECT_ROOT / reference["memory"]
        manifest_path = root / "release_manifest.json"
        if _sha256(manifest_path) != reference["memory_manifest_sha256"]:
            raise ValueError("reference GT Memory manifest hash mismatch")
        manifest = json.loads(manifest_path.read_text())
        relative = "lineage/expert_task_records.jsonl"
        if _sha256(root / relative) != manifest["artifacts_sha256"][relative]:
            raise ValueError("reference GT published records hash mismatch")
        matches = [
            r
            for r in _jsonl(root / relative)
            if r["task"] == task and r["source_episode"] == int(reference["episode"])
        ]
        if len(matches) != 1:
            return (
                None,
                manifest_path,
                "GAP · episode 0 native annotation unavailable; video prior is not frame GT",
            )
        records = matches[0]["records"]
        rows = _recorded_gt_timeline_rows(records)
        total = max(row["source_interval"][1] for row in rows) + 1
        complete = []
        cursor = 0
        for row in rows:
            start, end = row["source_interval"]
            if start > cursor:
                complete.append(
                    dict(
                        source_interval=[cursor, start - 1],
                        timeline_weight=start - cursor,
                        released_wam_condition="GAP · interval not present in published annotations",
                        kind="annotation_gap",
                    )
                )
            complete.append(row)
            cursor = end + 1
        for row in complete:
            row["annotation_end_frame"] = row["source_interval"][1]
            row["expert_action_rows"] = total
        return (
            complete,
            manifest_path,
            (
                f"Reference GT · {manifest['source_release']} · {task} / episode {reference['episode']} · "
                "original inclusive primitive end frames; unpublished intervals are GAP. "
                "Independent expert trajectory, not frame-paired with this online layout."
            ),
        )
    root = _PROJECT_ROOT / reference["dataset"]
    manifest_path = root / "dataset_manifest.json"
    if _sha256(manifest_path) != reference["dataset_manifest_sha256"]:
        raise ValueError("reference GT dataset manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    for name in ("episodes.jsonl", "compositions.jsonl"):
        if _sha256(root / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"reference GT artifact hash mismatch: {name}")
    episode_id = int(reference["episode"])
    episodes = [
        r
        for r in _jsonl(root / "episodes.jsonl")
        if r["task"] == task and r["episode"] == episode_id
    ]
    if len(episodes) != 1:
        raise ValueError("reference GT requires exactly one source episode")
    episode = episodes[0]
    compositions = [
        r
        for r in _jsonl(root / "compositions.jsonl")
        if r["task"] == task and r["episode"] == episode_id
    ]
    source = _recorded_gt_timeline_rows(compositions)
    for row in source:
        row["annotation_end_frame"] = row["source_interval"][1]
        row["expert_action_rows"] = int(episode["valid_action_count"])
    notice = (
        f"Dataset reference GT · {task} / episode {episode_id} / {episode['split']} · "
        "original annotated primitive boundaries (inclusive end frames). "
        "Unpaired with native online layout; independent timeline, no per-frame correctness claim."
    )
    return source, manifest_path, notice


def _reference_gt_instruction_rows(rows: list[dict]) -> list[dict]:
    """Select the start-frame annotation for each complete 28-action window."""
    if not rows:
        return []
    total = int(rows[0]["expert_action_rows"])
    instructions = []
    for start in range(0, total - 27, 28):
        matches = [
            row
            for row in rows
            if row["source_interval"][0] <= start <= row["source_interval"][1]
        ]
        if len(matches) != 1:
            raise ValueError(f"GT instruction lacks unique annotation at frame {start}")
        row = matches[0]
        instructions.append(
            {
                **row,
                "annotation_interval": row["source_interval"],
                "source_interval": [start, start + 27],
                "timeline_weight": 28,
            }
        )
    return instructions


def _load_online_gt_timeline(
    run: dict[str, Any],
) -> tuple[dict[str, Any] | None, Path | None, str]:
    """Bind an online run to the authoritative full-episode expert timeline."""
    task = str(run.get("task") or "")
    episode_id = int(run.get("episode", -1))
    annotation_path = _WAM11_ANNOTATIONS / task / f"episode{episode_id}.json"
    expert_path = _PROJECT_ROOT / str(run.get("expert_source_member") or "")
    expected_expert_sha = str(run.get("expert_source_sha256") or "")
    if annotation_path.is_file() and expert_path.is_file() and expected_expert_sha:
        annotation = json.loads(annotation_path.read_text())
        if (
            _sha256(expert_path) == expected_expert_sha
            and annotation.get("annotation_source_sha256") == expected_expert_sha
            and annotation.get("task") == task
            and int(annotation.get("episode", -1)) == episode_id
        ):
            expected_rows = int(run.get("expert_action_rows") or 0)
            try:
                episode = _online_gt_episode_from_annotation(annotation, expected_rows)
            except ValueError as exc:
                return None, annotation_path, f"WAM11 GT annotation invalid: {exc}"
            return episode, annotation_path, "PASS_BOUND_WAM11_SOURCE_HASH"

    manifest_path = _ONLINE_GT_REPLAY / "manifest.json"
    episodes_path = _ONLINE_GT_REPLAY / "episodes.jsonl"
    if not manifest_path.is_file() or not episodes_path.is_file():
        return None, None, "authoritative full-episode GT replay is unavailable"
    manifest = json.loads(manifest_path.read_text())
    expected = (manifest.get("artifacts_sha256") or {}).get("episodes.jsonl")
    if (
        manifest.get("status") != "PASS"
        or not expected
        or _sha256(episodes_path) != expected
    ):
        return None, manifest_path, "authoritative GT replay hash/status check failed"
    matches = [
        row
        for row in _jsonl(episodes_path)
        if row.get("task") == task and int(row.get("episode", -1)) == episode_id
    ]
    if len(matches) != 1:
        return (
            None,
            manifest_path,
            (f"expected one GT episode for {task}/{episode_id}, found {len(matches)}"),
        )
    episode = matches[0]
    expected_rows = run.get("expert_action_rows")
    terminal = episode.get("terminal_observation") or {}
    actual_rows = int(terminal.get("frame", -1)) + 1
    if expected_rows is not None and actual_rows != int(expected_rows):
        return (
            None,
            manifest_path,
            (f"GT expert length mismatch: run={expected_rows}, replay={actual_rows}"),
        )
    reset_seed = run.get("reset_seed")
    if reset_seed is not None and int(episode.get("reset_seed", -1)) != int(reset_seed):
        return (
            None,
            manifest_path,
            (
                f"GT reset seed mismatch: run={reset_seed}, replay={episode.get('reset_seed')}"
            ),
        )
    return episode, manifest_path, "PASS_BOUND"


def _online_gt_episode_from_annotation(
    annotation: dict[str, Any], expert_action_rows: int
) -> dict[str, Any]:
    """Create review-only 28-row GT dispatches from the exact WAM11 episode."""
    cards = list(annotation.get("cards") or [])
    if not cards or expert_action_rows <= 1:
        raise ValueError("missing cards or expert action length")
    phases = []
    for card in cards:
        step = card.get("step") or {}
        interval = [int(value) for value in card.get("interval") or []]
        if len(interval) != 2:
            raise ValueError("invalid card interval")
        phases.append(
            {
                "condition_id": str(step.get("step_id") or f'card-{card.get("card")}'),
                "instruction": str(
                    card.get("exact_wam_instruction")
                    or step.get("local_execution_goal")
                    or ""
                ),
                "left": step.get("left"),
                "right": step.get("right"),
                "interval": interval,
                "skill_name": card.get("skill_name"),
                "skill_id": " + ".join(card.get("active_skill_ids") or []),
            }
        )
    phases.sort(key=lambda phase: phase["interval"])
    if phases[0]["interval"][0] != 0:
        raise ValueError("first phase does not start at frame zero")
    if phases[-1]["interval"][1] != expert_action_rows - 1:
        raise ValueError("final phase does not match expert action length")
    dispatches = []
    last_observation_frame = expert_action_rows - 1
    for phase_index, phase in enumerate(phases):
        cursor = int(phase["interval"][0])
        observable_end = min(int(phase["interval"][1]) + 1, last_observation_frame)
        while cursor < observable_end:
            valid = min(28, observable_end - cursor)
            dispatches.append(
                {
                    "dispatch_index": len(dispatches),
                    "phase_index": phase_index,
                    "condition_id": phase["condition_id"],
                    "instruction": phase["instruction"],
                    "left": phase.get("left"),
                    "right": phase.get("right"),
                    "source_start_frame": cursor,
                    "source_result_frame": cursor + valid,
                    "dispatch_rows": 28,
                    "valid_action_rows": valid,
                    "padding_rows": 28 - valid,
                }
            )
            cursor += valid
    if not dispatches:
        raise ValueError("annotation produced no GT dispatch")
    return {
        "task": annotation.get("task"),
        "episode": annotation.get("episode"),
        "reset_seed": annotation.get("episode"),
        "phases": phases,
        "gt_dispatches": dispatches,
    }


def _text(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _structured_json(value: Any) -> Any:
    """Decode complete nested JSON strings for review without changing evidence."""
    if isinstance(value, dict):
        return {key: _structured_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_structured_json(item) for item in value]
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")) and not (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        return value
    try:
        return _structured_json(json.loads(stripped))
    except json.JSONDecodeError:
        return value


def _json_text(value: Any) -> str:
    return json.dumps(_structured_json(value), indent=2, ensure_ascii=False)


def _display_audit(audit: dict[str, Any]) -> dict[str, Any]:
    """Keep provenance fields while removing payloads shown elsewhere."""
    hidden = {"submitted_prompt", "submitted_tools", "raw_model_output"}
    return {key: value for key, value in audit.items() if key not in hidden}


def _message_content(message: dict[str, Any] | None) -> str:
    """Return the exact persisted RPent message content without paraphrasing it."""
    if not message:
        return "MISSING"
    content = message.get("content")
    if isinstance(content, str):
        structured = _structured_json(content)
        return (
            _json_text(structured) if isinstance(structured, (dict, list)) else content
        )
    return _json_text(content)


def _persisted_message_text(message: dict[str, Any] | None) -> str:
    """Serialize the complete persisted message without decoding its content."""
    if message is None:
        return "MISSING"
    return json.dumps(message, indent=2, ensure_ascii=False)


def _tool_parts(message: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    content = message.get("content")
    if isinstance(content, str):
        return content, []
    prose: list[str] = []
    calls: list[dict[str, Any]] = []
    for part in content or []:
        if part.get("type") == "text":
            prose.append(str(part.get("text") or ""))
        elif part.get("type") == "tool_use":
            calls.append(part)
    action_reasons = [
        str(call.get("input", {}).get("reason") or "").strip()
        for call in calls
        if call.get("name") == "execute_primitive"
    ]
    return "\n".join(r for r in action_reasons if r) or "\n".join(prose), calls


def _tool_call_text(call: dict[str, Any]) -> str:
    """Display persisted arguments as a function expression without executing it."""

    def identifier(value: Any) -> bool:
        return (
            isinstance(value, str)
            and value.isidentifier()
            and not keyword.iskeyword(value)
        )

    def parameters(values: dict[str, Any]) -> str:
        if all(identifier(key) for key in values):
            return ", ".join(f"{key}={value(item)}" for key, item in values.items())
        return "**" + mapping(values)

    def mapping(values: dict[str, Any]) -> str:
        return (
            "{"
            + ", ".join(f"{value(key)}: {value(item)}" for key, item in values.items())
            + "}"
        )

    def value(item: Any) -> str:
        if isinstance(item, dict):
            primitive = item.get("primitive")
            if identifier(primitive):
                return (
                    primitive
                    + "("
                    + parameters({k: v for k, v in item.items() if k != "primitive"})
                    + ")"
                )
            return mapping(item)
        if isinstance(item, list):
            return "[" + ", ".join(value(part) for part in item) + "]"
        return (
            json.dumps(item, ensure_ascii=False)
            if isinstance(item, str)
            else repr(item)
        )

    name = str(call.get("name") or "unknown_tool")
    arguments = call.get("arguments", call.get("input", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            pass
    return (
        name
        + "("
        + (parameters(arguments) if isinstance(arguments, dict) else value(arguments))
        + ")"
    )


def _tool_calls_html(calls: list[dict[str, Any]]) -> str:
    text = (
        "\n".join(_tool_call_text(call) for call in calls) if calls else "No tool call"
    )
    return f'<pre class="function-call"><code>{_text(text)}</code></pre>'


def _image_url(image: Path, output: Path) -> str:
    return quote(os.path.relpath(image, output).replace(os.sep, "/"), safe="/._-")


def _learning_result_style() -> str:
    """Scoped extension of the frozen RPent presentation for learning results."""
    return r"""
.learning-result{background:#f7f7f8;padding-top:28px;padding-bottom:28px}
.learning-shell{max-width:1120px;margin:0 auto}
.learning-head{display:flex;align-items:flex-end;justify-content:space-between;gap:18px;margin-bottom:14px}
.learning-head h2{margin:0;font-size:24px;letter-spacing:-.02em}.learning-head p{margin:3px 0 0;color:var(--muted)}
.learning-status{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:0 0 12px}
.learning-stat{padding:10px 12px;border:1px solid var(--line);border-radius:9px;background:#fff}
.learning-stat small,.learning-stat b{display:block}.learning-stat small{color:var(--muted);font-size:9px;text-transform:uppercase;letter-spacing:.06em}.learning-stat b{margin-top:2px;font-size:12px;overflow-wrap:anywhere}
.learning-grid{display:block}
.learning-card{min-width:0;padding:15px 16px;border:1px solid var(--line);border-radius:10px;background:#fff}
.learning-card+.learning-card{margin-top:9px}.learning-card h3{margin:0 0 9px;font-size:13px}.learning-card p{margin:0}
.memory-section-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:9px}.memory-section-head h3{margin:0}.memory-change-state{font-size:9px;font-weight:700;letter-spacing:.05em;padding:2px 7px;border-radius:999px;background:#e7f6ec;border:1px solid #b9dfc6;color:#176238}.memory-change-state.empty{background:#f0f1f2;border-color:#ddd;color:#777}
.memory-empty{padding:18px 10px;text-align:center;color:var(--muted);background:#f7f7f8;border:1px dashed #d8dadd;border-radius:7px;font-size:11px}
.memory-content-label{margin:10px 0 4px;color:var(--muted);font-size:9px;font-weight:700;letter-spacing:.05em;text-transform:uppercase}
.learning-files{list-style:none;margin:0;padding:0}.learning-files li{display:grid;grid-template-columns:72px minmax(0,1fr);gap:8px;align-items:start;padding:7px 0;border-top:1px solid #eee}.learning-files li:first-child{border-top:0}.learning-files b{font-size:9px;color:#176238;background:#e7f6ec;border:1px solid #b9dfc6;border-radius:999px;padding:2px 6px;text-align:center}.learning-files code{font-size:10px;overflow-wrap:anywhere}
.learning-claim{padding:11px 12px;border-left:3px solid #67ad7f;background:#f2f7f4;border-radius:0 7px 7px 0}.learning-claim+.learning-claim{margin-top:8px}.learning-claim p{font-size:13px}.learning-claim small{display:block;margin-top:7px;color:var(--muted)}
.learning-card pre{max-height:260px;margin:0;background:#f7f7f8;border:1px solid #ececef}.learning-provenance{max-width:1120px;margin:10px auto 0;padding:0 2px}.learning-provenance>details{padding:9px 12px;border:1px solid var(--line);border-radius:8px;background:#fff}
.learning-provenance>details+details{margin-top:7px}
@media(max-width:900px){.learning-status{grid-template-columns:1fr}.learning-head{display:block}}
"""


def _execution_media_style() -> str:
    """Scope execution evidence styles to the sections shared with chat."""
    return """
.execution-media .steps{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}
.execution-media article.step{margin:0;padding:0;overflow:hidden;border:1px solid var(--line);border-radius:8px;background:#fff}
.execution-media .step-views{background:#f4f5f4}
.execution-media figure{position:relative;margin:0;overflow:hidden;background:#f4f5f4}
.execution-media .main-view img{height:210px}
.execution-media .support-views{display:grid;grid-template-columns:1fr 1fr;gap:1px}
.execution-media .support-views img{height:110px}
.execution-media .step img{display:block;width:100%;object-fit:contain;background:#f4f5f4}
.execution-media figcaption{position:absolute;left:0;right:0;bottom:0;background:#bce2efb0;color:#17384a;padding:3px 7px;text-align:center;font-size:11px}
.execution-media .step-caption{padding:10px 12px;overflow-wrap:anywhere}
.execution-media .step-caption b{font-size:12px}.execution-media .step-caption p{font-size:12px;margin:7px 0}
.execution-media .execution-video-row{display:flex;align-items:flex-start}
.execution-media .execution-video-row>.execution-video{flex:0 0 50%}
.execution-media .execution-video{width:50%;margin:0 auto}
.execution-media .execution-video video{display:block;width:100%;max-height:290px;object-fit:contain;background:#f4f5f4}
.execution-media .execution-video small{display:block;margin-top:8px;color:var(--muted)}
.execution-media .gap,.execution-media .video-unavailable{padding:18px;color:var(--muted)}
.offline-review .toolkit-result{background:#f3efff;border-color:#ddd3f3;margin:10px 0 0 auto}
.conversation-heading{padding:20px 24px 0;margin:0}
.nodes .conversation-nav-children{margin-left:12px;border-left:2px solid #e1e4e8;padding-left:4px}
.nodes a.conversation-nav-subitem{padding:5px 8px;font-size:10px;font-weight:400;color:#737982}
.episodes{width:210px;padding:12px 10px}.episodes h1{font-size:16px;margin:0 0 12px}
.episode{padding:7px 28px 7px 8px;margin-bottom:5px}.episode>span{overflow-wrap:anywhere;line-height:1.4}.episode small{font-size:10px;margin-top:2px}
.nodes{width:140px;padding:8px 4px}.nodes a,.nodes a.primitive-nav{padding:5px 4px;line-height:1.3}
.nodes a.primitive-nav b{font-size:13px}.nodes a.conversation-nav-subitem{font-size:10px;line-height:1.25}
.nodes a.conversation-nav-subitem{padding:4px 2px}.nodes .conversation-nav-children{margin-left:5px;padding-left:3px}
main{margin-left:210px;margin-right:140px}.function-call{margin:5px 0;padding:7px 9px;line-height:1.5}
.call-instruction{margin-top:7px;font-size:12px;color:#365377}.call-instruction b{display:block;font-size:10px;color:#66758a;margin-bottom:3px}
@media(max-width:1050px){main{margin-right:0}}
@media(max-width:760px){.episodes{width:auto}main{margin-left:0}}
"""


def _prompt_delta(previous: str, current: str) -> str:
    """Show only the exact newly appended provider input when it is recoverable."""
    if previous and current.startswith(previous):
        return current[len(previous) :].lstrip()
    return current


def _appended_input_details(content: str) -> str:
    """Keep the exact appended input available without expanding long tool reads."""
    lines = content.splitlines()
    preview = next((line.strip() for line in lines if line.strip()), "NO NEW MESSAGE")
    if len(preview) > 100:
        preview = preview[:100] + "…"
    return (
        '<details class="appended-input"><summary>'
        f"追加输入 · {len(lines)} 行 · {len(content)} 字符 · {_text(preview)}"
        '</summary><pre class="new-message">'
        f"{_text(content)}</pre></details>"
    )


def _online_prompt_evidence(
    run_path: Path, audits: list[dict[str, Any]]
) -> dict[str, str]:
    """Return persisted prompt evidence without reconstructing provider input."""
    submitted = str((audits[0] if audits else {}).get("submitted_prompt") or "")
    if submitted:
        return {
            "status": "PASS_BYTE_EXACT_SUBMITTED_PROMPT",
            "summary": "Initial Qwen input · 完整实际提交 Prompt",
            "notice": (
                "来自第一次 Qwen 调用的 byte-exact submitted_prompt；"
                "后续蓝框只显示新增消息。"
            ),
            "content": submitted,
        }
    evaluation_path = run_path.parent / "loop" / "evaluation.json"
    prompt_path = run_path.parent / "loop" / "prompt_audit.json"
    if evaluation_path.is_file() or prompt_path.is_file():
        evaluation = (
            json.loads(evaluation_path.read_text())
            if evaluation_path.is_file()
            else {"prompt_audit": json.loads(prompt_path.read_text())}
        )
        audit = evaluation.get("prompt_audit") or {}
        system = str(audit.get("system_prompt") or "")
        initial = str(audit.get("initial_user_input") or "")
        if system or initial:
            sections = []
            if system:
                sections.append("SYSTEM PROMPT\n\n" + system)
            if initial:
                sections.append("INITIAL USER INPUT\n\n" + initial)
            return {
                "status": "PASS_PERSISTED_SYSTEM_AND_INITIAL_USER_ONLY",
                "summary": "Initial Qwen input · 持久化 System Prompt",
                "notice": (
                    "显示 prompt_audit 中持久化的精确 System Prompt 和 Initial "
                    "user input；合并后的 provider request 与 tool schemas 未持久化，"
                    "因此不冒充完整实际提交 Prompt。"
                ),
                "content": "\n\n".join(sections),
            }
    return {
        "status": "GAP_NO_PERSISTED_PROMPT",
        "summary": "Initial Qwen input · Prompt evidence GAP",
        "notice": "没有持久化 byte-exact submitted_prompt 或 prompt_audit；不重建近似 Prompt。",
        "content": "GAP · no persisted prompt evidence",
    }


def _persisted_online_turns(run_path: Path) -> list[dict[str, Any]]:
    """Project exact persisted RPent message deltas into provider turns."""
    evaluation_path = run_path.parent / "loop" / "evaluation.json"
    if not evaluation_path.is_file():
        return []
    evaluation = json.loads(evaluation_path.read_text())
    messages = (evaluation.get("planner") or {}).get("messages") or []
    native_path = run_path.parent / "loop" / "native_messages.json"
    native_messages = (
        json.loads(native_path.read_text()) if native_path.is_file() else []
    )
    native_responses = [m for m in native_messages if m.get("kind") == "response"]
    assistant_index = 0
    pending: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    input_observation = None
    returns = {
        m.get("tool_call_id"): m
        for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id")
    }
    for message in messages:
        if message.get("role") != "assistant":
            pending.append(message)
            if message.get("role") == "tool":
                payload = message.get("content")
                if isinstance(payload, str):
                    try:
                        payload = json.loads(payload)
                    except (ValueError, TypeError):
                        payload = None
                observation_step = (
                    payload.get("step", payload.get("agent_call_index"))
                    if isinstance(payload, dict)
                    else None
                )
                if (
                    isinstance(payload, dict)
                    and isinstance(observation_step, int)
                    and "state" in payload
                    and (payload.get("artifacts") or payload.get("image_samples"))
                ):
                    input_observation = {
                        "step": observation_step,
                        "head_only": bool(payload.get("image_samples"))
                        and not payload.get("artifacts"),
                    }
            continue
        native = (
            native_responses[assistant_index]
            if assistant_index < len(native_responses)
            else {}
        )
        assistant_index += 1
        details = native.get("provider_details") or {}
        if details.get("evaluation_stopped") or details.get("environment_terminal"):
            continue
        prose, tool_parts = _tool_parts(message)
        calls = [
            {"name": part.get("name"), "arguments": part.get("input") or {}}
            for part in tool_parts
        ]
        turns.append(
            {
                "persisted_appended_input": "\n\n".join(
                    _message_content(item) for item in pending
                ),
                "assistant_reason": prose,
                "accepted_tool_calls": calls,
                "message_evidence_status": "PASS_PERSISTED_RPENT_MESSAGES",
                "input_observation": (
                    dict(input_observation) if input_observation else None
                ),
                "call_evidence": [
                    {
                        "id": part.get("id"),
                        "name": part.get("name"),
                        "arguments": part.get("input") or {},
                        "return": returns.get(part.get("id")),
                    }
                    for part in tool_parts
                ],
            }
        )
        pending = []
    return turns


def _online_memory_learning_evidence(
    run_path: Path,
) -> tuple[str, dict[str, Any] | None]:
    """Render the persisted RPent continuation without inventing a second UI."""
    root = run_path.parent / "loop"
    conversation_path = root / "memory_production_conversation.json"
    manifest_path = root / "memory_production_manifest.json"
    if not conversation_path.is_file() and not manifest_path.is_file():
        return "", None
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if not conversation_path.is_file():
        return (
            '<section class="page flow-step" id="memory-learning">'
            '<p class="banner">GAP · Memory production manifest exists but its '
            "RPent continuation was not persisted.</p></section>",
            {"status": "GAP_CONVERSATION_NOT_PERSISTED"},
        )
    conversation = json.loads(conversation_path.read_text())
    messages = list(conversation.get("messages") or [])
    cards = []
    pending = []
    turn = 0
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            pending.append(message)
            continue
        turn += 1
        reason, calls = _tool_parts(message)
        following = (
            messages[index + 1]
            if index + 1 < len(messages) and messages[index + 1].get("role") == "tool"
            else None
        )
        appended = "\n\n".join(_persisted_message_text(item) for item in pending)
        pending = []
        raw_tool_result = (
            _persisted_message_text(following)
            if following
            else "No persisted Toolkit result for this turn."
        )
        raw_content = following.get("content") if following else None
        content_bytes = (
            raw_content.encode()
            if isinstance(raw_content, str)
            else json.dumps(
                raw_content, ensure_ascii=False, separators=(",", ":")
            ).encode()
        )
        content_sha256 = (
            hashlib.sha256(content_bytes).hexdigest() if following else None
        )
        included_in_next = bool(
            following
            and index + 2 < len(messages)
            and messages[index + 2].get("role") == "assistant"
        )
        readable_tool_result = _json_text(following) if following else "MISSING"
        cards.append(
            f'<div class="flow-step" id="memory-turn-{turn}">'
            f'<div class="step-label">Memory continuation turn {turn}</div>'
            '<section class="stage qwen-input"><p class="truth-note">'
            "同一 RPent conversation 中本轮新增的持久化输入。</p>"
            f'{_appended_input_details(appended or "NO NEW MESSAGE")}</section>'
            '<div class="flow-arrow">↓</div><section class="stage qwen-output">'
            f'<div class="decision-field"><h3>reason</h3><p>{_text(reason)}</p></div>'
            '<div class="decision-field"><h3>tool_call</h3>'
            f"{_tool_calls_html(calls)}</div>"
            '<div class="decision-field toolkit-result"><h3>Toolkit result</h3>'
            f'<p class="truth-note">tool_call_id={_text((following or {}).get("tool_call_id"))} · '
            f"content_sha256={_text(content_sha256)} · included_in_next_qwen_input="
            f"{_text(included_in_next)}</p>"
            f"<pre>{_text(readable_tool_result)}</pre>"
            "<details><summary>原始持久化 message（含转义，证据用途）</summary>"
            f"<pre>{_text(raw_tool_result)}</pre></details></div></section></div>"
        )
    changes = list(manifest.get("published_changes") or [])
    visible_changes = [item for item in changes if item.get("model_visible")]

    def body_only(value: str) -> str:
        if not value.startswith("---"):
            return value
        end = value.find("\n---", 3)
        return value[end + 4 :].lstrip() if end >= 0 else value

    # RPent never appends conflicting prose to a canonical Task Family leaf.
    # Show only an actual canonical body creation/change, not frontmatter-only
    # evidence strengthening and not an archived conflict proposal.
    task_exp_values = []
    for item in visible_changes:
        if not str(item.get("path") or "").startswith("task-family/"):
            continue
        before_body = body_only(str(item.get("before_content") or ""))
        after_body = body_only(str(item.get("after_content") or ""))
        if before_body.strip() != after_body.strip() and after_body.strip():
            task_exp_values.append(after_body)

    def memory_section(title: str, values: list[tuple[str, list[str]]]) -> str:
        count = sum(len(rows) for _, rows in values)
        state = f"ADDED · {count}" if count else "NO CHANGE"
        state_class = "memory-change-state" if count else "memory-change-state empty"
        body = []
        for label, rows in values:
            for value in rows:
                body.append(
                    f'<div class="memory-content-label">{_text(label)}</div>'
                    f"{_appended_input_details(value)}"
                )
        content = (
            "".join(body)
            if body
            else (
                '<div class="memory-empty">本次 Learning 没有向这一层增加内容。</div>'
            )
        )
        return (
            '<section class="learning-card"><div class="memory-section-head">'
            f'<h3>{_text(title)}</h3><span class="{state_class}">{_text(state)}</span>'
            f"</div>{content}</section>"
        )

    memory_sections = (
        memory_section("Task Family", [("新增的执行经验", task_exp_values)])
        if task_exp_values
        else '<section class="learning-card wide"><div class="memory-empty">'
        "本次运行没有向 Task Family 新增内容。</div></section>"
    )
    summary = (
        '<section class="page learning-result" id="memory-learning"><div class="learning-shell">'
        '<div class="learning-head"><div><h2>Learning Result</h2>'
        "<p>RPent canonical Task Family 的实际正文增量；冲突提案不会冒充已发布 Memory</p></div></div>"
        '<div class="learning-status">'
        f'<div class="learning-stat"><small>Candidate</small><b>{_text(manifest.get("status"))}</b></div>'
        f'<div class="learning-stat"><small>Environment solved</small><b>{_text(manifest.get("environment_solved"))}</b></div>'
        f'<div class="learning-stat"><small>Effectiveness</small><b>{"VALIDATED" if manifest.get("effectiveness_validated") else "NOT VALIDATED"}</b></div>'
        '</div><div class="learning-grid">'
        f"{memory_sections}"
        "</div></div></section>"
    )
    evidence = {
        "status": manifest.get("status") or "GAP_MANIFEST_NOT_PERSISTED",
        "conversation_sha256": _sha256(conversation_path),
        "manifest_sha256": _sha256(manifest_path) if manifest_path.is_file() else None,
        "turns": turn,
        "claim_count": len(manifest.get("validated_claims") or []),
        "changed_file_count": len(changes),
        "planner_visible_file_count": sum(
            bool(item.get("model_visible")) for item in changes
        ),
        "effectiveness_validated": manifest.get("effectiveness_validated"),
    }
    return summary, evidence


def _recover_incomplete_online_run(
    run: dict[str, Any], run_path: Path
) -> dict[str, Any]:
    """Expose only a persisted interrupted prefix, never a fabricated result."""
    if run.get("planner_context_audits") or run.get("tool_trace"):
        return run
    root = run_path.parent
    states_path = root / "loop" / "states" / "states.json"
    capture_root = root / "model_inputs"
    if not states_path.is_file() or not capture_root.is_dir():
        return run
    states = json.loads(states_path.read_text())
    traces = [
        {
            "step_idx": row.get("step_idx"),
            "command": row.get("command") or {},
            "result": row.get("result") or {},
        }
        for row in states.get("steps", [])
        if (row.get("command") or {}).get("action")
        in {"execute_primitive", "recover", "reset"}
    ]
    call_dirs = sorted(
        (path for path in capture_root.glob("call_*") if path.is_dir()),
        key=lambda path: int(path.name.rsplit("_", 1)[-1]),
    )
    # Input capture N+1 contains the exact assistant response and tool call
    # produced from input N. Recover that persisted RPent message directly;
    # never infer call alignment from counts or free-form log lines.
    responses: list[dict[str, Any] | None] = []
    for index, _call_dir in enumerate(call_dirs):
        response = None
        if index + 1 < len(call_dirs):
            messages_path = call_dirs[index + 1] / "messages.json"
            if messages_path.is_file():
                messages = json.loads(messages_path.read_text())
                assistants = [row for row in messages if row.get("role") == "assistant"]
                response = assistants[-1] if assistants else None
        responses.append(response)
    unanswered = sum(response is None for response in responses)
    audits = []
    for index, call_dir in enumerate(call_dirs):
        prompt_path = call_dir / "prompt.txt"
        response = responses[index]
        accepted = []
        for call in (response or {}).get("tool_calls") or []:
            function = call.get("function") or {}
            accepted.append(
                {
                    "name": function.get("name"),
                    "arguments": function.get("arguments") or {},
                }
            )
        audits.append(
            {
                "submitted_prompt": (
                    prompt_path.read_text() if prompt_path.is_file() else ""
                ),
                "assistant_reason": str((response or {}).get("content") or ""),
                "accepted_tool_calls": accepted,
                "recovery_provenance": (
                    "byte-persisted provider input plus the exact assistant response "
                    "carried by the next provider input; no terminal result inferred"
                ),
            }
        )
    recovered = dict(run)
    recovered.update(
        {
            "status": "INVALID_INCOMPLETE",
            "native_task_success": None,
            "error": "interrupted run; persisted execution prefix only",
            "tool_trace": traces,
            "planner_context_audits": audits,
            "incomplete_recovery": {
                "persisted_state_steps": len(traces),
                "persisted_model_requests": len(call_dirs),
                "persisted_model_responses": len(call_dirs) - unanswered,
                "unanswered_model_requests": unanswered,
            },
        }
    )
    return recovered


def _online_failure_category(run: dict) -> str:
    """Separate native task outcomes from evidenced runtime failures."""
    status = str(run.get("status") or "")
    error = str(run.get("error") or "")
    trace_errors = []
    for entry in run.get("tool_trace") or []:
        result = entry.get("result") or (entry.get("log") or {}).get("result") or {}
        if isinstance(result, dict) and result.get("error"):
            trace_errors.append(str(result["error"]))
    backend_error = any(
        "env.step:" in value
        and ("get_particle_positions" in value or "RpcError" in value)
        for value in trace_errors
    )
    if status == "SIM_START_ERROR" or "RpcError: env." in error or backend_error:
        return "仿真器失败"
    if status == "FAIL" and not error and run.get("native_task_success") is False:
        return "任务执行失败"
    return "其他运行异常"


def _task_short_title(name: str) -> str:
    titles = {
        "arrange_largest_number": "Largest Number",
        "classify_objects_by_language": "Language Sort",
        "pick_from_conveyor_by_image": "Image Conveyor",
        "match_and_pick_from_conveyor": "Match Conveyor",
        "imitate_sorting_sequence": "Imitate Sorting",
        "put_bottles_into_dustbin": "Bottle Disposal",
        "store_laptop_and_headphones": "Laptop & Headphones",
        "sort_nesting_dolls_by_size": "Nesting Dolls",
        "pack_objects_into_box": "Pack Objects",
        "pour_balls_into_vase": "Pour Balls",
        "pour_liquid_into_cup": "Pour Liquid",
        "stack_blocks_by_language": "Language Stack",
        "store_tools_in_toolbox": "Store Tools",
        "plug_in_charger": "Plug Charger",
        "fill_pen_holder": "Pen Holder",
        "fill_egg_holder": "Egg Holder",
        "play_stacking_toy": "Stacking Toy",
        "play_tic_tac_toe": "Tic Tac Toe",
        "play_Xylophone": "Xylophone",
        "dlc": "DLC",
    }
    return titles.get(name, name.replace("_", " ").title())


def _capability_episode_link(
    item: dict, index: int, active: int, capability: str
) -> str:
    """One result card reused by capability labels, never another episode page."""
    if active == 0:
        href = "index.html" if index == 0 else f'episodes/{item["slug"]}/index.html'
    else:
        href = "../../index.html" if index == 0 else f'../{item["slug"]}/index.html'
    href += "?cap=" + quote(capability, safe="")
    count = item.get("source_episode_count")
    marker = ""
    if item.get("result_markers"):
        passed = item.get("status") == "PASS"
        if passed or item.get("current_retest"):
            color = "#42c77a" if passed else "#f2cc4d"
            label = "PASS · 任务成功" if passed else "本次优化重测"
            marker = (
                f'<i class="task-result-dot" role="img" title="{label}" '
                f'aria-label="{label}" style="display:inline-block;width:9px;'
                f'height:9px;border-radius:50%;background:{color};margin-right:7px"></i>'
            )
    elif item.get("open_task") or count is not None:
        color = (
            "#ef5350"
            if item.get("open_task")
            else "#42c77a" if count == 100 else "#f2cc4d"
        )
        label = "Open 8" if item.get("open_task") else f"{count} 条数据"
        marker = (
            f'<i class="task-data-dot" role="img" title="{_text(label)}" '
            f'aria-label="{_text(label)}" style="display:inline-block;width:9px;'
            f'height:9px;border-radius:50%;background:{color};margin-right:7px"></i>'
        )
    source = item.get("result_source")
    source_html = (
        (
            f'<small class="result-source" title="{_text(item.get("result_source_path") or "")}">'
            f"来源：{_text(source)}</small>"
        )
        if source
        else ""
    )
    return (
        f'<div class="episode {"active" if index == active else ""}" data-task="{_text(item["label"])}">'
        f'<span>{marker}{_text(_task_short_title(item["label"]))}</span>'
        f'<small class="task-full-name">{_text(item["label"])}</small>'
        f'<small>episode {item["episode"]} · {_text(item["status"])}</small>'
        f"{source_html}"
        f'<small title="{_text(item.get("failure_error") or "")}">{_text(item.get("failure_reason") or "")}</small>'
        f'<a class="episode-open" href="{href}" title="Open episode" '
        f'aria-label="Open {_text(item["label"])} episode {item["episode"]}">'
        '<span aria-hidden="true">→</span></a></div>'
    )


def _capability_navigation(descriptors: list[dict], active: int) -> list[str]:
    """One flat domain-ability fold per category, one entry per recorded task."""
    capabilities = {}
    seen_tasks = set()
    for item in descriptors:
        caps = item.get("navigation_capabilities") or []
        if len(caps) != 1:
            raise ValueError("Capability navigation requires one category per task")
        task = item.get("task") or item["label"]
        if task in seen_tasks:
            raise ValueError(f"Duplicate task in capability navigation: {task}")
        seen_tasks.add(task)
        cap = caps[0]
        if cap["key"] in capabilities and capabilities[cap["key"]] != cap:
            raise ValueError(f'Conflicting capability metadata: {cap["key"]}')
        capabilities[cap["key"]] = cap
    ordered = sorted(capabilities.values(), key=lambda cap: cap["order"])
    default = descriptors[active]["navigation_capabilities"][0]["key"]
    links = []
    for category_number, cap in enumerate(ordered, start=1):
        indices = [
            i
            for i, item in enumerate(descriptors)
            if item["navigation_capabilities"][0]["key"] == cap["key"]
        ]
        indices.sort(
            key=lambda i: (
                descriptors[i].get("source_episode_count") != 100,
                str(descriptors[i].get("task") or descriptors[i]["label"]).casefold(),
            )
        )
        opened = " open" if cap["key"] == default else ""
        key = _text(json.dumps(["ability", cap["key"]]))
        title = _text(cap["title"] + "：" + cap.get("description", ""))
        links.append(
            f'<details class="episode-capability-group" data-capability="{_text(cap["key"])}" '
            f'data-task-group="{key}"{opened}>'
            f'<summary title="{title}" style="cursor:pointer;color:inherit;'
            f'font-size:12px;line-height:1.5;padding:9px 3px">'
            f'{category_number}. {_text(cap["domain_title"])}-{_text(cap["short"])} · {len(indices)}</summary>'
        )
        links.extend(
            _capability_episode_link(descriptors[i], i, active, cap["key"])
            for i in indices
        )
        links.append("</details>")
    return links


def _episode_navigation(descriptors: list[dict], active: int) -> list[str]:
    if any(item.get("navigation_capabilities") for item in descriptors):
        return _capability_navigation(descriptors, active)
    if any(item.get("navigation_group") for item in descriptors):
        links = []
        panels = list(
            dict.fromkeys(
                item["navigation_panel"]
                for item in descriptors
                if item.get("navigation_panel")
            )
        )
        for group in (*panels, "进行中", "成功", "失败", "不评测"):
            indices = [
                i
                for i, item in enumerate(descriptors)
                if (
                    item.get("navigation_panel") == group
                    if group in panels
                    else not item.get("navigation_panel")
                    and item.get("navigation_group") == group
                )
            ]
            if not indices:
                continue
            capability_panel = group in panels
            if capability_panel:
                key = _text(json.dumps(["capability", group], ensure_ascii=False))
                opened = " open" if active in indices else ""
                links.append(
                    f'<details class="episode-capability-group" data-task-group="{key}"{opened}>'
                    f'<summary style="cursor:pointer;color:inherit;font-size:13px;line-height:1.5;'
                    f'padding:10px 8px 6px;overflow-wrap:anywhere">'
                    f"{_text(group)} · {len(indices)}</summary>"
                )
            else:
                links.append(
                    f'<h2 class="episode-error-group" style="font-size:13px;margin:18px 8px 6px">{_text(group)} · {len(indices)}</h2>'
                )
            indices.sort(
                key=lambda i: (
                    descriptors[i].get("source_episode_count") != 100,
                    str(
                        descriptors[i].get("task") or descriptors[i]["label"]
                    ).casefold(),
                )
            )
            if group == "失败":
                categories = ("仿真器失败", "任务执行失败", "其他运行异常")
                indices.sort(
                    key=lambda i: categories.index(descriptors[i]["failure_category"])
                )
            previous_category = None
            previous_task = None
            task_open = False
            for index in indices:
                item = descriptors[index]
                category = item.get("failure_category")
                if group == "失败" and category != previous_category:
                    if task_open:
                        links.append("</details>")
                        task_open = False
                    previous_task = None
                    count = sum(
                        descriptors[i].get("failure_category") == category
                        for i in indices
                    )
                    links.append(
                        f'<h3 class="episode-failure-category" style="font-size:12px;margin:10px 8px 4px">{_text(category)} · {count}</h3>'
                    )
                    previous_category = category
                task = str(item.get("task") or item["label"])
                if task != previous_task:
                    if task_open:
                        links.append("</details>")
                    siblings = [
                        i
                        for i in indices
                        if str(descriptors[i].get("task") or descriptors[i]["label"])
                        == task
                        and (
                            group != "失败"
                            or descriptors[i].get("failure_category") == category
                        )
                    ]
                    if len(siblings) > 1:
                        opened = " open" if active in siblings else ""
                        key = _text(
                            json.dumps([group, category, task], ensure_ascii=False)
                        )
                        links.append(
                            f'<details class="episode-task-group" data-task-group="{key}"{opened}>'
                            f'<summary style="cursor:pointer;font-size:12px;padding:7px 8px;overflow-wrap:anywhere">'
                            f"{_text(task)} · {len(siblings)}</summary>"
                        )
                        task_open = True
                    previous_task = task
                if active == 0:
                    href = (
                        "index.html"
                        if index == 0
                        else f'episodes/{item["slug"]}/index.html'
                    )
                else:
                    href = (
                        "../../index.html"
                        if index == 0
                        else f'../{item["slug"]}/index.html'
                    )
                count = item.get("source_episode_count")
                marker = ""
                if item.get("open_task"):
                    marker = '<i class="task-data-dot" title="Open 8" aria-label="Open 8" style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ef5350;margin-right:7px"></i>'
                elif count is not None:
                    color = "#42c77a" if count == 100 else "#f2cc4d"
                    description = f"{count} 条数据 · " + (
                        "18 个任务组" if count == 100 else "17 个任务组"
                    )
                    marker = (
                        f'<i class="task-data-dot" role="img" aria-label="{_text(description)}" '
                        f'title="{_text(description)}" style="display:inline-block;width:9px;height:9px;'
                        f'border-radius:50%;background:{color};margin-right:7px"></i>'
                    )
                links.append(
                    f'<div class="episode {"active" if index == active else ""}">'
                    f'<span>{marker}{_text(_task_short_title(item["label"]))}</span>'
                    f'<small class="task-full-name">{_text(item["label"])}</small>'
                    f'<small>episode {item["episode"]} · {_text(item["status"])}</small>'
                    f'<small title="{_text(item.get("failure_error") or "")}">{_text(item.get("failure_reason") or "")}</small>'
                    f'<a class="episode-open" href="{href}" title="Open episode" aria-label="Open {_text(item["label"])} episode {item["episode"]}"><span aria-hidden="true">→</span></a></div>'
                )
            if task_open:
                links.append("</details>")
            if capability_panel:
                links.append("</details>")
        return links
    episode_links = []
    previous_group = None
    for index, item in enumerate(descriptors):
        group = item.get("error_group")
        if group and group != previous_group:
            count = sum(d.get("error_group") == group for d in descriptors)
            episode_links.append(
                f'<h2 class="episode-error-group" style="font-size:13px;margin:18px 8px 6px">{_text(group)} · {count}</h2>'
            )
            previous_group = group
        if active == 0:
            href = "index.html" if index == 0 else f'episodes/{item["slug"]}/index.html'
        else:
            href = "../../index.html" if index == 0 else f'../{item["slug"]}/index.html'
        episode_links.append(
            f'<div class="episode {"active" if index == active else ""}">'
            f'<span>{_text(item["label"])}</span>'
            f'<small>episode {item["episode"]} · {item["status"]}</small>'
            f'<a class="episode-open" href="{href}" title="Open episode" '
            f'aria-label="Open {_text(item["label"])} episode {item["episode"]}"><span aria-hidden="true">→</span></a></div>'
        )
    return episode_links


def _execution_evidence_status(result: dict[str, Any], *, known: bool = True) -> str:
    """Classify persisted execution, not the absence of model-visible counters."""
    if result.get("recorded_advanced") is True:
        return "REPLAY"
    steps = sum(
        int(result.get(k) or 0)
        for k in (
            "executed_rows",
            "executed_action_steps",
            "observed_steps",
            "home_executed_action_steps",
        )
    )
    if steps > 0:
        return (
            "PARTIAL"
            if result.get("error") or result.get("failure_reason")
            else "EXECUTED"
        )
    if result.get("already_at_target") or (
        result.get("success") is True and result.get("executed_action_steps") == 0
    ):
        return "NO_MOTION"
    explicit_zero = any(
        k in result
        for k in (
            "executed_rows",
            "executed_action_steps",
            "observed_steps",
            "home_executed_action_steps",
        )
    )
    if known and (result.get("error") or result.get("failure_reason")):
        return "REJECTED"
    if known and explicit_zero:
        return "NO_EXECUTION"
    return "UNKNOWN"


class _OnlineActionEvidence:
    """Join by call ID -> returned step -> raw state, with conservative legacy fallback."""

    def __init__(self, run: dict, run_path: Path):
        self.run = run
        self.cursor = 0
        self.used = set()
        states_path = run_path.parent / "loop" / "states" / "states.json"
        self.rows = (
            json.loads(states_path.read_text()).get("steps", [])
            if states_path.is_file() and not run.get("recorded_replay")
            else list(run.get("tool_trace") or [])
        )
        self.rows = [
            r
            for r in self.rows
            if (r.get("command") or {}).get("action")
            in {"execute_primitive", "reset", "recover", "observe"}
        ]
        self.by_step = {r["step_idx"]: r for r in self.rows if "step_idx" in r}
        self.schema = None
        for parent in list(run_path.parents)[:5]:
            schema_path = parent / "tool_schema.json"
            if schema_path.is_file():
                from jsonschema import Draft202012Validator

                self.schema = Draft202012Validator(json.loads(schema_path.read_text()))
                break

    @staticmethod
    def _matches(row, call, *, exact_reason=False):
        command = row.get("command") or {}
        if command.get("action") != call.get("name"):
            return False
        args = call.get("arguments") or {}

        def clean(value):
            return {k: v for k, v in value.items() if k not in {"reason", "action"}}

        if clean(command) != clean(args):
            return False
        return not exact_reason or command.get("reason") == args.get("reason")

    def _take(self, row, provenance, call_id=None):
        self.used.add(id(row))
        return {
            "trace": row,
            "status": _execution_evidence_status(row.get("result") or {}),
            "provenance": provenance,
            "tool_call_id": call_id,
            "step_idx": row.get("step_idx"),
        }

    def resolve(self, call, persisted=None):
        evidence = (persisted or {}).get("call_evidence") or []
        linked = next(
            (
                x
                for x in evidence
                if x["name"] == call.get("name")
                and x["arguments"] == (call.get("arguments") or {})
            ),
            None,
        )
        returned = (linked or {}).get("return")
        payload = returned.get("content") if returned else None
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (ValueError, TypeError):
                payload = None
        call_id = (linked or {}).get("id")
        if isinstance(payload, dict) and isinstance(payload.get("step"), int):
            row = self.by_step.get(payload["step"])
            if row is not None and self._matches(row, call):
                return self._take(row, "call_id_return_step_and_raw_state", call_id)
            # A returned observation step is not an execution counter. Never
            # substitute an unrelated record or a future action by ordinal.
            result = (payload.get("log") or {}).get("result") or {}
            if _execution_evidence_status(result) != "UNKNOWN":
                return {
                    "trace": {"result": result},
                    "status": _execution_evidence_status(result),
                    "provenance": "call_id_persisted_full_return",
                    "tool_call_id": call_id,
                }
            return {
                "trace": {},
                "status": "UNKNOWN",
                "provenance": "returned_step_without_matching_raw_state",
                "tool_call_id": call_id,
            }
        if call.get("name") == "execute_primitive" and self.schema is not None:
            error = next(self.schema.iter_errors(call.get("arguments") or {}), None)
            if error is not None:
                detail = (
                    "Frozen tool schema rejected arguments at "
                    + (".".join(map(str, error.path)) or "<root>")
                    + ": "
                    + error.message
                )
                return {
                    "trace": {"result": {"executed_rows": 0, "error": detail}},
                    "status": "REJECTED",
                    "provenance": "frozen_schema_invalid_no_execution_record",
                    "tool_call_id": call_id,
                }
        if isinstance(payload, dict):
            result = (payload.get("log") or {}).get("result") or payload
            status = _execution_evidence_status(result)
            if status != "UNKNOWN":
                return {
                    "trace": {"result": result},
                    "status": status,
                    "provenance": "call_id_persisted_return",
                    "tool_call_id": call_id,
                }
        # Old runs may not persist call IDs. Match the actual full command,
        # preserving its order and never consuming a row on an unmatched attempt.
        candidates = [
            r
            for r in self.rows
            if id(r) not in self.used and self._matches(r, call, exact_reason=True)
        ]
        if candidates:
            return self._take(candidates[0], "ordered_exact_recorded_command", call_id)
        if not linked and self.schema is None:
            row = next((r for r in self.rows if id(r) not in self.used), None)
            if row is not None:
                command = row.get("command") or {}
                if self._matches(row, call) or (
                    command.get("action") == call.get("name")
                    and set(command) <= {"action"}
                ):
                    return self._take(row, "legacy_ordered_matching_command")
        pending = self.run.get("status") in {
            "RUNNING",
            "EVALUATING",
            "STARTING",
            "PENDING",
        }
        return {
            "trace": {},
            "status": "PENDING" if pending else "UNKNOWN",
            "provenance": "no_matching_execution_evidence",
            "tool_call_id": call_id,
        }


def _online_episode_page(
    run: dict[str, Any],
    run_path: Path,
    destination: Path,
    descriptors: list[dict[str, Any]],
    active: int,
) -> dict[str, Any]:
    """Adapt one persisted online run to the frozen RPent chat presentation."""
    destination.mkdir(parents=True, exist_ok=True)
    assets = destination / "assets"
    assets.mkdir(exist_ok=True)
    audits = list(run.get("planner_context_audits") or [])
    recorded = run.get("recorded_replay") is True
    robot_action_tools = {"execute_primitive", "recover", "reset"}
    action_index = 0
    observe_index = 0
    observe_traces = [
        row
        for row in (run.get("tool_trace") or [])
        if (row.get("command") or {}).get("action") == "observe"
    ]
    executed_count = 0
    rejected_count = 0
    execute_attempt_count = 0
    execute_call_count = 0
    copied: list[dict[str, Any]] = []
    cards: list[str] = []
    nav: list[str] = []
    # The compact production ToolResult deliberately omits the canonical WAM
    # instruction.  Recover it only for evaluator-side presentation from the
    # private execution audit; never project it back into Planner history.
    private_audits_path = run_path.parent / "loop" / "states" / "execution_audits.jsonl"
    private_audits: list[dict[str, Any]] = []
    if private_audits_path.is_file():
        for line in private_audits_path.read_text().splitlines():
            if line.strip():
                private_audits.append(json.loads(line))
    persisted_turns = _persisted_online_turns(run_path)
    action_evidence = _OnlineActionEvidence(run, run_path)
    status_audit = []
    if len(persisted_turns) > len(audits):
        audits.extend(persisted_turns[len(audits) :])
    previous_prompt = ""
    for turn, audit in enumerate(audits, 1):
        prompt = str(audit.get("submitted_prompt") or "")
        persisted_added = (
            persisted_turns[turn - 1].get("persisted_appended_input")
            if turn <= len(persisted_turns)
            else None
        )
        added = (
            str(persisted_added)
            if persisted_added is not None
            else prompt if turn == 1 else _prompt_delta(previous_prompt, prompt)
        )
        if added:
            displayed_added = added
        elif persisted_added is not None:
            displayed_added = (
                "NO NEW RPENT MESSAGE APPENDED · provider correction/retry "
                "used the unchanged persisted conversation"
            )
        else:
            displayed_added = (
                "GAP · appended provider input was not persisted; "
                "no approximation is shown"
            )
        previous_prompt = prompt
        calls = list(audit.get("accepted_tool_calls") or [])
        call = calls[0] if calls else None
        reason = str(
            audit.get("assistant_reason") or audit.get("raw_model_output") or ""
        )
        call_html = _tool_calls_html(calls)
        call_name = call.get("name") if call else "text_only"
        if call and call_name in robot_action_tools:
            action_index += 1
            matched = action_evidence.resolve(
                call,
                persisted_turns[turn - 1] if turn <= len(persisted_turns) else None,
            )
            trace = matched["trace"]
            execution_status = matched["status"]
            status_audit.append(
                {
                    "turn": turn,
                    "tool": call_name,
                    **{k: v for k, v in matched.items() if k != "trace"},
                }
            )
            result = trace.get("result") or {}
            args = call.get("arguments") or {}
            displayed_action = (
                display_action_lanes(args) if isinstance(args, dict) else {}
            )
            observing = all(
                (displayed_action.get(side) or {}).get("primitive") == "Observe"
                for side in ("left", "right")
            )
            policy_operation = any(
                lane.get("primitive") not in {"Reset", "Recover", "Observe"}
                for lane in displayed_action.values()
            )
            observed_steps = int(result.get("observed_steps") or 0) if observing else 0
            home_steps = (
                int(result.get("home_executed_action_steps") or 0) if observing else 0
            )
            executed_rows = (
                result.get("executed_rows") or result.get("executed_action_steps") or 0
            )
            executed = int(executed_rows) > 0 or observed_steps > 0 or home_steps > 0
            replayed = recorded and result.get("recorded_advanced") is True
            if replayed:
                call_html += (
                    '<p class="notice">顺序／参考匹配仅表示离线调用被接受，'
                    "不表示当前 Primitive 已成功。输入图像来自专家录像，"
                    "不是模型动作执行结果；抓取、放置及释放仍需独立视觉证据。</p>"
                )
            if call_name == "execute_primitive":
                instruction = result.get("canonical_instruction")
                if executed and policy_operation:
                    if instruction is None:
                        instruction = execution_instruction(args, private_audits)
                if observing:
                    instruction = "Observe · controller home/open followed by passive observation; no WAM instruction."
                elif displayed_action and not policy_operation:
                    instruction = (
                        "/".join(
                            sorted(
                                {
                                    lane["primitive"]
                                    for lane in displayed_action.values()
                                }
                            )
                        )
                        + " · controller posture return; no WAM instruction."
                    )
                elif execution_status == "REJECTED":
                    instruction = "NOT EXECUTED · rejected before WAM dispatch."
                call_html += (
                    '<div class="call-instruction"><b>Instruction</b>'
                    f'<p>{_text(instruction or "NOT RECORDED")}</p></div>'
                )
            executed_count += int(executed)
            rejected_count += int(execution_status == "REJECTED")
            if call_name == "execute_primitive":
                execute_attempt_count += 1
                execute_call_count += int(executed)
            # Keep zero-execution attempts in audit JSON, outside action cards.
            if not executed and not replayed:
                continue
            if observing and executed:
                call_html += (
                    f'<p class="notice">OBSERVE · {observed_steps} observed steps; '
                    f"{home_steps} home action steps; no WAM execution.</p>"
                )
                if result.get("error"):
                    call_html += (
                        f'<p class="banner">PARTIAL · {_text(result["error"])}</p>'
                    )
            if execution_status == "REJECTED":
                call_html += (
                    '<p class="banner">REJECTED · no execution.</p>'
                    f'<p class="notice">{_text(result.get("error") or result.get("failure_reason") or "No rejection detail was persisted.")}</p>'
                )
            if execution_status in {"UNKNOWN", "PENDING"}:
                call_html += (
                    '<p class="notice">'
                    + execution_status
                    + " · no matching persisted execution evidence; execution is not inferred.</p>"
                )
            elif execution_status == "NO_EXECUTION":
                call_html += '<p class="notice">NO_EXECUTION · persisted zero steps; no rejection cause recorded.</p>'
            elif execution_status == "NO_MOTION":
                call_html += '<p class="notice">NO_MOTION · already at target; no posture motion required.</p>'
            elif execution_status == "PARTIAL" and not observing:
                call_html += f'<p class="banner">PARTIAL · {int(executed_rows)} executed steps; {_text(result.get("error") or result.get("failure_reason"))}</p>'
            if executed and not observing:
                call_html += f'<p class="notice">EXECUTED · {int(executed_rows)} steps · state {_text(trace.get("step_idx", "legacy"))}.</p>'
            args = call.get("arguments") or {}
            # Current recover/reset are posture motions, not Primitive replay.
            # Do not project the prior resolved Primitive into their lanes.
            displayed_action = (
                display_action_lanes(args) if isinstance(args, dict) else {}
            )
            left = (displayed_action.get("left") or {}).get("primitive", "—")
            right = (displayed_action.get("right") or {}).get("primitive", "—")
            prefix = (
                "REPLAY"
                if replayed
                else (
                    execution_status
                    if not executed
                    else (
                        f"OBSERVE {observed_steps} steps"
                        if observing
                        else f"{executed_count}"
                    )
                )
            )
            compact_action = (
                call_name if call_name in {"recover", "reset"} else f"{left}+{right}"
            )
            nav.append(
                f'<a class="conversation-nav-subitem" href="#turn-{turn}">{prefix} · '
                f"{_text(compact_action)}</a>"
            )
        elif call and call_name == "observe":
            trace = (
                observe_traces[observe_index]
                if observe_index < len(observe_traces)
                else {}
            )
            observe_index += 1
            result = trace.get("result") or {}
            count = int(result.get("observed_steps") or 0)
            nav.append(
                f'<a class="conversation-nav-subitem" href="#turn-{turn}">Observe · {count} steps</a>'
            )
        input_stage = (
            ""
            if turn == 1
            else (
                '<section class="stage qwen-input"><p class="truth-note">'
                "本轮追加到 RPent 持久对话的输入，默认显示概要。</p>"
                f"{_appended_input_details(displayed_added)}"
                "<details><summary>非模型输入：提交上下文审计</summary>"
                f"<pre>{_text(_json_text(_display_audit(audit)))}</pre></details></section>"
                '<div class="flow-arrow">↓</div>'
            )
        )
        # Show the observation available BEFORE this assistant decision, using
        # persisted tool returns rather than the current call's future state.
        observation = (
            persisted_turns[turn - 1].get("input_observation")
            if turn <= len(persisted_turns)
            else None
        )
        input_figures = []
        if observation is not None:
            state_index = observation["step"]
            views = [("head_rgb.png", "Head")]
            if not observation["head_only"]:
                views += [
                    ("left_wrist_rgb.png", "Left Wrist"),
                    ("right_wrist_rgb.png", "Right Wrist"),
                ]
            states = run_path.parent / "loop/states"
            head_samples = (
                sorted((states / "observe_head" / f"{state_index:02d}").glob("*.png"))
                if observation["head_only"]
                else []
            )
            sources = (
                [(source, f"Head · {source.stem}") for source in head_samples]
                if head_samples
                else [
                    (states / folder / f"{state_index:02d}.png", label)
                    for folder, label in views
                ]
            )
            for index, (source, label) in enumerate(sources):
                if source.is_file():
                    name = f"input_{turn:03d}_{index}_{source.name}"
                    _copy_review_asset(source, assets / name)
                    copied.append(
                        {
                            "path": f"assets/{name}",
                            "sha256": _sha256(assets / name),
                            "role": f"decision_input_{turn}_{label}",
                        }
                    )
                    input_figures.append(
                        f'<figure><img loading="lazy" src="assets/{name}"><figcaption>{_text(label)}</figcaption></figure>'
                    )
                else:
                    input_figures.append(
                        f"<figure><figcaption>{_text(label)} · NOT RECORDED</figcaption></figure>"
                    )
        input_views = (
            '<div class="cameras">' + "".join(input_figures) + "</div>"
            if input_figures
            else '<p class="notice">本次决策前未持久化相机输入。</p>'
        )
        input_camera_block = (
            '<div class="decision-field decision-input-cameras">'
            "<h3>本次决策输入图像</h3>" + input_views + "</div>"
        )
        open_attr = " open" if call_name == "execute_primitive" else ""
        compact_class = "" if open_attr else " collapsed-turn"
        cards.append(
            f'<article class="page flow-step{compact_class}" id="turn-{turn}">'
            f'<details class="turn-details"{open_attr}>'
            f'<summary class="step-label">RPent turn {turn} · '
            f"{_text(call_name)}</summary>{input_stage}"
            '<section class="stage qwen-output">'
            f"{input_camera_block}"
            f'<div class="decision-field"><h3>reason</h3><p>{_text(reason)}</p></div>'
            f'<div class="decision-field"><h3>tool_call</h3>{call_html}</div>'
            "</section></details></article>"
        )
    episode_links = _episode_navigation(descriptors, active)
    status = str(run.get("status") or "UNKNOWN")
    timeline_rows = []
    for row in action_evidence.rows:
        result = row.get("result") or {}
        command = row.get("command") or {}
        action = str(command.get("action") or "unknown")
        if _execution_evidence_status(result) not in {"EXECUTED", "PARTIAL", "REPLAY"}:
            continue
        if action == "observe":
            timeline_rows.append(
                {
                    "condition": "Observe · passive native time; no policy Primitive",
                    "executed_steps": int(result.get("observed_steps") or 0),
                    "kind": "passive_observe",
                }
            )
            continue
        # Legacy recover re-dispatched a resolved Primitive and therefore
        # carried resolved_primitive. Current recover is a posture-return tool;
        # display its own command when no resolved Primitive exists.
        displayed_action = display_action_lanes(command)
        if all(
            (displayed_action.get(side) or {}).get("primitive") == "Observe"
            for side in ("left", "right")
        ):
            observed = int(result.get("observed_steps") or 0)
            home = int(result.get("home_executed_action_steps") or 0)
            timeline_rows.append(
                {
                    "condition": f"Observe · {observed} observed steps; {home} home action steps"
                    + (" · " + str(result["error"]) if result.get("error") else ""),
                    "executed_steps": observed + home,
                    "kind": "passive_observe" if observed or home else "rejected",
                }
            )
            continue
        reported_steps = int(
            result.get("executed_rows") or result.get("executed_action_steps") or 0
        )
        canonical_instruction = result.get("canonical_instruction")
        if (
            action == "execute_primitive"
            and reported_steps > 0
            and any(
                lane.get("primitive") not in {"Reset", "Recover", "Observe"}
                for lane in displayed_action.values()
            )
        ):
            if canonical_instruction is None:
                canonical_instruction = execution_instruction(command, private_audits)
        timeline_rows.append(
            {
                "condition": (
                    (action + " · " + str(canonical_instruction))
                    if canonical_instruction
                    else action
                    + (
                        " · posture motion"
                        if reported_steps > 0 and action in {"recover", "reset"}
                        else (
                            ""
                            if reported_steps > 0
                            else " · " + _execution_evidence_status(result)
                        )
                    )
                ),
                "canonical_instruction": canonical_instruction,
                "left": displayed_action.get("left"),
                "right": displayed_action.get("right"),
                "executed_steps": reported_steps,
                "kind": (
                    action
                    if action in {"recover", "reset"} and reported_steps > 0
                    else (
                        "primitive"
                        if reported_steps > 0
                        else _execution_evidence_status(result).lower()
                    )
                ),
            }
        )
    if recorded:
        timeline_rows = run["recorded_pred_rows"]
        gt_rows = run["recorded_gt_rows"]
        gt_manifest_path = _PROJECT_ROOT / run["recorded_cases_manifest"]
        gt_status = (
            f"PASS_FROZEN_{run['dispatch_steps']}_STEP_GRID; not physical dispatches"
            if run.get("dispatch_steps") in {24, 28}
            else "PASS_FROZEN_RECORDED_SEGMENTS; not physical dispatches"
        )
    elif run.get("reference_gt"):
        gt_rows, gt_manifest_path, gt_status = _reference_gt_rows(
            run["reference_gt"], run["task"]
        )
    else:
        gt_episode, gt_manifest_path, gt_status = _load_online_gt_timeline(run)
        gt_rows = _gt_timeline_rows(gt_episode) if gt_episode is not None else None
    if gt_rows is not None and run.get("reference_gt") and not recorded:
        shared_timeline_steps = None
        gt_timeline = f'<p class="notice">{_text(gt_status)}</p>' + _segments(
            gt_rows, gt=True
        )
        timeline = _segments(timeline_rows, gt=False)
    elif gt_rows is not None:
        aligned_gt, aligned_pred, shared_timeline_steps = _aligned_timeline_rows(
            gt_rows, timeline_rows
        )
        gt_timeline = _segments(aligned_gt, gt=True)
        timeline = _segments(aligned_pred, gt=False)
    else:
        shared_timeline_steps = None
        gt_timeline = f'<p class="notice">GAP · {_text(gt_status)}</p>'
        timeline = _segments(timeline_rows, gt=False)
    gt_instruction_rows = (
        _reference_gt_instruction_rows(gt_rows)
        if gt_rows is not None and run.get("reference_gt") and not recorded
        else gt_rows
    )
    instruction_compare = _primitive_instruction_compare(
        gt_instruction_rows,
        timeline_rows,
        gt_gap=gt_status if gt_rows is None else None,
    )
    if run.get("reference_gt") and not recorded:
        instruction_compare = (
            '<p class="notice">GT Instruct · complete 28-step windows; '
            "instruction selected at each window start; incomplete tail omitted.</p>"
            + instruction_compare
        )
    memory_learning_html, memory_learning = _online_memory_learning_evidence(run_path)
    if memory_learning is not None:
        nav.append(
            '<a class="primitive-nav" href="#memory-learning"><b>Learning</b></a>'
        )
    media = render_execution_media(run, run_path, destination)
    shared_timeline_attr = (
        f' data-shared-timeline="{shared_timeline_steps}"'
        if shared_timeline_steps is not None
        else ""
    )
    prompt_evidence = _online_prompt_evidence(run_path, audits)
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RPent · {_text(run.get("task"))}</title><style>{_RPENT_STYLE}{_learning_result_style()}{_execution_media_style()}
.review-fold>summary{{cursor:pointer;display:flex;align-items:center;gap:10px;list-style:none}}
.review-fold>summary::-webkit-details-marker{{display:none}}
.review-fold>summary::before{{content:"";flex:0 0 7px;width:7px;height:7px;border-right:2px solid currentColor;border-bottom:2px solid currentColor;transform:rotate(-45deg)}}
.review-fold[open]>summary::before{{transform:rotate(45deg)}}
.review-fold>summary h2{{margin:0;padding:0;line-height:1.4}}
.review-fold>summary{{margin-bottom:16px}}
.conversation-thread>.review-fold>summary{{padding:20px 30px 0}}
.appended-input summary{{cursor:pointer;overflow-wrap:anywhere;color:#365985}}
</style></head><body data-presentation-contract="{RPENT_CONVERSATION_PRESENTATION_CONTRACT}"><aside class="episodes"><h1>RPent Episodes</h1>{''.join(episode_links)}</aside><aside class="nodes"><a class="primitive-nav" href="#execution-video"><b>1.1 Video</b></a><a class="primitive-nav" href="#primitive-visualization"><b>1.2 Visuals</b></a><a class="primitive-nav timeline-nav" href="#timeline"><b>1.3 Timeline</b></a><a class="primitive-nav" href="#primitive-instruct"><b>1.4 Instruct</b></a><a class="primitive-nav" href="#conversation"><b>1.5 Conversation</b></a><div class="conversation-nav-children" role="group" aria-label="Conversation turns">{''.join(nav)}</div></aside><main><section class="page execution-media" id="execution-video"><h2>1.1 Video</h2>{media["video_html"]}</section><section class="page execution-media" id="primitive-visualization"><details class="review-fold" id="visuals-fold"><summary><h2>1.2 Visuals</h2></summary><div class="steps">{''.join(media["steps"])}</div></details></section><section class="page episode-timelines" id="timeline"{shared_timeline_attr}><h2>1.3 Timeline</h2><h3>Pred Timeline</h3>{timeline}<h3>GT Timeline</h3>{gt_timeline}</section><section class="page" id="primitive-instruct"><h2>1.4 Instruct</h2>{instruction_compare}</section><section class="conversation-thread" id="conversation"><details class="review-fold"><summary><h2 class="conversation-heading">1.5 Conversation</h2></summary><header class="page system-page" id="system-prompt"><div class="bootstrap-block"><details class="initial-qwen-input"><summary><b>{_text(prompt_evidence["summary"])}</b></summary><p class="truth-note">{_text(prompt_evidence["notice"])}</p><pre class="system-text">{_text(prompt_evidence["content"])}</pre></details><p class="notice">{_text(status)} · native success={_text(run.get("native_task_success"))} · {_text(run.get("error") or "no runtime error")}</p></div><details class="session-provenance"><summary>非模型输入：Session provenance</summary><pre>{_text(json.dumps({"task": run.get("task"), "episode": run.get("episode"), "source_status": status, "prompt_evidence_status": prompt_evidence["status"], "gt_timeline_status": gt_status, "gt_timeline_manifest": str(gt_manifest_path) if gt_manifest_path else None, "shared_timeline_steps": shared_timeline_steps, "incomplete_recovery": run.get("incomplete_recovery")}, indent=2))}</pre></details></header>{''.join(cards)}{memory_learning_html}</details></section></main>{_TIMELINE_LAYOUT_SCRIPT}{_EPISODE_NAV_SCROLL_SCRIPT}</body></html>"""
    page = re.sub(r"(<img\b[^>]*?)\bsrc=", r"\1data-src=", page)
    _publish_html(destination / "index.html", page)
    episode_manifest = {
        "schema": "awam-online-rpent-chat-review/v1",
        "presentation_contract": RPENT_CONVERSATION_PRESENTATION_CONTRACT,
        "status": "GENERATED",
        "visual_inspection": "NOT_RUN",
        "task": run.get("task"),
        "episode": run.get("episode"),
        "source_status": status,
        "native_task_success": run.get("native_task_success"),
        "qwen_turns": len(audits),
        "execute_attempts": execute_attempt_count,
        "execute_calls": execute_call_count,
        "robot_action_attempts": action_index,
        "robot_action_calls": executed_count,
        "rejected_attempts": rejected_count,
        "prompt_evidence_status": prompt_evidence["status"],
        "shared_timeline_steps": shared_timeline_steps,
        "gt_timeline_status": gt_status,
        "gt_timeline_manifest": (str(gt_manifest_path) if gt_manifest_path else None),
        "gt_timeline_manifest_sha256": (
            _sha256(gt_manifest_path) if gt_manifest_path else None
        ),
        "memory_learning": memory_learning,
        "execution_media": {
            key: value
            for key, value in media.items()
            if key not in {"steps", "video_html"}
        },
        "assets": copied,
        "source_run_manifest_sha256": _sha256(run_path),
        "renderer_source_sha256": _sha256(Path(__file__)),
        "action_execution_evidence": status_audit,
        "execution_status_counts": dict(
            __import__("collections").Counter(x["status"] for x in status_audit)
        ),
    }
    (destination / "review_manifest.json").write_text(
        json.dumps(episode_manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return episode_manifest


def render_online_runs(
    run_manifests: list[Path],
    output: Path,
    *,
    replace: bool = False,
    reuse_unchanged: bool = False,
) -> Path:
    """Render completed online AWAM runs through the shared RPent presentation."""
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        if not replace:
            raise FileExistsError(
                "online RPent review already exists; pass replace=True"
            )
        # Keep served episode URLs available throughout live refreshes.
    output.mkdir(parents=True, exist_ok=True)
    loaded = []
    pending_statuses = {
        "RUNNING",
        "EVALUATING",
        "STARTING",
        "STARTING_SIM",
        "QUEUED",
        "PENDING",
        "NOT_STARTED",
        "WAITING_GPU",
        "WAITING_INFERENCE_GPU",
        "LAUNCHING",
        "INITIALIZING",
    }
    for path in run_manifests:
        resolved = path.resolve()
        run = json.loads(resolved.read_text())
        if run.get("status") == "SKIPPED":
            run["review_pending"] = True
            run["review_navigation_group"] = "不评测"
        elif run.get("status") in pending_statuses:
            run["review_pending"] = True
            run["review_navigation_group"] = "进行中"
        else:
            if not run.get("prediction_comparison_video") and any(
                clip.get("online_gt_comparison")
                for clip in run.get("prediction_videos", [])
            ):
                from awam.evaluation.prediction_video import concatenate_comparisons

                concatenate_comparisons(resolved)
                run = json.loads(resolved.read_text())
            run = _recover_incomplete_online_run(run, resolved)
            run["review_navigation_group"] = (
                "成功" if run.get("native_task_success") is True else "失败"
            )
        loaded.append((resolved, run))
    group_order = {"进行中": 0, "成功": 1, "失败": 2, "不评测": 3}
    loaded.sort(
        key=lambda item: (
            not item[1].get("review_default", False),
            item[1].get("review_navigation_panel_order", 100),
            group_order[item[1]["review_navigation_group"]],
            item[1].get("source_episode_count") != 100,
            str(item[1].get("task") or "").casefold(),
        )
    )
    descriptors = []
    used_slugs: set[str] = set()
    for index, (_, run) in enumerate(loaded):
        backend = str(
            run.get("planner_model") or run.get("planner_provider") or "rpent"
        )
        backend_label = backend.rsplit("/", 1)[-1]
        backend_slug = re.sub(r"[^a-z0-9]+", "_", backend_label.lower()).strip("_")
        base_slug = f'{run.get("task")}__episode{run.get("episode")}__{backend_slug}'
        if run.get("review_variant"):
            variant_slug = re.sub(
                r"[^a-z0-9]+", "_", str(run["review_variant"]).lower()
            ).strip("_")
            base_slug += "__" + variant_slug
        slug = base_slug
        suffix = 2
        while slug in used_slugs:
            slug = f"{base_slug}_{suffix}"
            suffix += 1
        used_slugs.add(slug)
        descriptors.append(
            {
                "task": run.get("task"),
                "episode": run.get("episode"),
                "status": run.get("status"),
                "backend": backend,
                "label": str(run.get("task") or "unknown_task"),
                "navigation_group": run["review_navigation_group"],
                "navigation_panel": run.get("review_navigation_panel"),
                "navigation_capabilities": run.get("review_navigation_capabilities"),
                "result_source": run.get("review_result_source"),
                "result_markers": run.get("review_result_markers", False),
                "current_retest": run.get("review_current_retest", False),
                "result_source_path": run.get("review_result_source_path"),
                "variant": run.get("review_variant"),
                "cohort": run.get("review_task_cohort"),
                "open_task": run.get("open_task", False),
                "source_episode_count": run.get("source_episode_count"),
                "failure_error": str(run.get("error") or ""),
                "failure_reason": (
                    "场景重置失败"
                    if "RpcError: env.reset" in str(run.get("error"))
                    else (
                        "仿真 RPC 异常"
                        if "RpcError: env." in str(run.get("error"))
                        else (
                            "仿真服务启动失败"
                            if run.get("status") == "SIM_START_ERROR"
                            else (
                                "原生任务成功判定为 false"
                                if run.get("status") == "FAIL"
                                else (
                                    "运行异常，原因待核查"
                                    if run["review_navigation_group"] == "失败"
                                    else ""
                                )
                            )
                        )
                    )
                ),
                "failure_category": (
                    _online_failure_category(run)
                    if run["review_navigation_group"] == "失败"
                    else None
                ),
                "slug": slug,
            }
        )
    results = []
    for index, (path, run) in enumerate(loaded):
        destination = (
            output if index == 0 else output / "episodes" / descriptors[index]["slug"]
        )
        cached_path = destination / "review_manifest.json"
        page_path = destination / "index.html"
        cached = None
        if (
            reuse_unchanged
            and not run.get("review_pending")
            and cached_path.is_file()
            and page_path.is_file()
        ):
            try:
                previous = json.loads(cached_path.read_text())
                if previous.get("source_run_manifest_sha256") == _sha256(
                    path
                ) and previous.get("renderer_source_sha256") == _sha256(Path(__file__)):
                    # Media may be finalized after the terminal run manifest.
                    media = [
                        run.get("execution_video"),
                        run.get("prediction_comparison_video"),
                        *(run.get("prediction_videos") or []),
                    ]
                    changed_media = False
                    for item in media:
                        value = item.get("path") if isinstance(item, dict) else item
                        if isinstance(value, str):
                            try:
                                source = _asset_source(value, path)
                            except ValueError:
                                changed_media = True
                            else:
                                if (
                                    source.stat().st_mtime_ns
                                    > cached_path.stat().st_mtime_ns
                                ):
                                    changed_media = True
                    if not changed_media:
                        cached = previous
            except (ValueError, OSError, TypeError):
                pass
        if cached is not None:
            # Refresh navigation status cheaply while preserving the actual page evidence.
            navigation = (
                '<aside class="episodes"><h1>RPent Episodes</h1>'
                + "".join(_episode_navigation(descriptors, index))
                + "</aside>"
            )
            page = re.sub(
                r'<aside class="episodes">.*?</aside>',
                lambda _: navigation,
                page_path.read_text(),
                count=1,
                flags=re.DOTALL,
            )
            _publish_html(page_path, page)
            results.append(cached)
        else:
            results.append(
                _pending_episode_page(run, destination, descriptors, index)
                if run.get("review_pending")
                else _online_episode_page(run, path, destination, descriptors, index)
            )
    # The first episode also has a stable subpage URL when it moves to the root.
    if descriptors:
        alias = output / "episodes" / descriptors[0]["slug"]
        alias.mkdir(parents=True, exist_ok=True)
        _publish_html(
            alias / "index.html",
            '<!doctype html><html><head><meta charset="utf-8">'
            '<meta http-equiv="refresh" content="0;url=../../index.html">'
            '</head><body><a href="../../index.html">Open episode</a></body></html>',
        )
    collection = {
        "schema": RPENT_CONVERSATION_COLLECTION_SCHEMA,
        "presentation_contract": RPENT_CONVERSATION_PRESENTATION_CONTRACT,
        "status": "GENERATED",
        "visual_inspection": "NOT_RUN",
        "episode_count": len(results),
        "episodes": results,
        "claim_boundary": "Rendered persisted RPent evidence; generation is not human acceptance.",
    }
    (output / "collection_manifest.json").write_text(
        json.dumps(collection, indent=2, ensure_ascii=False) + "\n"
    )
    return output / "index.html"


def render_offline_memory_run(source: Path, output: Path) -> Path:
    """Adapt frozen one-decision evidence to the shared RPent presentation.

    These are independent recorded observation cases, never an executed episode.
    Persisted local terminal messages are distinguished from provider responses.
    """
    from awam.evaluation.offline_decision import load_frozen

    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    run_path = source / "run_manifest.json"
    run = json.loads(run_path.read_text())
    continuous = run.get("schema") in {
        "awam-continuous-offline-memory/v1",
        "awam-continuous-offline-memory/v2",
    }
    if continuous:
        return render_recorded_memory_run(source, output)
    if run.get("schema") != "awam-memory-offline-run/v1":
        raise ValueError("expected offline Memory run")
    frozen = _PROJECT_ROOT / run["frozen"]
    if _sha256(frozen / "manifest.json") != run["cases_manifest_sha256"]:
        raise ValueError("frozen manifest hash mismatch")
    _, all_cases = load_frozen(frozen)
    by_id = {case["case_id"]: case for case in all_cases}
    case_ids = run["case_ids"]
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("empty or duplicate offline case IDs")
    # Verify source evidence exists before creating the collection.
    evidence = {}
    for case_id in case_ids:
        case = by_id[case_id]
        directory = source / "cases" / case_id
        files = {
            name: directory / name
            for name in (
                "conversation.json",
                "native_messages.json",
                "provider_audit.json",
                "prompt.json",
                "diagnosis.json",
            )
        }
        evidence[case_id] = (
            case,
            files,
            {name: _sha256(path) for name, path in files.items()},
        )
    output.mkdir(parents=True)
    reviews = []
    for active, case_id in enumerate(case_ids):
        case, files, hashes = evidence[case_id]
        destination = output if active == 0 else output / "episodes" / case_id
        destination.mkdir(parents=True, exist_ok=True)
        assets = destination / "assets"
        assets.mkdir()
        messages = json.loads(files["conversation.json"].read_text())
        audits = json.loads(files["provider_audit.json"].read_text())
        prompt = json.loads(files["prompt.json"].read_text())
        diagnosis = json.loads(files["diagnosis.json"].read_text())
        visuals, copied = [], []
        history_observations = case["history"]
        endpoint_roles = {}
        if "expert_segments" in case:
            unique = {}
            for segment in case["expert_segments"]:
                for role in ("start", "end"):
                    observation = segment[role]
                    unique[observation["frame"]] = observation
                    endpoint_roles.setdefault(observation["frame"], []).append(role)
            history_observations = [unique[frame] for frame in sorted(unique)]
        for observation in [*history_observations, case["current"]]:
            figures = []
            for view, label in (
                ("head", "Head"),
                ("left_wrist", "Left Wrist"),
                ("right_wrist", "Right Wrist"),
            ):
                image = frozen / observation["images"][view]
                name = f'frame_{observation["frame"]:06d}_{view}.png'
                _copy_review_asset(image, assets / name)
                copied.append(
                    {"path": f"assets/{name}", "sha256": _sha256(assets / name)}
                )
                figures.append(
                    f'<figure><img src="assets/{name}" alt="{label}"><figcaption>{label}</figcaption></figure>'
                )
            role = (
                "Current observation"
                if observation["frame"] == case["frame"]
                else "Recorded past context"
            )
            if observation["frame"] in endpoint_roles:
                role += " · expert segment " + "/".join(
                    endpoint_roles[observation["frame"]]
                )
            visuals.append(
                '<article class="step"><div class="step-caption">'
                f'<b>{role} · frame {observation["frame"]}</b></div><div class="main-view">{figures[0]}</div>'
                f'<div class="support-views">{"".join(figures[1:])}</div></article>'
            )
        turns, pending, nav = [], [], []
        turn = 0
        for index, message in enumerate(messages):
            if message.get("role") != "assistant":
                pending.append(message)
                continue
            turn += 1
            reason, calls = _tool_parts(message)
            local = turn > len(audits)
            audit = (
                audits[turn - 1]
                if not local
                else {"origin": "local RPent termination; not a DS response"}
            )
            added = "\n\n".join(_message_content(item) for item in pending)
            pending = []
            following = []
            for item in messages[index + 1 :]:
                if item.get("role") == "assistant":
                    break
                if item.get("role") == "tool":
                    following.append(item)
            call_html = _tool_calls_html(
                [
                    {"name": call.get("name"), "arguments": call.get("input") or {}}
                    for call in calls
                ]
            )
            if any(call.get("name") == "execute_primitive" for call in calls):
                call_html += (
                    '<div class="call-instruction"><b>Instruction · persisted diagnostic resolution</b>'
                    f'<p>{_text(diagnosis.get("canonical_instruction") or "NOT RECORDED")}</p></div>'
                    '<p class="notice">OFFLINE INTENTION · executed_rows=0 · no post-execution observation</p>'
                )
            results = "".join(
                '<div class="stage toolkit-result"><h3>Toolkit result · '
                f'{_text(item.get("name"))}</h3><pre>{_text(_message_content(item))}</pre>'
                "<details><summary>原始持久化 message</summary>"
                f"<pre>{_text(_persisted_message_text(item))}</pre></details></div>"
                for item in following
            )
            label = (
                "RPent local termination · 非 DS 响应"
                if local
                else "DS · " + ", ".join(call.get("name", "") for call in calls)
            )
            opened = (
                " open" if calls and calls[0].get("name") == "execute_primitive" else ""
            )
            turns.append(
                f'<article class="page flow-step" id="turn-{turn}"><details class="turn-details"{opened}>'
                f'<summary class="step-label">RPent turn {turn} · {_text(label)}</summary>'
                '<section class="stage qwen-input">'
                + (
                    _appended_input_details(added or "NO NEW MESSAGE")
                    if turn > 1
                    else "<p>Initial input shown once above.</p>"
                )
                + "<details><summary>非模型输入：Context audit</summary>"
                f'<pre>{_text(_json_text(audit))}</pre></details></section><div class="flow-arrow">↓</div>'
                f'<section class="stage qwen-output"><h3>reason</h3><p>{_text(reason)}</p>'
                f"<h3>tool_call</h3>{call_html}</section>{results}</details></article>"
            )
            nav.append(
                f'<a class="conversation-nav-subitem" href="#turn-{turn}">{turn} · {_text(label)}</a>'
            )
        links = []
        for index, other in enumerate(case_ids):
            href = (
                ("index.html" if index == 0 else f"episodes/{other}/index.html")
                if active == 0
                else ("../../index.html" if index == 0 else f"../{other}/index.html")
            )
            other_case = by_id[other]
            links.append(
                f'<div class="episode {"active" if active == index else ""}"><span>{_text(other_case["task"].replace("_", " "))}</span>'
                f'<small>episode {other_case["episode"]} · frame {other_case["frame"]}</small>'
                f'<a class="episode-open" href="{href}">→</a></div>'
            )
        initial = prompt.get("system_prompt") or "NOT RECORDED"
        first_user = _message_content(messages[0]) if messages else "NOT RECORDED"
        timeline = "".join(
            f'<li>Recorded frame {obs["frame"]} · '
            f'{_text(_json_text(obs.get("expert_action"))) if obs.get("expert_action") else "observation only"}</li>'
            for obs in case["history"]
        )
        if "expert_segments" in case:
            timeline = "".join(
                f'<li>Expert segment {segment["interval"][0]}–{segment["interval"][1]} · '
                f'{_text(segment.get("instruction") or _json_text(segment["annotated_lanes"]))}'
                " · runtime execution UNKNOWN · completion UNVERIFIED · call count UNKNOWN</li>"
                for segment in case["expert_segments"]
            )
        raw_links = " · ".join(
            f'<a href="{_image_url(path, destination)}">{_text(name)}</a>'
            for name, path in files.items()
        )
        sections = [
            ("execution-video", "1.1 Video"),
            ("primitive-visualization", "1.2 Visuals"),
            ("timeline", "1.3 Timeline"),
            ("primitive-instruct", "1.4 Instruct"),
            ("conversation", "1.5 Conversation"),
        ]
        mode_notice = "independent one-decision case"
        context_notice = "First robot-tool intention only. No executed timeline or future observation."
        page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RPent · {_text(case_id)}</title><style>{_RPENT_STYLE}{_execution_media_style()}</style></head>
<body class="offline-review" data-presentation-contract="{RPENT_CONVERSATION_PRESENTATION_CONTRACT}"><aside class="episodes"><h1>RPent Offline Cases</h1>{''.join(links)}</aside><aside class="nodes">{''.join(f'<a class="primitive-nav" href="#{anchor}"><b>{label}</b></a>' for anchor, label in sections)}<div class="conversation-nav-children">{''.join(nav)}</div></aside><main>
<section class="page execution-media" id="execution-video"><h2>1.1 Video</h2><p class="video-unavailable">NOT RECORDED · offline diagnostic without robot execution.</p></section>
<section class="page execution-media" id="primitive-visualization"><details class="review-fold" id="visuals-fold"><summary><h2>1.2 Visuals</h2></summary><p>Recorded past/current observations only; no predicted future or post-execution frames.</p><div class="steps">{''.join(visuals)}</div></details></section>
<section class="page" id="timeline"><h2>1.3 Timeline</h2><p class="notice">OFFLINE · {mode_notice} · {_text(run['planner_model'])} · {_text(diagnosis['status'])} · physical execution=0</p><h3>Recorded observations</h3><ol>{timeline}</ol><p>Current frame {case['frame']} · {context_notice}</p></section>
<section class="page" id="primitive-instruct"><h2>1.4 Instruct</h2><p>{_text(case['task_instruction'])}</p><h3>Recorded intention</h3><pre>{_text(diagnosis.get('canonical_instruction') or 'NOT RECORDED')}</pre><details><summary>Private annotation reference · 非模型输入，非唯一正确动作</summary><pre>{_text(case['reference']['instruction'])}</pre></details></section>
<section id="conversation" class="conversation-thread"><details class="review-fold"><summary><h2 class="conversation-heading">1.5 Conversation</h2></summary><header class="page system-page"><div class="bootstrap-block"><details class="initial-qwen-input"><summary>Initial model input · persisted System + first RPent user message</summary><p>持久化的 provider-neutral 输入；不是 byte-exact HTTP 请求。图像见 Visuals，完整 SDK 消息见下方链接。</p><pre>{_text(initial)}\n\n{_text(first_user)}</pre></details></div><details class="session-provenance"><summary>非模型输入：Source evidence</summary><p>{raw_links}</p><pre>{_text(_json_text(hashes))}</pre></details></header>{''.join(turns)}</section></main>{_EPISODE_NAV_SCROLL_SCRIPT}</body></html>"""
        _publish_html(destination / "index.html", page)
        review = {
            "case_id": case_id,
            "source_sha256": hashes,
            "provider_turns": len(audits),
            "persisted_assistant_messages": turn,
            "physical_execution": False,
            "assets": copied,
        }
        reviews.append(review)
    collection = {
        "schema": RPENT_CONVERSATION_COLLECTION_SCHEMA,
        "presentation_contract": RPENT_CONVERSATION_PRESENTATION_CONTRACT,
        "status": "GENERATED",
        "mode": "offline_one_decision",
        "case_count": len(reviews),
        "source_run_manifest_sha256": _sha256(run_path),
        "cases": reviews,
        "visual_inspection": "NOT_RUN",
    }
    (output / "collection_manifest.json").write_text(
        json.dumps(collection, ensure_ascii=False, indent=2) + "\n"
    )
    return output / "index.html"


def _recorded_gt_timeline_rows(compositions: list[dict]) -> list[dict]:
    """Display actual source intervals independently of the 28-row decision grid."""
    from awam.planner.primitives import primitive_lane_call
    from awam.contracts.robodojo import QUIET

    rows = []
    for source in sorted(compositions, key=lambda row: row["interval"][0]):
        start, end = source["interval"]
        action = {
            side: primitive_lane_call(lane, benchmark="robodojo")
            for side, lane in source["normalized_lanes"].items()
        }
        instruction = source["instruction"]
        if not instruction and source.get("status") == "SLOT_POLICY_REJECTED":
            instruction = "SLOT_POLICY_REJECTED · source has no released instruction"
        if not instruction and source.get("status") == "RESAMPLING_BOUNDARY_GAP":
            instruction = "Source resampling boundary · no supervised action reference"
        if not instruction:
            lanes = source["normalized_lanes"]
            if source.get("status") != "NO_MANIPULATION" or any(
                lane["primitive"] not in QUIET for lane in lanes.values()
            ):
                raise ValueError(
                    "GT manipulation segment is missing its source instruction"
                )
            instruction = "Source phase (no manipulation instruction) · " + "; ".join(
                f"{side}: {lanes[side]['primitive']}"
                for side in ("left", "right")
                if side in lanes
            )
        rows.append(
            {
                "source_interval": [start, end],
                "timeline_weight": end - start + 1,
                "kind": (
                    "observe"
                    if all(
                        lane.get("primitive") in {"Observe", "inactive"}
                        for lane in source["normalized_lanes"].values()
                    )
                    and any(
                        lane.get("primitive") == "Observe"
                        for lane in source["normalized_lanes"].values()
                    )
                    else "primitive"
                ),
                "released_wam_condition": instruction,
                **{
                    side: (
                        {"primitive": source["normalized_lanes"][side]["primitive"]}
                        if source["normalized_lanes"][side].get("primitive")
                        in {"Reset", "Observe"}
                        else lane.model_dump(exclude_none=True) if lane else None
                    )
                    for side, lane in action.items()
                },
            }
        )
    return rows


def _recorded_gt_dispatch_rows(episode: dict, compositions: list[dict]) -> list[dict]:
    """Project the same start-frame GT used by evaluation onto configured full-prefix calls.

    Source annotations ground labels, but never determine dispatch widths.
    Keep repeats across grid windows; a short tail is not a dispatch.
    """
    source_rows = _recorded_gt_timeline_rows(compositions)
    steps = episode.get("dispatch_steps", 28)
    rows = []
    for index, case in enumerate(episode["cases"]):
        frame = index * steps
        if case["frame"] != frame:
            raise ValueError(f"GT dispatch is not on the frozen {steps}-row grid")
        candidates = [
            r
            for r in source_rows
            if r["source_interval"][0] <= frame <= r["source_interval"][1]
        ]
        if len(candidates) != 1:
            raise ValueError("GT dispatch lacks a unique source annotation")
        source = candidates[0]
        reference = case["reference"]
        if source["source_interval"] != reference["interval"] or (
            reference.get("instruction")
            and source["released_wam_condition"] != reference["instruction"]
        ):
            quiet = next(
                (
                    r
                    for r in compositions
                    if r["interval"][0] <= frame <= r["interval"][1]
                ),
                {},
            )
            incoming = [
                r
                for r in source_rows
                if frame < r["source_interval"][0] < frame + steps
                and r["released_wam_condition"] == reference.get("instruction")
            ]
            if (
                episode.get("benchmark") == "real_robot"
                and quiet.get("status") == "NO_MANIPULATION"
                and quiet.get("action") is None
                and quiet.get("normalized_lanes")
                and all(
                    lane.get("primitive") == "inactive"
                    for lane in quiet["normalized_lanes"].values()
                )
                and len(incoming) == 1
                and reference["interval"] == [frame, incoming[0]["source_interval"][1]]
            ):
                source = dict(incoming[0], leading_inactive_interval=quiet["interval"])
            else:
                raise ValueError(
                    "GT dispatch disagrees with frozen evaluation reference"
                )
        rows.append(
            {
                **source,
                "annotation_interval": source["source_interval"],
                "source_interval": [frame, frame + steps - 1],
                "timeline_weight": steps,
            }
        )
    return rows


_RECORDED_ERROR_GROUPS = (
    "参考操作顺序不一致",
    "录像覆盖不足／顺序未验证完",
    "参考顺序已覆盖（非物理成功）",
    "离线窗口跨操作",
    "离线预算／轨迹冲突",
    "观察过晚／跳过操作",
    "抓放阶段切换",
    "交接遗漏／协同方式",
    "左右臂选择／独立组合",
    "对象选择／命名",
    "对象／目标指代不确定",
    "其他操作类型选择",
    "放置目标／动作参数",
    "Recover／Reset分支",
    "调用格式／缺少参数",
    "GT能力缺口／源阶段限制",
    "基础设施异常",
    "其他停止",
    "完整操作网格（非物理成功）",
    "运行中",
)


def _recorded_error_group(result: dict) -> str:
    """Classify the recorded stop mechanism; never assert physical failure."""
    status = result.get("status", "")
    # Sequence scoring is independent of the frame-local annotation below.
    # Do not diagnose a Grasp/Place error from a different reference clock.
    if status == "SEQUENCE_MATCHED":
        return "参考顺序已覆盖（非物理成功）"
    if status == "SEQUENCE_INCOMPLETE_AT_RECORDING_END":
        return "录像覆盖不足／顺序未验证完"
    if status == "SEQUENCE_ORDER_MISMATCH":
        return "参考操作顺序不一致"
    rows = result.get("records") or []
    last = rows[-1] if rows else {}
    semantic = last.get("semantic_equivalence") or {}
    if (
        status in {"INFRASTRUCTURE_ERROR", "MODEL_OUTPUT_TOKEN_LIMIT"}
        or result.get("infrastructure_error")
        or semantic.get("error_type")
    ):
        return "基础设施异常"
    if (
        status == "PLANNER_STOPPED_OR_BUDGET"
        and "timed out" in str(result.get("planner_error", "")).lower()
    ):
        return "基础设施异常"
    if (last.get("recorded_budget_conflict") or {}).get(
        "code"
    ) == "RECORDED_OPERATION_BUDGET_CONFLICT":
        return "离线预算／轨迹冲突"
    if status == "MODEL_TOOL_SCHEMA_ERROR":
        return "调用格式／缺少参数"
    if (
        status == "GT_MISMATCH"
        and not last.get("matched")
        and (last.get("recorded_window_conflict") or {}).get("code")
        == "RECORDED_STRIKE_WINDOW_CROSSED_TARGET"
    ):
        return "离线窗口跨操作"
    if status in {
        "REFERENCE_CAPABILITY_GAP",
        "UNSUPPORTED_REFERENCE_NON_MANIPULATION",
        "RESET_OBSERVATION_UNAVAILABLE",
        "RECOVER_OBSERVATION_UNAVAILABLE",
        "OBSERVE_HOME_EVIDENCE_UNAVAILABLE",
        "RECORDING_EVIDENCE_UNAVAILABLE",
        "OBSERVATION_ONLY_RECORDING_LIMIT",
        "RESET_ONLY_RECORDING_LIMIT",
    }:
        return "GT能力缺口／源阶段限制"
    if result.get("skipped_manipulation_windows", 0) or status in {
        "MISSED_MANIPULATION_START",
        "OBSERVATION_INCOMPLETE",
    }:
        return "观察过晚／跳过操作"
    if status in {
        "TAIL_SHORTER_THAN_24",
        "TAIL_SHORTER_THAN_28",
        "GT_GRID_MATCHED",
        "BOUNDARY_GRID_MATCHED",
    }:
        return "完整操作网格（非物理成功）"
    decision = last.get("decision") or {}
    reference = last.get("reference") or {}
    expected = reference.get("action") or {}
    actual = decision.get("arguments") or {}
    if decision.get("tool") == "observe" or (
        not expected and reference.get("annotated_lanes")
    ):
        return "观察过晚／跳过操作"
    if decision.get("tool") in {"recover", "reset"}:
        return "Recover／Reset分支"
    if status == "SEMANTIC_UNCERTAIN":
        return "对象／目标指代不确定"
    sides = ("left", "right", "both", "dual_arm")
    ps = {side for side in sides if isinstance(actual.get(side), dict)}
    rs = {side for side in sides if isinstance(expected.get(side), dict)}
    ptypes = {actual[side].get("primitive") for side in ps}
    rtypes = {expected[side].get("primitive") for side in rs}
    if "Handover" in ptypes | rtypes and (ptypes != rtypes or ps != rs):
        return "交接遗漏／协同方式"
    placement = {"Place", "place_precise"}
    if (
        ptypes == {"Grasp"}
        and rtypes
        and rtypes <= placement
        or rtypes == {"Grasp"}
        and ptypes
        and ptypes <= placement
    ):
        return "抓放阶段切换"
    if bool({"both", "dual_arm"} & ps) != bool({"both", "dual_arm"} & rs):
        return "交接遗漏／协同方式"
    if ptypes != rtypes:
        return (
            "放置目标／动作参数" if ptypes | rtypes <= placement else "其他操作类型选择"
        )
    if ps != rs:
        return "左右臂选择／独立组合"
    if ps:
        if any(
            actual[side].get("object") != expected[side].get("object") for side in ps
        ):
            return "对象选择／命名"
        return "放置目标／动作参数"
    return "其他停止"


def _recorded_prediction_text(row: dict) -> str:
    """Display attempted instructions independently of executable capabilities."""
    if row.get("instruction"):
        args = row.get("decision", {}).get("arguments") or {}
        resets = [
            side
            for side in ("left", "right")
            if isinstance(args.get(side), dict)
            and args[side].get("primitive") == "Reset"
        ]
        legacy_reset = args.get("reset_arm")
        if legacy_reset:
            resets.append(legacy_reset)
        return row["instruction"] + (
            f' Concurrent controller Reset: {", ".join(resets)} (not WAM).'
            if resets
            else ""
        )
    decision = row.get("decision") or {}
    name = decision.get("tool", "unknown")
    if name != "execute_primitive":
        return {
            "observe": "Observe the scene.",
            "recover": "Recover to the current anchor.",
            "reset": "Reset the robot posture.",
        }.get(name, "Requested tool: " + str(name))
    clauses = []
    arguments = decision.get("arguments") or {}
    if not isinstance(arguments, dict):
        return "调用格式错误 · execute_primitive arguments are not an object."
    if "INVALID_JSON" in arguments:
        return "调用格式错误 · execute_primitive arguments contain invalid JSON."
    missing = []
    malformed = False
    for side in ("left", "right", "both", "dual_arm"):
        lane = arguments.get(side)
        if lane is not None and not isinstance(lane, dict):
            malformed = True
        if not isinstance(lane, dict):
            continue
        if lane.get("primitive") == "Reset":
            clauses.append(f"Reset the {side} arm directly (controller, not WAM).")
            continue
        for key in ("primitive", "object"):
            if not lane.get(key):
                missing.append(side + "." + key)
        primitive = str(lane.get("primitive") or "unknown")
        obj = str(lane.get("object") or "(object unspecified)")
        ref = str(lane.get("reference") or "")
        params = lane_modifier_fields(lane)
        if not isinstance(params, dict):
            malformed = True
            params = {}
        if (
            primitive
            in {
                "Place",
                "place_precise",
                "Carry",
                "Push",
                "Pour",
                "Twist",
                "Insert",
                "Use_tool",
                "operate_device",
            }
            and not ref
        ):
            missing.append(side + ".reference")
        required_parameters = {
            "Handover": ("giver_arm", "receiver_arm"),
            "Twist": ("direction",),
            "Strike": ("tool",),
            "Use_tool": ("effect", "goal"),
        }.get(primitive, ())
        missing.extend(
            side + "." + key for key in required_parameters if not params.get(key)
        )
        arm = (
            "with both arms" if side in {"both", "dual_arm"} else f"with the {side} arm"
        )
        if (
            primitive == "Handover"
            and side in {"both", "dual_arm"}
            and all(
                params.get(key) in {"left", "right"}
                for key in ("giver_arm", "receiver_arm")
            )
        ):
            clause = (
                f"Pass {obj} from the {params['giver_arm']} arm "
                f"to the {params['receiver_arm']} arm, releasing it only after "
                "the receiving arm holds it"
            )
        elif primitive in {"Grasp", "Place", "place_precise", "Carry", "Hold", "Close"}:
            verb = {
                "Grasp": "Grasp",
                "Place": "Place",
                "place_precise": "Precisely place",
                "Carry": "Move",
                "Hold": "Hold",
                "Close": "Close",
            }[primitive]
            if primitive == "Place" and params.get("precise") is True:
                verb = "Precisely place"
            clause = f"{verb} {obj}" + (f" {ref}" if ref else "") + " " + arm
        else:
            # Incomplete transfers must not be presented as valid paired Handover.
            clause = f"{primitive} {obj} {arm}"
            if ref:
                clause += "; reference: " + ref
        display_params = {
            k: v
            for k, v in params.items()
            if not (
                primitive == "Handover"
                and side in {"both", "dual_arm"}
                and k in {"giver_arm", "receiver_arm"}
            )
        }
        if display_params:
            clause += (
                " ("
                + ", ".join(
                    (
                        k + "=" + str(v).lower()
                        if isinstance(v, bool)
                        else k + "=" + str(v)
                    )
                    for k, v in sorted(display_params.items())
                )
                + ")"
            )
        clauses.append(clause)
    if malformed:
        prefix = "调用格式错误 · "
    elif missing or not clauses:
        prefix = (
            "未解析指令 · 缺少参数："
            + ", ".join(missing or ["left/right/both"])
            + " · "
        )
    else:
        prefix = ""
    instruction = (
        (
            clauses[0]
            + "".join(", and " + part[0].lower() + part[1:] for part in clauses[1:])
            + "."
        )
        if clauses
        else "No arm operation supplied."
    )
    return prefix + instruction


def _recorded_review_audits(result, traces, episode):
    """Keep a legacy refused Observe visible using its exact persisted zero-action trace."""
    records = list(result["records"])
    if len(traces) <= len(records):
        return records
    tail = traces[-1]
    command = tail.get("command", {})
    returned = tail.get("result", {})
    frame = tail.get("state", {}).get("action_step")
    observe = command.get("action") == "observe" or (
        command.get("action") == "execute_primitive"
        and all(
            command.get(side) == {"primitive": "Observe"} for side in ("left", "right")
        )
    )
    case = next((c for c in episode["cases"] if c["frame"] == frame), None)
    if (
        len(traces) == len(records) + 1
        and observe
        and case is not None
        and result.get("status") == "OBSERVE_HOME_EVIDENCE_UNAVAILABLE"
        and frame == result.get("current_frame")
        and returned.get("error")
        and returned.get("observed_steps") == 0
        and returned.get("executed_action_steps") == 0
    ):
        records.append(
            dict(
                frame=frame,
                case_id=case["case_id"],
                decision={"tool": "observe", "arguments": {}},
                reference=case["reference"],
                status=result["status"],
                matched=False,
                strict_matched=False,
                advanced=False,
                recorded_rows=0,
                physical_execution=False,
                instruction=None,
                review_audit_gap="Replay audit row absent; refused Observe evidenced only by persisted zero-execution tool trace",
                error=returned["error"],
            )
        )
        return records
    raise ValueError("recorded state/action audit count mismatch")


def _prepare_recorded_memory_run(source: Path) -> tuple[list, str]:
    """Project recorded evidence into the online renderer; no separate HTML UI."""
    from copy import deepcopy
    from awam.evaluation.offline_episode import load_episodes

    source = source.resolve()
    source_manifest = source / "run_manifest.json"
    identity = json.loads(source_manifest.read_text())
    frozen = _PROJECT_ROOT / identity["frozen"]
    if _sha256(frozen / "manifest.json") != identity["cases_manifest_sha256"]:
        raise ValueError("frozen manifest hash mismatch")
    _, episodes = load_episodes(frozen)
    frozen_manifest = json.loads((frozen / "manifest.json").read_text())
    dataset = _PROJECT_ROOT / frozen_manifest["dataset"]
    release = json.loads((dataset / "dataset_manifest.json").read_text())
    real_replay = frozen_manifest.get("benchmark") == "real_robot"
    compositions = (
        frozen / "gt_compositions.jsonl"
        if real_replay
        else dataset / "compositions.jsonl"
    )
    expected_digest = (
        frozen_manifest["artifacts_sha256"]["gt_compositions.jsonl"]
        if real_replay
        else release["artifacts_sha256"]["compositions.jsonl"]
    )
    if _sha256(compositions) != expected_digest:
        raise ValueError("GT timeline composition source hash mismatch")
    gt_by_episode = {}
    for row in map(json.loads, compositions.read_text().splitlines()):
        gt_by_episode.setdefault((row["task"], row["episode"]), []).append(row)
    episode_by_id = {row["episode_id"]: row for row in episodes}
    progress_path = source / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    running = progress.get("status") == "RUNNING"
    prepared = []
    # Validate every source before creating a report; failures stay explicit.
    for episode_id in identity["episode_ids"]:
        directory = source / "episodes" / episode_id
        paths = {
            name: directory / name
            for name in (
                "prefix_result.json",
                "evaluation.json",
                "provider_audit.json",
                "native_messages.json",
                "states/states.json",
            )
        }
        if (running or progress.get("status") == "INTERRUPTED") and not paths[
            "prefix_result.json"
        ].exists():
            episode = episode_by_id[episode_id]
            prepared.append(
                (
                    episode_id,
                    directory,
                    {
                        "task": episode["task"],
                        "episode": episode["episode"],
                        "status": progress.get("status", "RUNNING"),
                        "planner_model": identity["planner_model"],
                        "review_pending": True,
                        "review_error_group": "运行中" if running else "已中断",
                    },
                )
            )
            continue
        hashes = {name: _sha256(path) for name, path in paths.items()}
        result = json.loads(paths["prefix_result.json"].read_text())
        state = json.loads(paths["states/states.json"].read_text())
        episode = episode_by_id[episode_id]
        traces = [
            deepcopy(row)
            for row in state["steps"]
            if row.get("command", {}).get("action")
            in {"execute_primitive", "recover", "reset", "observe"}
        ]
        records = _recorded_review_audits(result, traces, episode)
        # Schema-rejected intentions have no state capture, so preserve their
        # attempted instruction in the comparison without fabricating a frame.
        for index, trace in enumerate(traces):
            row = records[index]
            trace["result"] = {
                "executed_rows": 0,
                "canonical_instruction": row.get("instruction"),
                "recorded_advanced": row["advanced"],
                "strict_matched": row.get("strict_matched", row["matched"]),
                "boundary_tolerance": row.get("boundary_tolerance"),
            }
            if row.get("review_audit_gap"):
                trace["result"].update(
                    error=row["error"], audit_gap=row["review_audit_gap"]
                )
        gt_rows = _recorded_gt_dispatch_rows(
            episode, gt_by_episode[(episode["task"], episode["episode"])]
        )
        pred_rows = []
        executions = []
        for index, row in enumerate(records):
            args = display_action_lanes(row["decision"]["arguments"])
            frame = row["frame"]
            next_frame = row.get("next_recorded_frame", frame)
            expected_rows = (
                row.get("recorded_rows")
                if row["decision"]["tool"] == "observe"
                else episode["dispatch_steps"]
            )
            if row["advanced"] and (
                expected_rows
                not in {episode["dispatch_steps"] * n for n in (1, 2, 3, 4)}
                or row.get("recorded_rows") != expected_rows
                or next_frame != frame + expected_rows
            ):
                raise ValueError(
                    "recorded review action violates configured prefix progression"
                )
            start, end = row["reference"]["interval"]
            instruction = _recorded_prediction_text(row)
            tolerance = row.get("boundary_tolerance")
            label = (
                ("BOUNDARY " + tolerance["direction"] + " · ")
                if tolerance
                else (
                    "RECORDED REPLAY · "
                    if row["advanced"]
                    else (
                        "OBSERVE · UNSCORED · "
                        if row.get("status") == "OBSERVE_UNSCORED"
                        else (
                            "RESET · IGNORED · "
                            if row.get("status") == "RESET_IGNORED"
                            else (
                                "ALREADY HOME · "
                                if row.get("status") == "RESET_ALREADY_HOME"
                                else "STOP · "
                            )
                        )
                    )
                )
            )
            pred_rows.append(
                {
                    "condition": label + instruction,
                    "canonical_instruction": instruction,
                    "left": args.get("left"),
                    "right": args.get("right"),
                    "executed_steps": 0,
                    "recorded_steps": (
                        row.get("recorded_rows", end - start + 1)
                        if row["advanced"]
                        else 0
                    ),
                    "kind": (
                        row["decision"]["tool"]
                        if row["decision"]["tool"] in {"observe", "reset"}
                        else "primitive" if row["advanced"] else "rejected"
                    ),
                }
            )
            images = {}
            if row["advanced"] and index >= len(traces):
                # Preserve missing captures as explicit gaps, including legacy
                # accepted calls that bypassed state capture. Never invent a
                # snapshot or block every other task's review on this gap.
                pred_rows[-1]["condition"] += " · POST-CALL STATE NOT RECORDED"
            elif row["advanced"]:
                step = traces[index]["step_idx"]
                images = {
                    view: str(
                        (
                            directory / "states" / f"{view}_rgb.png" / f"{step:02d}.png"
                        ).resolve()
                    )
                    for view in ("head", "left_wrist", "right_wrist")
                }
                if not all(Path(path).is_file() for path in images.values()):
                    raise ValueError("matched replay lacks synchronized images")
            executions.append(
                {
                    "kind": "primitive",
                    "condition": pred_rows[-1]["condition"],
                    "executed_steps": 0,
                    "final_images": images,
                }
            )
        initial = {
            view: str((directory / "states" / f"{view}_rgb.png" / "00.png").resolve())
            for view in ("head", "left_wrist", "right_wrist")
        }
        if not all(Path(path).is_file() for path in initial.values()):
            raise ValueError("initial recorded triplet absent")
        run = {
            "task": episode["task"],
            "episode": episode["episode"],
            "status": result["status"],
            "benchmark": frozen_manifest.get("benchmark", "robodojo"),
            "planner_model": identity["planner_model"],
            "review_error_group": _recorded_error_group(result),
            "native_task_success": None,
            "recorded_replay": True,
            "tool_trace": traces,
            "dispatch_steps": identity.get("dispatch_steps"),
            "planner_context_audits": json.loads(
                paths["provider_audit.json"].read_text()
            ),
            "initial_images": {
                view: os.path.relpath(path, _PROJECT_ROOT)
                for view, path in initial.items()
            },
            "executions": [
                {
                    **row,
                    "final_images": {
                        view: os.path.relpath(path, _PROJECT_ROOT)
                        for view, path in row["final_images"].items()
                    },
                }
                for row in executions
            ],
            "recorded_pred_rows": pred_rows,
            "recorded_gt_rows": gt_rows,
            "recorded_cases_manifest": str(
                (frozen / "manifest.json").relative_to(_PROJECT_ROOT)
            ),
            "recorded_gt_source": {
                "dataset": frozen_manifest["dataset"],
                "dataset_manifest_sha256": frozen_manifest["dataset_manifest_sha256"],
                "compositions_sha256": _sha256(compositions),
                "granularity": f"frozen_{episode['dispatch_steps']}_row_dispatch_grid",
            },
            "error": f"OFFLINE RECORDED · matched {result['matched_prefix']}/{result['planned']}; no WAM/simulator execution; native task success NOT_EVALUATED",
            "source_run_manifest": str(source_manifest.relative_to(_PROJECT_ROOT)),
            "source_run_manifest_sha256": _sha256(source_manifest),
            "source_evidence_sha256": hashes,
        }
        if any(row.get("review_audit_gap") for row in records):
            run["review_audit_gaps"] = [
                row["review_audit_gap"]
                for row in records
                if row.get("review_audit_gap")
            ]
        if identity.get("matching_policy") == "boundary":
            run["error"] += (
                f"; strict prefix {result.get('strict_matched_prefix',0)}"
                f"; boundary deviations {result.get('boundary_tolerance_count',0)}"
            )
        prepared.append((episode_id, directory, run))
    return prepared, _sha256(source_manifest)


def _pending_episode_page(
    run: dict, destination: Path, descriptors: list, active: int
) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    navigation = "".join(_episode_navigation(descriptors, active))
    page = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>RPent · {_text(run["task"])}</title><style>{_RPENT_STYLE}{_execution_media_style()}</style></head>'
        f'<body data-presentation-contract="{RPENT_CONVERSATION_PRESENTATION_CONTRACT}" '
        f'data-review-pending="true"><aside class="episodes"><h1>RPent Episodes</h1>{navigation}</aside>'
        '<aside class="nodes"></aside><main></main>'
        + _EPISODE_NAV_SCROLL_SCRIPT
        + "</body></html>"
    )
    _publish_html(destination / "index.html", page)
    return {
        "task": run["task"],
        "episode": run["episode"],
        "status": "PENDING",
        "source_status": "RUNNING",
        "pending": True,
    }


def _render_recorded_collection(
    prepared: list, output: Path, source_hashes: dict
) -> Path:
    output.mkdir(parents=True)
    prepared = sorted(
        prepared,
        key=lambda item: (
            (
                -1
                if item[2].get("review_pending")
                else _RECORDED_ERROR_GROUPS.index(item[2]["review_error_group"])
            ),
            item[2]["task"],
        ),
    )
    manifests = []
    for episode_id, directory, run in prepared:
        evidence = output / "evidence" / episode_id
        evidence.mkdir(parents=True)
        # Reuse original persisted messages and states without copying/rebuilding
        # their history. The online reader's loop/ layout points to that source.
        if not run.get("review_pending"):
            (evidence / "loop").symlink_to(
                os.path.relpath(directory, evidence), target_is_directory=True
            )
        path = evidence / "run_manifest.json"
        path.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
        manifests.append(path)
    # render_online_runs refuses non-empty destinations, so the data projection
    # is rendered with the exact same episode owner directly, without a wrapper UI.
    descriptors = [
        {
            "task": run["task"],
            "episode": run["episode"],
            "status": run["status"],
            "backend": run["planner_model"],
            "label": run["task"],
            "slug": episode_id,
            "error_group": run["review_error_group"],
        }
        for episode_id, _, run in prepared
    ]
    reviews = []
    for index, ((episode_id, _, run), path) in enumerate(zip(prepared, manifests)):
        destination = output if index == 0 else output / "episodes" / episode_id
        reviews.append(
            _pending_episode_page(run, destination, descriptors, index)
            if run.get("review_pending")
            else _online_episode_page(run, path, destination, descriptors, index)
        )
    collection = {
        "schema": RPENT_CONVERSATION_COLLECTION_SCHEMA,
        "presentation_contract": RPENT_CONVERSATION_PRESENTATION_CONTRACT,
        "renderer": "_online_episode_page",
        "status": "GENERATED",
        "mode": "continuous_recorded_episode",
        "episode_count": len(reviews),
        "episodes": reviews,
        "source_run_manifests_sha256": source_hashes,
        "visual_inspection": "NOT_RUN",
    }
    (output / "collection_manifest.json").write_text(
        json.dumps(collection, ensure_ascii=False, indent=2) + "\n"
    )
    return output / "index.html"


def render_recorded_memory_run(source: Path, output: Path) -> Path:
    """Render one immutable run with the same native episode owner."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    prepared, digest = _prepare_recorded_memory_run(source)
    return _render_recorded_collection(prepared, output, {str(source): digest})


def render_offline_memory_collection(
    sources: list[Path],
    output: Path,
    *,
    replace: bool = False,
    wam_sources: list[Path] | None = None,
) -> Path:
    """Maintain one native review, choosing the latest registered result per task."""
    import shutil
    import tempfile

    output = output.resolve()
    if any(
        source.resolve() == output or source.resolve().is_relative_to(output)
        for source in [*sources, *(wam_sources or [])]
    ):
        raise ValueError("review output must not contain its source evidence")
    if output.exists() and any(output.iterdir()):
        identity_path = output / "collection_manifest.json"
        if (
            not identity_path.is_file()
            or json.loads(identity_path.read_text()).get("schema")
            != RPENT_CONVERSATION_COLLECTION_SCHEMA
        ):
            raise ValueError(
                "refusing to replace a directory that is not an RPent review collection"
            )
    registry = output / "offline_sources.json"
    previous = json.loads(registry.read_text())["sources"] if registry.exists() else []
    previous_wam = (
        json.loads(registry.read_text()).get("wam_sources", [])
        if registry.exists()
        else []
    )
    wam_paths = list(
        dict.fromkeys(
            [
                *previous_wam,
                *[
                    str(p.resolve().relative_to(_PROJECT_ROOT))
                    for p in wam_sources or []
                ],
            ]
        )
    )
    wam_by_source = {}
    for relative in wam_paths:
        inference_path = _PROJECT_ROOT / relative / "manifest.json"
        inference = json.loads(inference_path.read_text())
        original = _PROJECT_ROOT / inference["offline_run"] / "run_manifest.json"
        if (
            inference.get("schema") != "awam-real-recorded-wam-inference/v1"
            or _sha256(original) != inference["offline_run_manifest_sha256"]
        ):
            raise ValueError("recorded WAM source-run identity mismatch")
        wam_by_source[inference["offline_run"]] = (inference, inference_path)
    ordered = list(
        dict.fromkeys(
            [*previous, *[str(p.resolve().relative_to(_PROJECT_ROOT)) for p in sources]]
        )
    )
    if any((_PROJECT_ROOT / name).resolve().is_relative_to(output) for name in ordered):
        raise ValueError("review output must not contain registered source evidence")
    ordered.sort(
        key=lambda name: (
            (_PROJECT_ROOT / name / "run_manifest.json").stat().st_mtime_ns,
            name,
        )
    )
    selected = {}
    hashes = {}
    dataset_identity = None
    # Fully validate all evidence before replacing the derived UI.
    for relative in ordered:
        source = _PROJECT_ROOT / relative
        identity = json.loads((source / "run_manifest.json").read_text())
        frozen = _PROJECT_ROOT / identity["frozen"]
        frozen_identity = json.loads((frozen / "manifest.json").read_text())
        dataset = frozen_identity["dataset_manifest_sha256"]
        if dataset_identity is not None and dataset != dataset_identity:
            raise ValueError(
                "cannot combine different dataset releases in one latest-task review"
            )
        dataset_identity = dataset
        prepared, digest = _prepare_recorded_memory_run(source)
        hashes[relative] = digest
        source_tasks = set()
        for episode_id, directory, run in prepared:
            run["review_source_run"] = relative
            if relative in wam_by_source and not run.get("review_pending"):
                inference, inference_path = wam_by_source[relative]
                if (
                    inference["cases_manifest_sha256"]
                    != identity["cases_manifest_sha256"]
                ):
                    raise ValueError(
                        "recorded WAM frozen observation identity mismatch"
                    )
                records = [
                    r
                    for r in inference.get("records", [])
                    if r["episode_id"] == episode_id
                ]
                if records:
                    replay_records = json.loads(
                        (directory / "prefix_result.json").read_text()
                    ).get("records", [])
                    replay_by_case = {r["case_id"]: r for r in replay_records}
                    for record in records:
                        if (
                            record["case_id"] not in replay_by_case
                            or record["frame"]
                            != replay_by_case[record["case_id"]]["frame"]
                        ):
                            raise ValueError(
                                "recorded WAM decision frame/case mismatch"
                            )
                        source_row = replay_by_case[record["case_id"]]
                        if source_row["decision"][
                            "tool"
                        ] != "execute_primitive" or record[
                            "condition"
                        ] != source_row.get(
                            "instruction"
                        ):
                            raise ValueError(
                                "recorded WAM instruction differs from the audited RPent decision"
                            )
                        record["crosses_source_boundary"] = bool(
                            source_row["reference"].get("window_transitions")
                        )
                    run["recorded_wam_inference"] = dict(
                        records=records,
                        manifest=str(inference_path.relative_to(_PROJECT_ROOT)),
                        manifest_sha256=_sha256(inference_path),
                        checkpoint=inference["checkpoint"],
                        checkpoint_sha256=inference["checkpoint_sha256"],
                        status=inference["status"],
                        forecast_role=inference["forecast_role"],
                    )
                    run["prediction_comparison_video"] = (
                        inference.get("episodes", {}).get(episode_id)
                        or records[-1]["comparison"]
                    )
                    run["video_evidence_gap"] = (
                        "Recorded-data forecast comparison; GT is the source expert recording. Predicted actions were not executed."
                    )
            task = run["task"]
            if task not in source_tasks:
                selected[task] = []
                source_tasks.add(task)
            selected[task].append((episode_id, directory, run))
    if output.exists() and not replace:
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if output.exists():
        backup = Path(tempfile.mkdtemp(prefix=".review-backup-", dir=output.parent))
        backup.rmdir()
        output.rename(backup)
    try:
        result = _render_recorded_collection(
            [row for t in sorted(selected) for row in selected[t]], output, hashes
        )
        collection_path = output / "collection_manifest.json"
        collection = json.loads(collection_path.read_text())
        collection.update(mode="latest_recorded_tasks", mixed_run_collection=True)
        collection_path.write_text(
            json.dumps(collection, ensure_ascii=False, indent=2) + "\n"
        )
        (output / "offline_sources.json").write_text(
            json.dumps(
                {
                    "sources": ordered,
                    "wam_sources": wam_paths,
                    "selection": "latest registered run per task; mixed Memory revisions are diagnostic, not one experiment",
                    "selected": {
                        t: rows[0][2]["review_source_run"]
                        for t, rows in sorted(selected.items())
                    },
                },
                indent=2,
            )
            + "\n"
        )
    except BaseException:
        if output.exists():
            shutil.rmtree(output)
        if backup is not None:
            backup.rename(output)
        raise
    if backup is not None:
        shutil.rmtree(backup)
    return result
