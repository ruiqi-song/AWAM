"""Persisted five-label supervision review, including exact window evidence."""

from bisect import bisect_right
from collections import defaultdict
from html import escape
import json
from train_wam.data.physical_head import LABELS, validate
from train_wam.data.artifacts import sha256


def load_windows(release, selected, published):
    path = release / "physical_head_targets.jsonl"
    if not path.is_file():
        return {}, None
    manifest = json.loads((release / "dataset_manifest.json").read_text())
    digest = sha256(path)
    if digest != manifest["artifacts_sha256"].get(path.name):
        raise ValueError("Physical Head review hash mismatch")
    prefixes = {
        f'robodojo__{s["task"]}__arx_x5__{s["episode"]}': (s["task"], s["episode"])
        for s in selected
    }
    intervals = defaultdict(list)
    for key, c in published.items():
        intervals[key[:2]].append(c)
    for values in intervals.values():
        values.sort(key=lambda c: c["interval"][0])
    starts = {k: [c["interval"][0] for c in values] for k, values in intervals.items()}
    episodes = {
        (e["task"], e["episode"]): e
        for e in map(json.loads, (release / "episodes.jsonl").read_text().splitlines())
    }
    result = defaultdict(list)
    seen = set()
    for line in path.open():
        row = json.loads(line)
        prefix, f = row["sample_id"].rsplit("__f", 1)
        if prefix not in prefixes:
            continue
        validate(row)
        ep = prefixes[prefix]
        frame = int(f)
        i = bisect_right(starts[ep], frame) - 1
        if i < 0 or row["sample_id"] in seen:
            raise ValueError("invalid Physical Head sample identity")
        seen.add(row["sample_id"])
        c = intervals[ep][i]
        a, b = c["interval"]
        binding = row["binding"]
        if (
            c["status"] != "INCLUDED"
            or not a <= frame < b
            or binding["instruction"] != c["instruction"]
            or binding["source_sha256"] != episodes[ep]["source_sha256"]
            or binding["observation_interval"] != [frame, min(frame + 32, b)]
            or binding["action_interval"] != [frame, min(frame + 32, b) - 1]
        ):
            raise ValueError("Physical Head release/window binding mismatch")
        result[(*ep, a, b)].append(row)
    for key, c in published.items():
        if (
            f"robodojo__{key[0]}__arx_x5__{key[1]}" in prefixes
            and c["status"] == "INCLUDED"
        ):
            if len(result[key]) != max(
                0,
                key[3]
                - key[2]
                - manifest.get("action_contract", {}).get("min_valid_steps", 1)
                + 1,
            ):
                raise ValueError("missing Physical Head windows")
    for rows in result.values():
        rows.sort(key=lambda r: r["binding"]["observation_interval"][0])
    return dict(result), digest


def representatives(rows):
    return [] if not rows else [rows[0]] if len(rows) == 1 else [rows[0], rows[-1]]


def render_card(rows, images):
    if not rows:
        return "<p>PHead：该区间没有操作训练窗口。</p>"
    stats = []
    for i, name in enumerate(LABELS):
        pos = sum(bool(r["mask"][i] and r["target"][i]) for r in rows)
        neg = sum(bool(r["mask"][i] and not r["target"][i]) for r in rows)
        disabled = sum(not r["mask"][i] for r in rows)
        stats.append(
            f"<tr><td>{name}</td><td>{pos}</td><td>{neg}</td><td>{disabled}</td></tr>"
        )
    examples = []
    windows = []
    for r in representatives(rows):
        a, b = r["binding"]["observation_interval"]
        figures = []
        for label, frame in (("起点", a), ("中间", (a + b) // 2), ("终点", b)):
            path = escape(images[frame], quote=True)
            figures.append(
                f"<figure><figcaption>{label} · frame {frame}</figcaption>"
                f'<a href="{path}" target="_blank"><img loading="lazy" src="{path}" '
                f'alt="{label} frame {frame}: Head / Left Wrist / Right Wrist"></a></figure>'
            )
        labels = " · ".join(
            f'{name}: {r["target"][i] if r["mask"][i] else "不训练（target="+str(r["target"][i])+"）"}'
            for i, name in enumerate(LABELS)
        )
        examples.append(
            f'<section class="phead-window"><h5>窗口 f{a} → f{b} · 动作行 {a}–{b-1}</h5>'
            f'<p class="phead-labels">{escape(labels)}</p><div class="phead-evidence">'
            + "".join(figures)
            + "</div>"
            f'<p>target: <code>{r["target"]}</code> · mask: <code>{escape(json.dumps(r["mask"]))}</code>'
            f' · {escape(r["verification"])}</p></section>'
        )
    for r in rows:
        a, b = r["binding"]["observation_interval"]
        windows.append(
            f'<tr><td>{escape(r["sample_id"])}</td><td>{a}–{b-1}</td><td>{b}</td>'
            f'<td>{r["target"]}</td><td>{escape(json.dumps(r["mask"]))}</td></tr>'
        )
    return (
        f'<section class="phead-review"><h4>PHead · {len(rows)} 个窗口</h4><p>训练 mask：前三类参与监督；碰撞和交互当前不参与监督。mask=false 不表示标签未知，target=1 也可以不训练。</p>'
        + "".join(examples)
        + "<details><summary>组合标签统计与判定依据</summary><p>mask=true 表示现阶段可参与 loss；mask=false 表示现阶段不参与 loss，与标签是否已知不是同一概念。"
        "来源为人工标注推导；碰撞缺少仿真器证据，交互仅有正例代理且无仿真器验证，两维全部关闭训练 mask。failure 无正例。</p>"
        "<table><tr><th>标签</th><th>参与监督的正例</th><th>参与监督的负例</th><th>不参与训练</th></tr>"
        + "".join(stats)
        + "</table>"
        f'<p>原始工作侧 Primitive 区间：{escape(json.dumps(rows[0].get("source_primitive_intervals",[])))}。'
        "success 需覆盖全部原始终点；Reset/另一臂分界不算完成。</p></details>"
        "<details><summary>全部窗口标签</summary><table><tr><th>sample_id</th><th>动作行</th><th>观测终点</th>"
        "<th>target</th><th>mask</th></tr>"
        + "".join(windows)
        + "</table></details></section>"
    )


def render_page(cards, style, window_count):
    """A separate review document sharing image assets with the WAM page."""
    groups = defaultdict(list)
    for task, episode, anchor, content in cards:
        groups[task].append((episode, anchor, content))
    navigation = "".join(
        f'<a href="#task-{escape(task)}">{escape(task)}</a>' for task in sorted(groups)
    )
    sections = []
    for task, entries in sorted(groups.items()):
        sections.append(
            f'<section class="task-section" id="task-{escape(task)}"><h2>{escape(task)}</h2>'
        )
        previous = None
        for episode, anchor, content in entries:
            if episode != previous:
                sections.append(f"<h3>Episode {episode}</h3>")
                previous = episode
            sections.append(
                f'<article id="{anchor}"><p><a href="index.html#{anchor}">查看 WAM 对应 Composition</a></p>{content}</article>'
            )
        sections.append("</section>")
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>RoboDojo Physical Head 审查</title><style>"
        + style
        + ".phead-page article{display:block}.phead-page code{overflow-wrap:anywhere}.phead-evidence{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.phead-window{margin:18px 0;padding:16px;border:1px solid var(--line);border-radius:10px}.phead-window h5{font-size:16px;margin:0 0 10px}.phead-labels{font-size:14px;color:var(--cyan)}@media(max-width:800px){.phead-evidence{grid-template-columns:1fr}}</style></head>"
        '<body class="phead-page"><nav class="topbar"><span class="brand">Physical Head 审查</span>'
        '<a href="index.html">WAM 数据审查</a><a href="#overview">总览</a></nav>'
        '<div class="shell"><aside><div class="side-group">'
        + navigation
        + "</div></aside><main>"
        f'<section class="overview" id="overview"><h1>Physical Head 标签审查</h1><p>{len(cards)} 个 Composition，'
        f"{window_count} 个窗口。抽样与 WAM 页面一致。标签直接读取发布的 target/mask；"
        "首末窗口的起点、中间、终点图像直接显示，可点击原图；全部窗口明细可展开。</p></section>"
        + "".join(sections)
        + "</main></div></body></html>"
    )
