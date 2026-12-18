"""Evidence-linked offline Memory diagnosis; no automatic causal claims."""

from __future__ import annotations

from collections import Counter
from html import escape
import json
import os
from pathlib import Path


def _action_lanes(action: dict) -> dict:
    """Compare every published operation lane and its complete parameters."""
    return {
        side: {key: value for key, value in action[side].items() if value is not None}
        for side in ("left", "right", "dual_arm")
        if isinstance(action.get(side), dict)
    }


def report(frozen: Path, run: Path) -> dict:
    frozen, run = frozen.resolve(), run.resolve()
    manifest = json.loads((frozen / "manifest.json").read_text())
    identity = json.loads((run / "run_manifest.json").read_text())
    cases = {
        row["case_id"]: row
        for row in map(json.loads, (frozen / "cases.jsonl").read_text().splitlines())
    }
    records, missing = [], []
    for case_id in identity["case_ids"]:
        path = run / "cases" / case_id / "diagnosis.json"
        if path.is_file():
            records.append(json.loads(path.read_text()))
        else:
            missing.append(case_id)
    classifications = Counter(row["classification"] for row in records)
    mismatches = Counter(
        field for row in records for field in row.get("mismatch_fields", [])
    )
    errors = sum(row["status"] == "ERROR" for row in records)
    by_task = {}
    for task in sorted({cases[key]["task"] for key in identity["case_ids"]}):
        selected = [row for row in records if row["task"] == task]
        by_task[task] = {
            "planned": sum(cases[key]["task"] == task for key in identity["case_ids"]),
            "evaluated": sum(row["status"] == "EVALUATED" for row in selected),
            "errors": sum(row["status"] == "ERROR" for row in selected),
            "reference_matches": sum(
                row.get("reference_match", False) for row in selected
            ),
            "classifications": dict(Counter(row["classification"] for row in selected)),
        }
    summary = {
        "schema": "awam-memory-offline-diagnosis/v1",
        "status": "COMPLETE" if not missing and not errors else "INCOMPLETE",
        "planned_cases": len(identity["case_ids"]),
        "evaluated_cases": len(records) - errors,
        "errors": errors,
        "missing_cases": missing,
        "classifications": dict(classifications),
        "reference_matches": sum(row.get("reference_match", False) for row in records),
        "registry_resolved": sum(
            row.get("registry_resolved", False) for row in records
        ),
        "reference_capability_gaps": sum(
            row.get("reference_train_supported") is False for row in records
        ),
        "cases_missing_memory_reads": sum(
            bool(row.get("missing_memory_reads")) for row in records
        ),
        "mismatch_fields": dict(mismatches),
        "tasks": by_task,
        "development_task_coverage": len(by_task),
        "selected_episode_count": len(
            {
                (cases[key]["task"], cases[key]["episode"])
                for key in identity["case_ids"]
            }
        ),
        "frozen_development_task_coverage": manifest["task_count"],
        "dataset_task_count": manifest["task_count"] + len(manifest["uncovered_tasks"]),
        "uncovered_tasks": sorted(
            (
                set(manifest["uncovered_tasks"])
                | {case["task"] for case in cases.values()}
            )
            - set(by_task)
        ),
        "confirmation_used": False,
        "interpretation": "Reference agreement is not unique action correctness or physical success. Error causes and Memory edits require source-bound review.",
        "memory_changes": [],
        "memory_effectiveness": "NOT_ESTABLISHED_NO_PAIRED_CANDIDATE",
        "simulator_steps": 0,
    }
    (run / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    (run / "diagnostics.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    )
    cards = []
    for row in records:
        case = cases[row["case_id"]]
        case_root = run / "cases" / row["case_id"]
        images = "".join(
            f'<figure><img loading="lazy" src="{escape(os.path.relpath(frozen / case["current"]["images"][view], run))}"><figcaption>{view}</figcaption></figure>'
            for view in ("head", "left_wrist", "right_wrist")
        )
        links = " ".join(
            f'<a href="{escape(os.path.relpath(case_root / name, run))}">{label}</a>'
            for name, label in (
                ("conversation.json", "完整对话"),
                ("native_messages.json", "原生消息"),
                ("diagnosis.json", "诊断与 Memory 段落"),
                ("provider_audit.json", "模型调用审计"),
            )
        )
        reads = "".join(
            f'<li>{escape(str(read.get("path", read.get("arguments", {}))))} — '
            f'{escape(str(read.get("error") or "已读取；段落归因待审查"))}</li>'
            for read in row.get("read_memory", [])
        )
        transcript = case_root / "conversation.json"
        conversation = transcript.read_text() if transcript.exists() else "无可用对话"
        cards.append(
            f'<article data-task="{escape(row["task"])}"><h2>{escape(row["case_id"])} · frame {case["frame"]}</h2>'
            f'<p class="badge">{escape(row["classification"])}</p><p>{escape(", ".join(case["categories"]))}</p><div class="views">{images}</div>'
            f'<p><b>参考指令（标注参考，非唯一正确动作）：</b>{escape(row["reference"]["instruction"])}</p>'
            f'<p><b>模型解析指令：</b>{escape(str(row.get("canonical_instruction")))}</p>'
            f'<pre>{escape(json.dumps(row.get("decision"), ensure_ascii=False, indent=2))}</pre>'
            f'<p><b>差异：</b>{escape(", ".join(row.get("mismatch_fields", [])) or "见诊断")}</p>'
            f'<p><b>能力缺口：</b>{escape(str(row.get("reference_capability_gap", "未发现参考动作的训练目录缺口")))}</p>'
            f"<details><summary>Memory 读取证据</summary><ul>{reads}</ul></details>"
            "<p>原因与修改建议：待结合三视角和对话审查；不能仅凭参考动作不一致归因为 Memory 错误。</p>"
            f"<p>{links}</p><details><summary>完整对话</summary><pre>{escape(conversation)}</pre></details></article>"
        )
    html = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>RoboDojo Memory 离线诊断</title><style>'
    html += "body{font:15px system-ui;max-width:1300px;margin:28px auto;padding:0 20px;background:#f6f7fa;color:#202936}article{background:white;border:1px solid #ddd;border-radius:9px;margin:20px 0;padding:20px}h2{font-size:18px}.views{display:flex;gap:12px}figure{margin:0;flex:1}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f5f8;padding:12px}a{margin-right:12px}.badge{font-weight:bold;color:#784000}input{padding:10px;width:50%}</style>"
    html += "<h1>RoboDojo Memory 离线诊断</h1><p>固定开发集、固定专家历史、单次决策。标注边界不等于物理完成；动作差异需要人工判断。基础设施失败计入完整分母。</p>"
    html += f'<pre>{escape(json.dumps(summary, ensure_ascii=False, indent=2))}</pre><input id="filter" placeholder="筛选任务或案例" oninput="document.querySelectorAll(\'article\').forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(this.value.toLowerCase()))">'
    html += "".join(cards) + "</html>"
    (run / "review.html").write_text(html)
    return summary


def compare(current: Path, control: Path, output: Path) -> dict:
    """Compare a fixed-input Memory/no-Memory pair without dropping failures."""
    from awam.contracts.common import canonical_hash, file_sha256, project_path
    from awam.evaluation.offline_decision import load_frozen

    current, control, output = (path.resolve() for path in (current, control, output))
    identities = [
        json.loads((path / "run_manifest.json").read_text())
        for path in (current, control)
    ]
    left, right = identities
    if (
        left.get("memory_enabled") is not True
        or right.get("memory_enabled") is not False
    ):
        raise ValueError("comparison requires current Memory and no-Memory control")
    for key in (
        "schema",
        "frozen",
        "cases_manifest_sha256",
        "case_ids",
        "planner_model",
        "planner_config_sha256",
        "source_sha256",
        "max_requests",
        "max_output_tokens",
        "timeout_seconds",
        "case_selection_sha256",
    ):
        if left.get(key) != right.get(key):
            raise ValueError(f"paired run mismatch: {key}")
    frozen = Path(__file__).resolve().parents[2] / left["frozen"]
    if file_sha256(frozen / "manifest.json") != left["cases_manifest_sha256"]:
        raise ValueError("paired frozen manifest drift")
    _, cases = load_frozen(frozen)
    by_id = {case["case_id"]: case for case in cases}

    def metric(row):
        if not row or row.get("status") != "EVALUATED":
            return None
        decision = row.get("decision") or {}
        valid = (
            decision.get("tool") == "execute_primitive"
            and row["classification"] != "MODEL_TOOL_SCHEMA_ERROR"
        )
        return {
            "resolved_reference_match": bool(row.get("reference_match")),
            "raw_action_match": bool(
                valid
                and _action_lanes(decision.get("arguments") or {})
                == _action_lanes(row["reference"]["action"])
            ),
            "classification": row["classification"],
        }

    pairs = []
    for case_id in left["case_ids"]:
        rows = []
        digests = []
        for path in (current, control):
            source = path / "cases" / case_id / "diagnosis.json"
            rows.append(json.loads(source.read_text()) if source.is_file() else None)
            digests.append(file_sha256(source) if source.is_file() else None)
        metrics = [metric(row) for row in rows]
        case = by_id[case_id]
        evidence_hash = canonical_hash(
            {
                key: case[key]
                for key in ("history", "expert_segments", "current")
                if key in case
            }
        )
        for row, value in zip(rows, metrics):
            if value is not None and row.get("history_sha256") != evidence_hash:
                raise ValueError(f"paired historical evidence mismatch: {case_id}")
        state = "PAIR_ERROR_OR_MISSING"
        if all(value is not None for value in metrics):
            a, b = (value["resolved_reference_match"] for value in metrics)
            state = (
                "BOTH_REFERENCE_MATCH"
                if a and b
                else (
                    "MEMORY_ONLY_REFERENCE_MATCH"
                    if a
                    else (
                        "NO_MEMORY_ONLY_REFERENCE_MATCH"
                        if b
                        else "NEITHER_REFERENCE_MATCH"
                    )
                )
            )
        pairs.append(
            {
                "case_id": case_id,
                "task": case["task"],
                "history_sha256": evidence_hash,
                "current": metrics[0],
                "control": metrics[1],
                "outcome": state,
                "diagnosis_sha256": digests,
            }
        )

    def totals(subset):
        return {
            "planned": len(subset),
            "valid_pairs": sum(
                row["outcome"] != "PAIR_ERROR_OR_MISSING" for row in subset
            ),
            "current_reference_matches": sum(
                bool(row["current"] and row["current"]["resolved_reference_match"])
                for row in subset
            ),
            "control_reference_matches": sum(
                bool(row["control"] and row["control"]["resolved_reference_match"])
                for row in subset
            ),
            "current_raw_action_matches": sum(
                bool(row["current"] and row["current"]["raw_action_match"])
                for row in subset
            ),
            "control_raw_action_matches": sum(
                bool(row["control"] and row["control"]["raw_action_match"])
                for row in subset
            ),
            "outcomes": dict(Counter(row["outcome"] for row in subset)),
        }

    summary = {
        "schema": "awam-offline-memory-paired-comparison/v1",
        "status": (
            "COMPLETE"
            if all(row["outcome"] != "PAIR_ERROR_OR_MISSING" for row in pairs)
            else "INCOMPLETE"
        ),
        **totals(pairs),
        "tasks": {
            task: totals([row for row in pairs if row["task"] == task])
            for task in sorted({r["task"] for r in pairs})
        },
        "current_run": project_path(current),
        "control_run": project_path(control),
        "pairs": pairs,
        "interpretation": "Single stochastic draw per variant, four episode clusters. Reference agreement is diagnostic, not unique action correctness, Memory effectiveness or physical task success.",
    }
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary


def review_gt(run: Path, output: Path, *, baseline: Path | None = None) -> dict:
    """Review every prediction against private GT and track Memory-revision regressions."""
    from awam.contracts.common import canonical_hash, file_sha256, project_path
    from awam.evaluation.offline_decision import load_frozen

    run, output = run.resolve(), output.resolve()
    identity = json.loads((run / "run_manifest.json").read_text())
    if identity.get("memory_enabled") is not True:
        raise ValueError("GT Memory optimization requires an enabled Memory run")
    frozen = Path(__file__).resolve().parents[2] / identity["frozen"]
    if file_sha256(frozen / "manifest.json") != identity["cases_manifest_sha256"]:
        raise ValueError("GT frozen source drift")
    _, cases = load_frozen(frozen)
    by_id = {case["case_id"]: case for case in cases}
    before_identity = None
    if baseline is not None:
        baseline = baseline.resolve()
        before_identity = json.loads((baseline / "run_manifest.json").read_text())
        if before_identity.get("memory_enabled") is not True:
            raise ValueError("GT revision baseline must also have Memory enabled")
        for key in (
            "cases_manifest_sha256",
            "case_ids",
            "planner_model",
            "planner_config_sha256",
            "source_sha256",
            "max_requests",
            "max_output_tokens",
            "timeout_seconds",
            "case_selection_sha256",
        ):
            if identity.get(key) != before_identity.get(key):
                raise ValueError(f"GT revision input mismatch: {key}")

    def load(directory, case_id, evidence_hash):
        path = directory / "cases" / case_id / "diagnosis.json"
        if not path.is_file():
            return None
        row = json.loads(path.read_text())
        if (
            row.get("status") == "EVALUATED"
            and row.get("history_sha256") != evidence_hash
        ):
            raise ValueError(f"GT history mismatch: {case_id}")
        return row

    def instruction(row):
        return (
            row.get("canonical_instruction")
            or json.dumps(row.get("decision"), ensure_ascii=False)
            if row
            else "MISSING"
        )

    def raw_match(row, expected):
        if not row or row.get("classification") == "MODEL_TOOL_SCHEMA_ERROR":
            return False
        decision = row.get("decision") or {}
        return decision.get("tool") == "execute_primitive" and _action_lanes(
            decision.get("arguments") or {}
        ) == _action_lanes(expected)

    records, cards = [], []
    for case_id in identity["case_ids"]:
        case = by_id[case_id]
        evidence_hash = canonical_hash(
            {k: case[k] for k in ("history", "expert_segments", "current") if k in case}
        )
        row = load(run, case_id, evidence_hash)
        old = load(baseline, case_id, evidence_hash) if baseline else None
        match = bool(row and row.get("reference_match"))
        before_match = bool(old and old.get("reference_match")) if baseline else None
        errors = not row or row.get("status") != "EVALUATED"
        change = (
            (
                "ERROR_OR_MISSING"
                if errors
                or (baseline and (not old or old.get("status") != "EVALUATED"))
                else (
                    "GT_FIXED"
                    if match and not before_match
                    else (
                        "GT_REGRESSION"
                        if before_match and not match
                        else "GT_RETAINED" if match else "GT_STILL_DIFFERENT"
                    )
                )
            )
            if baseline
            else "BASELINE_ONLY"
        )
        diff = []
        decision = (row or {}).get("decision") or {}
        actual, expected = decision.get("arguments") or {}, case["reference"]["action"]
        if decision.get("tool") == "execute_primitive" and isinstance(actual, dict):
            for side in ("left", "right", "dual_arm"):
                a, b = actual.get(side), expected.get(side)
                if bool(a) != bool(b):
                    diff.append(side + ".active")
                elif isinstance(a, dict) and isinstance(b, dict):
                    diff.extend(
                        side + "." + key
                        for key in sorted(set(a) | set(b))
                        if a.get(key) != b.get(key)
                    )
        raw = raw_match(row, case["reference"]["action"])
        label = (
            "ERROR_OR_MISSING"
            if errors
            else (
                "GT_INSTRUCTION_MATCH"
                if match
                else (
                    "NO_ACTION"
                    if decision == {}
                    else (
                        "TOOL_SCHEMA_ERROR"
                        if row["classification"] == "MODEL_TOOL_SCHEMA_ERROR"
                        else (
                            "GT_FIELDS_MATCH_CATALOG_GAP"
                            if raw and not row.get("registry_resolved")
                            else (
                                "CATALOG_GAP_REVIEW"
                                if row.get("reference_train_supported") is False
                                else (
                                    "UNSUPPORTED_WORDING_OR_ACTION"
                                    if row["classification"] == "UNRESOLVED_ACTION"
                                    else (
                                        "RECOVERY_OR_RESET_DIFFERENCE"
                                        if decision.get("tool") != "execute_primitive"
                                        else (
                                            "PRIMITIVE_OR_STAGE_DIFFERENCE"
                                            if any(
                                                x.endswith(".primitive") for x in diff
                                            )
                                            else (
                                                "ARM_ASSIGNMENT_DIFFERENCE"
                                                if any(
                                                    x.endswith(".active") for x in diff
                                                )
                                                else "ROLE_OR_PARAMETER_DIFFERENCE"
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        record = {
            "case_id": case_id,
            "task": case["task"],
            "frame": case["frame"],
            "history_sha256": evidence_hash,
            "gt_instruction": case["reference"]["instruction"],
            "prediction": (row or {}).get("decision"),
            "instruction": (row or {}).get("canonical_instruction"),
            "gt_match": match,
            "raw_action_matches_gt": raw,
            "baseline_raw_action_matches_gt": (
                raw_match(old, case["reference"]["action"]) if baseline else None
            ),
            "baseline_gt_match": before_match,
            "change": change,
            "review_category": label,
            "different_fields": diff,
            "reference_train_supported": (row or {}).get("reference_train_supported"),
            "diagnosis_sha256": (
                file_sha256(run / "cases" / case_id / "diagnosis.json") if row else None
            ),
            "memory_causality": "UNDETERMINED_REQUIRES_CASE_REVIEW",
        }
        records.append(record)
        views = "".join(
            f'<figure><img loading="lazy" src="{escape(os.path.relpath(frozen/path,output))}"><figcaption>{view}</figcaption></figure>'
            for view, path in case["current"]["images"].items()
        )
        source = run / "cases" / case_id
        links = " · ".join(
            f'<a href="{escape(os.path.relpath(source/name,output))}">{name}</a>'
            for name in ("diagnosis.json", "conversation.json", "provider_audit.json")
        )
        cards.append(
            f'<article data-task="{escape(case["task"])}" data-change="{change}"><h2>{escape(case_id)} · frame {case["frame"]}</h2>'
            f'<p>{change} · {label}</p><div class="views">{views}</div>'
            f'<p><b>GT</b> {escape(case["reference"]["instruction"])}</p>'
            f'<p><b>修改前预测</b> {escape(instruction(old)) if baseline else "—"}</p>'
            f'<p><b>当前预测</b> {escape(instruction(row))}</p><p>{escape(", ".join(diff))}</p><p>{links}</p></article>'
        )

    def totals(rows):
        return {
            "planned": len(rows),
            "gt_matches": sum(r["gt_match"] for r in rows),
            "raw_action_matches_gt": sum(r["raw_action_matches_gt"] for r in rows),
            "baseline_gt_matches": (
                sum(bool(r["baseline_gt_match"]) for r in rows) if baseline else None
            ),
            "changes": dict(Counter(r["change"] for r in rows)),
            "review_categories": dict(Counter(r["review_category"] for r in rows)),
        }

    summary = {
        "schema": "awam-gt-memory-revision-review/v1",
        "status": (
            "COMPLETE"
            if all(
                r["review_category"] != "ERROR_OR_MISSING"
                and r["change"] != "ERROR_OR_MISSING"
                for r in records
            )
            else "INCOMPLETE"
        ),
        **totals(records),
        "tasks": {
            task: totals([r for r in records if r["task"] == task])
            for task in sorted({r["task"] for r in records})
        },
        "run": project_path(run),
        "baseline": project_path(baseline) if baseline else None,
        "memory_manifest_sha256": identity["memory_manifest_sha256"],
        "baseline_memory_manifest_sha256": (
            before_identity["memory_manifest_sha256"] if before_identity else None
        ),
        "cases": records,
        "claim_boundary": "GT agreement is not unique action correctness. All cases including catalog gaps remain in denominator; no online success or automatic promotion.",
    }
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "gt_review.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    html = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Memory GT 纠错审查</title><style>body{font:15px system-ui;max-width:1350px;margin:24px auto;padding:0 20px}article{border:1px solid #ddd;padding:18px;margin:18px 0;border-radius:8px}.views{display:flex;gap:10px}figure{flex:1;margin:0}img{width:100%}pre{white-space:pre-wrap}</style><h1>Memory 对 GT 的纠错与退化检查</h1><p>全部决策点均保留。GT 差异需要结合图像、历史和命名支持审查；不将合理替代动作强行判错。</p>'
    html += f'<pre>{escape(json.dumps({k:v for k,v in summary.items() if k!="cases"},ensure_ascii=False,indent=2))}</pre>'
    html += (
        '<label>筛选 <input oninput="document.querySelectorAll(\'article\').forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(this.value.toLowerCase()))" placeholder="任务、GT_FIXED、GT_REGRESSION"></label>'
        + "".join(cards)
        + "</html>"
    )
    (output / "index.html").write_text(html)
    return summary
