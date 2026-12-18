"""Resumable multi-task online AWAM evaluation supervisor.

The supervisor owns only scheduling, hierarchy, provenance and review generation.
Every episode remains an independent online evaluation process so GPU/model state,
simulator state and online Memory cannot leak between paired keys.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
import html
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from awam.simulation.environments.bicoord import OFFICIAL_SOURCE
from awam.contracts.common import project_path
from awam.memory.layered import LayeredPlannerMemory
from awam.contracts.common import file_sha256 as sha256


MATRIX_STYLE = "<style>:root{--bg:#f7f8fa;--panel:#fff;--line:#dfe2e6;--text:#292d33;--accent:#4d72a0}*{box-sizing:border-box}body{font:700 16px/1.55 'Times New Roman',SimHei,'Microsoft YaHei',sans-serif;background:var(--bg);color:var(--text);margin:28px;max-width:1400px}h1{font-size:32px;letter-spacing:-.015em;border-left:6px solid #7568a0;padding-left:14px}p{font-size:16px}table{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--line)}td,th{padding:12px;border-bottom:1px solid var(--line);text-align:left;font-size:15px}th{background:#eef1f5;color:#405c7e;font-size:14px}a{color:var(--accent);font-weight:650;text-decoration:none}@media print{*{-webkit-print-color-adjust:exact!important;print-color-adjust:exact!important}body{background:#fff;margin:0}}</style>"

ROOT = Path(__file__).resolve().parents[2]
BICOORD_RESETS = ROOT / "data_public/awam_data/bicoord_reset"
BICOORD_NATIVE = ROOT / "data/datasets/bicoord_source"
PLANNER_MEMORY = ROOT / "train_awam/data/prior_memory_bicoord"
CONDITION_CATALOG = (
    ROOT
    / "data/datasets/primitivewam_11/condition_catalog_v1/catalog.json")
STATS = ROOT / "data_public/data_models/WAM/robotwin/dataset_stats.json"
MODEL_BASE = ROOT / "data_public/data_models"
QWEN = ROOT / "data/models/Qwen3.5-27B"
TEXT_CACHE = ROOT / "data/datasets/primitivewam_11/text_cache"
ASSETS_ROOT = ROOT / "data/datasets/assets"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def preflight(
    benchmark: str | None = None,
    *,
    planner_memory: Path = PLANNER_MEMORY,
    condition_catalog: Path = CONDITION_CATALOG,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if benchmark not in (None, "bicoord"):
        raise ValueError("current matrix supervisor is configured for BiCoord only")
    memory = LayeredPlannerMemory(planner_memory)
    memory.verify_integrity()
    catalog = json.loads(condition_catalog.read_text())
    if catalog.get("schema") != "primitivewam-released-condition-catalog-v1":
        raise ValueError("online condition catalog schema mismatch")
    if catalog.get("status") != "PASS":
        raise ValueError("online condition catalog is not released PASS")
    catalog_hash = sha256(condition_catalog)
    if catalog_hash != memory.manifest.get("condition_catalog_sha256"):
        raise ValueError("online Memory and condition catalog release hashes disagree")
    source_manifest = Path(str(catalog.get("source_manifest") or ""))
    if not source_manifest.is_file():
        source_manifest = condition_catalog.parent.parent / "dataset_manifest.json"
    if (not source_manifest.is_file() or
            sha256(source_manifest) != catalog.get("source_manifest_sha256")):
        raise ValueError("online condition catalog source manifest hash mismatch")
    source = json.loads(source_manifest.read_text())
    if (source.get("status") != "PASS" or
            source.get("dataset_hash") != catalog.get("dataset_hash")):
        raise ValueError("online condition catalog dataset release mismatch")
    task_names = sorted((catalog.get("tasks") or {}).keys())
    if not task_names:
        raise ValueError("online condition catalog has no tasks")
    if set(task_names) != set(memory.tasks):
        raise ValueError(
            "online Memory/catalog task coverage mismatch: "
            f"memory_only={sorted(set(memory.tasks) - set(task_names))}, "
            f"catalog_only={sorted(set(task_names) - set(memory.tasks))}"
        )
    scope = [{"benchmark": "bicoord", "task": task} for task in task_names]
    evidence = {
        "planner_memory": project_path(planner_memory),
        "planner_memory_manifest_sha256": sha256(
            planner_memory / "release_manifest.json"),
        "condition_catalog": project_path(condition_catalog),
        "condition_catalog_sha256": catalog_hash,
        "catalog_source_manifest_sha256_expected": catalog.get("source_manifest_sha256"),
        "catalog_source_manifest_sha256_actual": sha256(source_manifest),
        "released_task_count": len(task_names),
        # Persist the project-owned mount identity, never its machine-global
        # symlink target. The audit hash binds the mounted content.
        "bicoord_reset_root": str(BICOORD_RESETS.relative_to(ROOT)),
        "bicoord_reset_audit_sha256": sha256(BICOORD_RESETS / "audit_manifest.json"),
    }
    return scope, evidence


def episode_identity(benchmark: str, task: str, episode: int) -> tuple[int, dict[str, Any]]:
    if benchmark == "robotwin":
        return episode, {"provider": "robotwin_episode_index_seed/v1", "episode": episode,
                         "reset_seed": episode}
    path = BICOORD_RESETS / task / f"episode{episode}.json"
    if not path.is_file():
        # The reset-only audit has eight known cook gaps although the frozen
        # native episode and its official seed are present.  Keep this fallback
        # cook-only and bind both source files instead of silently shrinking the
        # official 100-episode denominator.
        if task != "cook":
            raise FileNotFoundError(f"BiCoord reset identity is missing: {path}")
        seed_path = BICOORD_NATIVE / task / "demo_clean/seed.txt"
        hdf5_path = BICOORD_NATIVE / task / f"demo_clean/data/episode{episode}.hdf5"
        if not seed_path.is_file() or not hdf5_path.is_file():
            raise FileNotFoundError(
                f"BiCoord reset identity and native fallback are missing: {path}")
        seeds = [int(value) for value in seed_path.read_text().split()]
        if episode < 0 or episode >= len(seeds):
            raise ValueError(f"BiCoord native seed index is unavailable: {task}/{episode}")
        seed = seeds[episode]
        return seed, {
            "provider": "bicoord_native_seed_hdf5_fallback/v1",
            "episode": episode,
            "reset_seed": seed,
            "missing_reset_audit": str(path),
            "seed_path": str(seed_path),
            "seed_sha256": sha256(seed_path),
            "native_hdf5": str(hdf5_path),
            "native_hdf5_sha256": sha256(hdf5_path),
            "status": "USER_AUTHORIZED_NATIVE_FALLBACK",
        }
    row = json.loads(path.read_text())
    if row.get("task") != task or int(row.get("episode", -1)) != episode:
        raise ValueError(f"BiCoord reset identity mismatch: {path}")
    if row.get("status") == "ERROR":
        raise ValueError(f"BiCoord reset identity is ERROR: {path}")
    seed = int(row["source_seed"])
    return seed, {"provider": "bicoord_reset_archive/v1", "episode": episode,
                  "reset_seed": seed, "path": str(path),
                  "sha256": sha256(path), "status": row.get("status")}


def aggregate(output: Path, jobs: list[dict[str, Any]], lock: threading.Lock) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with lock, (output / ".aggregate.lock").open("a+") as aggregate_lock:
        fcntl.flock(aggregate_lock, fcntl.LOCK_EX)
        queue_path = output / 'queue.json'
        if queue_path.is_file():
            state = json.loads(queue_path.read_text())
            latest = {row['output']: row for row in [*state.get('pending', []),
                *state.get('running', {}).values(), *state.get('completed', {}).values()]}
            jobs = [{**job, **latest.get(job['output'], {})} for job in jobs]
        rows = []
        for job in jobs:
            manifest = Path(job["output"]) / "run_manifest.json"
            data = json.loads(manifest.read_text()) if manifest.is_file() else {}
            rows.append({**job, "status": data.get("status", job.get("status", "PENDING")),
                         "native_task_success": data.get("native_task_success"),
                         "native_stage_eval_score": data.get("native_stage_eval_score"),
                         "successful_trajectory_length": data.get("successful_trajectory_length"),
                         "simulator_steps": data.get("simulator_steps"),
                         "error": data.get("error")})
        completed = sum(row["status"] in {"PASS", "FAIL", "ERROR"} for row in rows)
        successes = sum(row["native_task_success"] is True for row in rows)
        review = output / "review"
        review.mkdir(parents=True, exist_ok=True)
        task_metrics = []
        for task in sorted({row["task"] for row in rows}):
            task_rows = [row for row in rows if row["task"] == task]
            task_successes = sum(row["native_task_success"] is True for row in task_rows)
            official = any(row.get('official_test') for row in task_rows)
            native_evaluated = sum(isinstance(row['native_task_success'], bool)
                                   and row['status'] in {'PASS','FAIL'} for row in task_rows)
            denominator = native_evaluated if official else len(task_rows)
            if official:
                task_successes = sum(row['native_task_success'] is True
                                     and row['status'] in {'PASS','FAIL'} for row in task_rows)
            task_completed = sum(row["status"] in {"PASS", "FAIL", "ERROR"} for row in task_rows)
            stage_sum = sum(float(row["native_stage_eval_score"] or 0) for row in task_rows
                            if not official or (isinstance(row['native_task_success'], bool)
                                                and row['status'] in {'PASS','FAIL'}))
            success_lengths = [int(row["successful_trajectory_length"])
                               for row in task_rows if row["successful_trajectory_length"] is not None]
            metric = {"task": task, "required": len(task_rows), "completed": task_completed,
                      "successes": task_successes,
                      "native_evaluated": native_evaluated,
                      "infrastructure_errors": sum(row["status"] == "ERROR" for row in task_rows),
                      "sr_percent": round(task_successes / denominator * 100, 1) if denominator else 0.0,
                      "ssr_percent": round(stage_sum / denominator * 100, 1) if denominator else 0.0,
                      "tl": round(sum(success_lengths) / len(success_lengths)) if success_lengths else 0}
            task_metrics.append(metric)
            task_dir = review / "tasks" / task
            task_dir.mkdir(parents=True, exist_ok=True)
            episode_rows = []
            for row in task_rows:
                episode_review = Path(row["output"]) / "review/index.html"
                link = os.path.relpath(episode_review, task_dir) if episode_review.is_file() else None
                episode_rows.append(
                    f"<tr><td>{row['episode']:03d}</td><td>{html.escape(str(row['status']))}</td>"
                    f"<td>{row['native_task_success']}</td><td>{row['native_stage_eval_score']}</td>"
                    f"<td>{row['simulator_steps']}</td><td>" +
                    (f"<a href='{html.escape(link)}'>标准 infer 审查</a>" if link else "pending") + "</td></tr>")
            (task_dir / "index.html").write_text(
                "<!doctype html><meta charset='utf-8'><style>:root{--bg:#f7f8fa;--panel:#fff;--line:#dfe2e6;--text:#292d33;--accent:#4d72a0}*{box-sizing:border-box}body{font:700 16px/1.55 'Times New Roman',SimHei,'Microsoft YaHei',sans-serif;background:var(--bg);color:var(--text);margin:28px;max-width:1400px}h1{font-size:30px;letter-spacing:-.01em;border-left:6px solid #7568a0;padding-left:14px}p{font-size:16px}table{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--line)}td,th{padding:12px;border-bottom:1px solid var(--line);text-align:left;font-size:15px}th{background:#eef1f5;color:#405c7e;font-size:14px}a{color:var(--accent);font-weight:650;text-decoration:none}@media print{*{-webkit-print-color-adjust:exact!important;print-color-adjust:exact!important}body{background:#fff;margin:0}}</style>"
                f"<a href='../../index.html'>← BiCoord 总览</a><h1>{html.escape(task)}</h1>"
                f"<p>{task_completed}/{len(task_rows)} 完成 · SR {metric['sr_percent']}% · "
                f"SSR {metric['ssr_percent']}% · TL {metric['tl']}</p>"
                "<table><tr><th>Episode</th><th>状态</th><th>成功</th><th>Stage score</th><th>步数</th><th>审查</th></tr>"
                + "".join(episode_rows) + "</table>")
        macro_sr = round(sum(row["sr_percent"] for row in task_metrics) / len(task_metrics), 1)
        macro_ssr = round(sum(row["ssr_percent"] for row in task_metrics) / len(task_metrics), 1)
        write_json(output / "matrix_manifest.json", {
            "schema": "awam-bicoord-online-matrix/v2", "planned": len(rows),
            "completed": completed, "native_successes": successes,
            "paper_metrics": {"definitions": "BiCoord official eval_policy.py: SR, SSR, successful-only TL",
                              "macro_sr_percent": macro_sr, "macro_ssr_percent": macro_ssr,
                              "tasks": task_metrics}, "jobs": rows})
        body = [f"<tr><td><a href='tasks/{html.escape(m['task'])}/index.html'>{html.escape(m['task'])}</a></td>"
                f"<td>{m['completed']}/{m['required']}</td><td>{m['sr_percent']}%</td>"
                f"<td>{m['ssr_percent']}%</td><td>{m['tl']}</td></tr>" for m in task_metrics]
        scope_label = f"{len(task_metrics)} tasks × {len(rows) // max(1, len(task_metrics))} episode"
        (review / "index.html").write_text(
            f"<!doctype html><meta charset='utf-8'><title>AWAM · {scope_label}</title>"
            + MATRIX_STYLE +
            f"<h1>AWAM · {scope_label}</h1><p>{completed}/{len(rows)} complete · {successes} native successes · "
            f"Macro SR {macro_sr}% · Macro SSR {macro_ssr}%</p>"
            "<p>论文口径：SR=任务成功率；SSR=平均 stage_eval_score；TL=仅成功轨迹的平均执行步数。</p>"
            "<table><tr><th>Task</th><th>完成</th><th>SR</th><th>SSR</th><th>TL</th></tr>"
            + "".join(body) + "</table>")


@lru_cache(maxsize=1)
def _official_step_limits() -> dict:
    import yaml
    return yaml.safe_load((OFFICIAL_SOURCE / 'task_config/_eval_step_limit.yml').read_text())


def job_argv(job: dict[str, Any], args, gpu_pair: tuple[int, int]) -> list[str]:
    # A same-card worker exposes only that physical GPU through
    # CUDA_VISIBLE_DEVICES, so both consumers must address its remapped logical
    # ordinal (cuda:0), not the host ordinal.
    colocated = gpu_pair[0] == gpu_pair[1]
    wam_device = "cuda:0" if colocated else f"cuda:{gpu_pair[0]}"
    planner_device = "cuda:0" if colocated else f"cuda:{gpu_pair[1]}"
    command = ["--output", str(Path(job["output"])), "--benchmark", job["benchmark"],
               "--task", job["task"], "--episode", str(job["episode"]),
               "--reset-seed", str(job["reset_seed"]), "--policy-seed", "0",
               "--device", wam_device, "--qwen-device", planner_device,
               "--checkpoint", str(args.checkpoint), "--memory-mode", "enabled",
               "--planner-memory", str(args.planner_memory),
               "--condition-catalog", str(args.condition_catalog),
               "--stats", str(args.stats), "--model-base", str(args.model_base),
               "--qwen", str(args.qwen), "--text-cache", str(args.text_cache),
               "--assets-root", str(args.assets_root),
               "--episode-budget-multiplier", str(args.episode_budget_multiplier)]
    if args.planner_config is not None:
        command += ["--planner-provider", "api", "--planner-config",
                    str(args.planner_config)]
    if getattr(args, "deployment_config", None) is not None:
        command += ["--deployment-config", str(args.deployment_config)]
    if job["benchmark"] == "bicoord":
        command += ["--runtime-root", str(args.bicoord_runtime)]
    if job.get('official_test'):
        limits = _official_step_limits()
        command += ["--max-steps", str(limits[job['task']])]
    elif args.max_steps is not None:
        command += ["--max-steps", str(args.max_steps)]
    command.append("--record-video" if args.record_video else "--no-record-video")
    command.append("--record-prediction-video" if args.record_prediction_video
                   else "--no-record-prediction-video")
    return command


def run_resident_worker(output: Path, worker_index: int, worker_count: int,
                      queue: Path, args, gpu_pair: tuple[int, int]) -> None:
    worker_dir = output / "logs" / "resident_workers"
    worker_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    if gpu_pair[0] == gpu_pair[1]:
        environment.update(
            CUDA_VISIBLE_DEVICES=str(gpu_pair[0]),
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    worker_log = worker_dir / f"worker_{worker_index}.log"
    command = [sys.executable, "-m", "awam.evaluation.worker",
               "--queue", str(queue),
               "--worker-index", str(worker_index), "--worker-count", str(worker_count)]
    print(
        f"[suite] starting worker {worker_index}/{worker_count} "
        f"on gpu pair {gpu_pair}; log={worker_log}",
        flush=True,
    )
    if args.wait_free_gpus:
        while True:
            used = int(subprocess.check_output(
                ['nvidia-smi', '-i', str(gpu_pair[0]), '--query-gpu=memory.used',
                 '--format=csv,noheader,nounits'], text=True).strip())
            if used < 1024:
                break
            print(f"[suite] worker {worker_index} WAITING_GPU gpu={gpu_pair[0]} used={used}MiB", flush=True)
            time.sleep(10)
    with worker_log.open("a", buffering=1) as stream:
        process = subprocess.Popen(
            command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            stream.write(line)
            print(f"[worker {worker_index}] {line}", end="", flush=True)
        process.wait()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deployment-config", type=Path,
                        help="hash-bound portable WAM settings for exported checkpoints")
    parser.add_argument(
        "--bicoord-runtime", type=Path, default=OFFICIAL_SOURCE,
        help=("compatibility argument; must resolve to the code-owned "
              "third_party/BiCoord-Bench runtime"))
    parser.add_argument("--planner-memory", type=Path, default=PLANNER_MEMORY)
    parser.add_argument("--condition-catalog", type=Path, default=CONDITION_CATALOG)
    parser.add_argument("--stats", type=Path, default=STATS)
    parser.add_argument("--model-base", type=Path, default=MODEL_BASE)
    parser.add_argument("--qwen", type=Path, default=QWEN)
    parser.add_argument("--text-cache", type=Path, default=TEXT_CACHE)
    parser.add_argument("--assets-root", type=Path, default=ASSETS_ROOT)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument(
        "--episode-selection", type=Path,
        help=("frozen development selection JSON; each task entry is either "
              "an episode integer or a list whose selected row starts with it"))
    parser.add_argument("--selection-index", type=int, default=0)
    parser.add_argument("--benchmark", choices=("bicoord", "robotwin"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--episode-budget-multiplier", type=float, default=1.5)
    parser.add_argument("--planner-config", type=Path)
    parser.add_argument(
        "--tasks",
        help="optional comma-separated subset of preflight-validated tasks")
    parser.add_argument(
        "--skip-missing-resets", action="store_true",
        help="keep unavailable reset identities visible but do not queue them")
    parser.add_argument(
        "--record-video", action=argparse.BooleanOptionalAction, default=True,
        help="record observer-camera execution video (default: enabled)")
    parser.add_argument(
        "--record-prediction-video", action=argparse.BooleanOptionalAction, default=False,
        help="record WAM predicted mosaics (default: enabled)")
    parser.add_argument("--official-test", action="store_true",
                        help="official test seeds/expert screening/native budgets; round barrier")
    parser.add_argument("--no-round-barrier", action="store_true",
                        help="refill across rounds while keeping each task serial")
    parser.add_argument("--async-review", action="store_true",
                        help="render in an independent review process, never in GPU workers")
    parser.add_argument("--wait-free-gpus", action="store_true")
    args = parser.parse_args(argv)
    if args.record_prediction_video:
        parser.error("Official one-pass inference provides shared video features, not decoded prediction video")
    if args.repetitions < 1:
        parser.error('--repetitions must be positive')
    if args.official_test and (args.benchmark != 'bicoord' or args.episode_selection):
        parser.error('--official-test requires BiCoord and no recorded episode selection')
    # BiCoord installs a process-local official-source overlay and changes cwd.
    # Freeze the checkpoint before any resident worker begins consuming its
    # mixed-benchmark queue so later tasks cannot resolve it under /tmp.
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.bicoord_runtime = args.bicoord_runtime.expanduser().resolve()
    if args.bicoord_runtime != OFFICIAL_SOURCE.resolve():
        parser.error(
            "BiCoord runtime is code-owned and pinned to "
            f"{OFFICIAL_SOURCE}; do not select an external runtime copy")
    for name in ("planner_memory", "condition_catalog", "stats", "model_base",
                 "qwen", "text_cache", "assets_root", "planner_config",
                 "episode_selection", "deployment_config"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    if args.max_steps is not None and args.episode_budget_multiplier != 1.5:
        parser.error("--max-steps and a non-default --episode-budget-multiplier conflict")
    if not (args.assets_root / "embodiments/aloha-agilex/config.yml").is_file():
        raise FileNotFoundError(
            f"BiCoord embodiment assets are incomplete: {args.assets_root}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scope, evidence = preflight(
        args.benchmark, planner_memory=args.planner_memory,
        condition_catalog=args.condition_catalog)
    requested_tasks = None
    if args.tasks:
        requested_tasks = list(dict.fromkeys(
            task.strip() for task in args.tasks.split(",") if task.strip()))
        known = {row["task"] for row in scope}
        unknown = set(requested_tasks) - known
        if unknown:
            parser.error(f"unknown --tasks: {sorted(unknown)}")
        scope = [row for row in scope if row["task"] in requested_tasks]
    pairs = [(0, 0)]
    jobs = []
    skipped_resets = []
    selected_episodes: dict[str, list[int]] | None = None
    selection_evidence = None
    if args.episode_selection is not None:
        selection = json.loads(args.episode_selection.read_text())
        task_rows = selection.get("tasks") or {}
        expected = {row["task"] for row in scope}
        if expected - set(task_rows):
            raise ValueError(
                "episode selection task coverage mismatch: "
                f"missing={sorted(expected - set(task_rows))}, "
                f"available_extra={sorted(set(task_rows) - expected)}")
        selected_episodes = {}
        for task, values in task_rows.items():
            rows = values if isinstance(values, list) else [values]
            if args.selection_index < 0 or args.selection_index >= len(rows):
                raise ValueError(
                    f"selection index {args.selection_index} unavailable for {task}")
            selected = rows[args.selection_index]
            episode = selected[0] if isinstance(selected, list) else selected
            selected_episodes[task] = [int(episode)]
        selection_evidence = {
            "path": project_path(args.episode_selection),
            "sha256": sha256(args.episode_selection),
            "selection_index": args.selection_index,
            "split": selection.get("split"),
            "confirmation_accessed": selection.get("confirmation_accessed"),
        }
    # Each selected task/episode is an independent queue item. Without an
    # explicit frozen selection, preserve the historical episode-major sweep.
    episode_rows = (
        [(row, episode) for row in scope
         for episode in selected_episodes[row["task"]]]
        if selected_episodes is not None else
        [(row, episode) for episode in range(args.repetitions) for row in scope])
    for row, episode in episode_rows:
        target = output / row["benchmark"] / row["task"] / f"episode_{episode:03d}" / "run_000"
        try:
            if args.official_test:
                seed, reset = 100000, {"provider": "official_test_candidate_sequence/v1",
                                       "seed0": 0, "expert_screening": True}
            else:
                seed, reset = episode_identity(row["benchmark"], row["task"], episode)
            jobs.append({**row, "episode": episode, "reset_seed": seed,
                         "reset_provenance": reset, "output": str(target)})
        except FileNotFoundError as exc:
            if not args.skip_missing_resets:
                raise
            skipped = {**row, "episode": episode, "reset_seed": None,
                       "reset_provenance": None, "output": str(target),
                       "status": "SKIPPED_RESET_GAP", "error": str(exc)}
            jobs.append(skipped)
            skipped_resets.append(skipped)
    write_json(output / "preflight.json", {
        "schema": "awam-benchmark-matrix-preflight/v1", "status": "PASS",
        "official_test": args.official_test,
        "round_barrier": not args.no_round_barrier,
        "async_review": args.async_review,
        "test_seed0": 0 if args.official_test else None,
        "instruction_type": 'unseen' if args.official_test else None,
        "screening_exempt_tasks": ['place_plate_and_cup','sweep_block'] if args.official_test else [],
        "official_default_episodes_per_task": 100,
        "metrics_status": 'provisional until all planned episodes finish without infrastructure gaps',

        "benchmark": args.benchmark, "scope_tasks": len(scope),
        "repetitions_per_task": (1 if selected_episodes is not None
                                 else args.repetitions),
        "planned_episodes": len(jobs),
        "scheduling": ("shared_fifo_independent_tasks/v1"
                       if selected_episodes is not None else
                       "shared_task_serial/v1" if args.no_round_barrier else
                       "episode_major_single_gpu_resident_workers/v1"),
        "episode_selection": selection_evidence,
        "episode_budget_multiplier": args.episode_budget_multiplier,
        "requested_tasks": requested_tasks,
        "planner_config": (project_path(args.planner_config)
                           if args.planner_config is not None else None),
        "checkpoint": str(args.checkpoint),
        "deployment_config": (project_path(args.deployment_config)
                              if args.deployment_config else None),
        "checkpoint_sha256": sha256(args.checkpoint),
        "runnable_episodes": len(jobs) - len(skipped_resets),
        "skipped_reset_gaps": skipped_resets,
        "gpu_pairs": pairs, **evidence})
    print(
        f"[suite] preflight PASS: jobs={len(jobs) - len(skipped_resets)} "
        f"tasks={','.join(requested_tasks or [row['task'] for row in scope])} "
        f"output={output}",
        flush=True,
    )
    lock = threading.Lock()
    aggregate(output, jobs, lock)
    queue = output / "queue.json"
    queue_jobs = []
    runnable_jobs = [job for job in jobs if job.get("status") != "SKIPPED_RESET_GAP"]
    for job_index, job in enumerate(runnable_jobs):
        if args.official_test:
            job.update(official_test=True, skip_expert_tasks=['place_plate_and_cup', 'sweep_block'])
        queue_jobs.append({**job, "job_id": f"job_{job_index:04d}",
                           "argv_by_worker": {
                               str(worker_index): job_argv(
                                   job, args, (0, 0) if pair[0] == pair[1] else pair)
                               for worker_index, pair in enumerate(pairs)}})
    write_json(queue, {"schema": "awam-shared-resident-queue/v1",
                       "scheduling": ("shared_fifo_independent_tasks/v1"
                                      if selected_episodes is not None else
                                      "shared_task_serial/v1" if args.no_round_barrier else
                                      "episode_major/v1"),
                       "async_review": args.async_review,
                       "pending": queue_jobs, "running": {}, "completed": {}})
    pools = [ThreadPoolExecutor(max_workers=1) for _ in pairs]
    try:
        pending = {pools[index].submit(run_resident_worker, output, index, len(pairs),
                                       queue, args, pairs[index]): index
                   for index in range(len(pairs))}
        while pending:
            done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    future.result()
                except Exception as exc:
                    write_json(output / "logs" / f"worker_{pending[future]}_error.json", {
                        "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})
                del pending[future]
            aggregate(output, jobs, lock)
    finally:
        for pool in pools:
            pool.shutdown(wait=True)
    queue_state = json.loads(queue.read_text())
    completed = queue_state.get("completed", {})
    has_infrastructure_error = any(
        row.get("status") == "ERROR" for row in completed.values())
    incomplete = len(completed) != len(runnable_jobs)
    aggregate(output, jobs, lock)
    return 2 if has_infrastructure_error or incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
