"""Schedule single episodes through the unchanged official RoboDojo evaluator."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import json
import os
import re
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time

from awam.evaluation.suite import MATRIX_STYLE, write_json
from awam.contracts.common import file_sha256 as sha
from awam.review.conversation import render_online_runs
from awam.adapters.robodojo.gt_audit import classification_metrics

ROOT = Path(__file__).resolve().parents[2]


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def find_episode(worker_root, task, official_result=None):
    """Bind final evidence to the layout actually counted by the evaluator.

    The official runner may retry failed policy attempts on another layout.
    Live review uses the latest attempt; completed results must match exactly.
    """
    layout = None
    if official_result is not None:
        details = list(official_result.get("details", {}).values())
        if len(details) != 1 or "layout_id" not in details[0]:
            raise ValueError("One official result layout is required")
        layout = details[0]["layout_id"]
    candidates = []
    for path in sorted(
        (worker_root / "policy").glob("*/episode_*/policy_binding.json")
    ):
        binding = read(path, {})
        if binding.get("task") != task:
            continue
        if (
            layout is None
            or binding.get("official_binding", {}).get("layout") == layout
        ):
            candidates.append(path.parent)
    if official_result is not None and len(candidates) != 1:
        raise ValueError("Official result has no unique matching policy episode")
    return candidates[-1] if candidates else None


def stop(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass
    # A launcher can exit before its Isaac child honors SIGTERM.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def task_manifest(
    job, episode, official_result=None, video=None, *, name="run_manifest.json"
):
    """Package persisted policy evidence; only official results define success."""
    binding = read(episode / "policy_binding.json", {})
    expected = job.get("checkpoint_sha256")
    if expected and binding.get("deployment", {}).get("checkpoint_sha256") != expected:
        raise ValueError(
            "Actual policy checkpoint differs from the requested evaluation weights"
        )
    if (
        job.get("action_checkpoint_sha256")
        and binding.get("deployment", {}).get("action_checkpoint_sha256")
        != job["action_checkpoint_sha256"]
    ):
        raise ValueError(
            "Actual Stage2 actor differs from the requested paired weights"
        )
    states = read(episode / "loop/states/states.json", {})
    actions = []
    receipts = episode / "actions/execution.jsonl"
    if receipts.is_file():
        for line in receipts.read_text().splitlines():
            try:
                actions.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    success = None
    score = None
    if official_result and official_result.get("details"):
        detail = next(iter(official_result["details"].values()))
        success, score = detail["success"], detail["score"]
    data = {
        **job,
        "schema": "awam-robodojo-evaluation/v1",
        "benchmark": "robodojo",
        "native_task_success": success,
        "native_score": score,
        "memory_task": binding.get("memory_task", job.get("memory_task")),
        "deployment": binding.get("deployment"),
        "simulator_steps": sum(x.get("executed_rows", 0) for x in actions),
        "planner_model": binding.get("planner_model"),
        "planner_context_audits": read(
            episode / "loop/planner_context_audits.json", []
        ),
        "tool_trace": [
            {
                "step_idx": x["step_idx"],
                "command": x.get("command", {}),
                "result": x.get("result", {}),
            }
            for x in states.get("steps", [])
            if x.get("command", {}).get("action") != "initial_observation"
        ],
        "official_result": official_result,
        "controller_execution": {
            operation: {
                "calls": sum(
                    row.get("operation") == operation
                    and row.get("executed_rows", 0) > 0
                    for row in actions
                ),
                "rows": sum(
                    row.get("executed_rows", 0)
                    for row in actions
                    if row.get("operation") == operation
                ),
            }
            for operation in ("reset", "recover")
        },
        "review_include_nonexecuted_turns": True,
        "evaluation_scope": "Official native task/seed/budget/scoring; EVAL_NUM=1 subset",
        "evaluation": read(episode / "policy_loop.json", {}).get("result"),
    }
    if success is not None:
        data["status"] = "PASS" if success else "FAIL"
    predictions = episode / "physical_head/predictions.jsonl"
    if predictions.is_file():
        data["physical_head_diagnostics"] = {
            "path": str(predictions.relative_to(ROOT)),
            "sha256": sha(predictions),
            "controls_execution": bool(
                (binding.get("stage2") or {}).get(
                    "prediction_controls_execution", False
                )
            ),
        }
        data["physical_head_validation"] = {
            "status": "PREDICTIONS_ONLY",
            "verified_label_samples": 0,
            "accuracy": None,
            "reason": "Independent per-chunk physical outcome labels were not recorded",
        }
    gt_trace = episode / "simulator_gt/chunks.jsonl"
    reviews = episode / "physical_reviews.jsonl"
    if reviews.is_file():
        data["physical_head_reviews"] = {
            "path": str(reviews.relative_to(ROOT)),
            "sha256": sha(reviews),
        }
    gt_summary = episode / "simulator_gt/summary.json"
    if gt_trace.is_file() and gt_summary.is_file():
        data["physical_head_ground_truth"] = {
            "path": str(gt_trace.relative_to(ROOT)),
            "sha256": sha(gt_trace),
            "controls_execution": False,
        }
        summary = read(gt_summary, {})
        data["physical_head_validation"] = {
            "status": "MASKED_SIMULATOR_GT",
            "verified_label_samples": summary.get("known_chunks", 0),
            "labels": summary.get("labels", {}),
            "label_scopes": summary.get("label_scopes", {}),
            "result_confusion": summary.get("result_confusion"),
            "trajectory": summary.get("trajectory"),
            "unknown_reasons": summary.get("unknown_reasons", {}),
        }
    if video and video.is_file():
        data["execution_video"] = {
            "path": str(video.relative_to(ROOT)),
            "sha256": sha(video),
            "camera": "head_camera",
        }
    path = episode / name
    write_json(path, data)
    return path, data


def metrics_page(output, jobs):
    """Use the existing BiCoord matrix presentation with RoboDojo score semantics."""
    completed = [j for j in jobs if j["status"] in {"PASS", "FAIL"}]
    errors = sum(j["status"] == "ERROR" for j in jobs)
    success = sum(j.get("native_task_success") is True for j in completed)
    score = sum(j.get("native_score", 0) for j in completed)
    sr = 100 * success / len(completed) if completed else None
    mean = 100 * score / len(completed) if completed else None

    def fmt(value):
        return "—" if value is None else f"{value:.1f}%"

    labels = (
        "success",
        "intermediate",
        "failure",
        "forbidden_collision",
        "interaction_formed",
    )
    audit = {
        label: {
            "known": 0,
            "correct": 0,
            "positive": 0,
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
        }
        for label in labels
    }
    reversals, eligible = 0, 0
    controller = {name: {"calls": 0, "rows": 0} for name in ("reset", "recover")}
    # Valid executed GT is usable even if a later transport/episode fails.
    # Official success/score above still use completed official results only.
    for job in jobs:
        for operation, counts in controller.items():
            source = job.get("controller_execution", {}).get(operation, {})
            for key in counts:
                counts[key] += source.get(key, 0)
        validation = job.get("physical_head_validation") or {}
        for label, counts in audit.items():
            source = validation.get("labels", {}).get(label, {})
            for key in counts:
                counts[key] += source.get(key, 0)
        motion = validation.get("trajectory") or {}
        reversals += motion.get("reversals", 0)
        eligible += motion.get("eligible_arm_pairs", 0)
    for counts in audit.values():
        counts.update(classification_metrics(counts))
    audit_note = ""
    if any(counts["known"] for counts in audit.values()):
        audit_note = "<p>PHead GT: " + " · ".join(
            short
            + " "
            + fmt(
                None
                if audit[label]["accuracy"] is None
                else 100 * audit[label]["accuracy"]
            )
            + " (n="
            + str(audit[label]["known"])
            + ")"
            for short, label in zip(("S", "I", "F", "C", "R"), labels)
        )
        audit_note += f" · TCP reversal {reversals}/{eligible} · diagnostic only</p>"
        event_details = []
        for short, label in (
            ("Coll", "forbidden_collision"),
            ("Inter", "interaction_formed"),
        ):
            counts = audit[label]
            event_details.append(
                f"{short} P {fmt(None if counts['precision'] is None else 100 * counts['precision'])}"
                f" / R {fmt(None if counts['recall'] is None else 100 * counts['recall'])}"
                f" / F1 {fmt(None if counts['f1'] is None else 100 * counts['f1'])}"
                f" (+{counts['positive']} / −{counts['negative']})"
            )
        audit_note += (
            "<p>" + " · ".join(event_details) + " · 仅已执行且有独立 GT 的标签</p>"
        )
    checkpoint = next((j.get("checkpoint") for j in jobs if j.get("checkpoint")), None)
    checkpoint_note = (
        ("<p>WAM: " + html.escape(checkpoint) + "</p>") if checkpoint else ""
    )
    rows = []
    for j in jobs:
        link = html.escape(j.get("review_url", ""))
        label = html.escape(j["task"])
        task = f'<a href="{link}">{label}</a>' if link else label
        rows.append(
            f'<tr><td>{task}</td><td>{html.escape(j["status"])}</td>'
            f'<td>{fmt(None if j.get("native_task_success") is None else 100*int(j["native_task_success"]))}</td>'
            f'<td>{fmt(None if j.get("native_score") is None else 100*j["native_score"])}</td>'
            f'<td>{j.get("simulator_steps", "—")}</td>'
            f'<td>{html.escape(j.get("error") or "")}</td></tr>'
        )
    document = (
        "<!doctype html><meta charset='utf-8'><meta http-equiv='refresh' content='30'>"
        "<title>AWAM · RoboDojo</title>"
        + MATRIX_STYLE
        + f"<h1>AWAM · {len(jobs)} tasks × 1 episode</h1>"
        f"<p>{len(completed)}/{len(jobs)} native results · {errors} infrastructure/capability errors · "
        f"{success} successes · SR {fmt(sr)} · Mean score {fmt(mean)}</p>"
        + checkpoint_note
        + audit_note
        + "<p>RoboDojo 官方 success 与原始 score×100；统计仅基于已取得原生结果的回合。"
        "未完成和错误保留在总任务分母中，不当作已评测失败。每任务一回合，不是完整官方 benchmark。</p>"
        "<table><tr><th>Task</th><th>状态</th><th>SR</th><th>Score</th><th>步数</th><th>异常</th></tr>"
        + "".join(rows)
        + "</table>"
    )
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "index.html.tmp"
    temporary.write_text(document)
    temporary.replace(output / "index.html")
    write_json(
        output / "metrics.json",
        {
            "planned": len(jobs),
            "native_evaluated": len(completed),
            "errors": errors,
            "successes": success,
            "sr_percent": sr,
            "mean_score_percent": mean,
            "jobs": jobs,
            "physical_head_labels": audit,
            "controller_execution": controller,
            "tcp_reversal": {"reversals": reversals, "eligible_arm_pairs": eligible},
        },
    )


def policy_command(args, worker_root, port):
    """Always pass the selected weights explicitly; never inherit YAML fallback."""
    command = [
        "bash",
        "awam/evaluation/evaluate_robodojo_official.sh",
        "policy",
        "--port",
        str(port),
        "--overrides",
        "wam_checkpoint=" + str(args.checkpoint.resolve()),
        "deployment_config=" + str(args.deployment_config.resolve()),
        f"record_physical_head={bool(getattr(args, 'record_physical_head', False))}",
        "stage2_checkpoint=null",
        "physical_review_enabled=False",
        "online_memory_root=null",
        "env_cfg_type=" + args.env_cfg_type,
        "output_dir=" + str(worker_root / "policy"),
    ]
    return command


def refresh_review(paths, output):
    """A live evidence refresh must never abort the official evaluator."""
    try:
        render_online_runs(paths, output, replace=True, reuse_unchanged=True)
    except Exception as error:
        return dict(
            status="ERROR",
            error=f"{type(error).__name__}: {error}",
            retry="next_refresh",
        )
    return dict(status="READY")


def run(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    if (args.review / "index.html").is_file():
        shutil.copytree(args.review, args.output / "previous_review")
    official = args.official.resolve()
    manifest = read(official / "official_source_manifest.json")
    for name, expected in manifest["files_sha256"].items():
        if sha(official / name) != expected:
            raise ValueError("official source changed: " + name)
    from awam.memory.layered import LayeredPlannerMemory

    released = LayeredPlannerMemory(
        ROOT / "train_awam/data/prior_memory_robodojo", benchmark="robodojo"
    )
    released.verify_integrity()
    from awam.execution.executor import PrimitiveWAMDeployment

    deployment = PrimitiveWAMDeployment(
        checkpoint=args.checkpoint,
        dataset_stats=Path("train_wam/configs/data/normalization_robodojo.json"),
        model_base=Path("ckpts"),
        deployment_config=args.deployment_config,
        device="cuda:0",
        seed=42,
        inference_steps=10,
    ).identity()
    tasks = sorted(
        p.stem
        for p in (official / "task/RoboDojo/tasks").glob("*.py")
        if not p.name.startswith("_")
    )
    if getattr(args, "tasks", None):
        if set(args.tasks) - set(tasks):
            raise ValueError("Unknown official task selection")
        tasks = [task for task in tasks if task in args.tasks]
    jobs = [
        {
            "benchmark": "robodojo",
            "task": task,
            "episode": 0,
            "seed": args.seed,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": deployment["checkpoint_sha256"],
            "action_checkpoint_sha256": deployment["action_checkpoint_sha256"],
            "status": "PENDING",
            "memory_task": released.resolve_task(task),
            "native_task_success": None,
            "native_score": None,
            "error": None,
        }
        for task in tasks
    ]
    write_json(
        args.output / "run_identity.json",
        {
            "official_source_manifest_sha256": sha(
                official / "official_source_manifest.json"
            ),
            "memory_manifest_sha256": sha(
                ROOT / "train_awam/data/prior_memory_robodojo/release_manifest.json"
            ),
            "policy_source_sha256": sha(ROOT / "awam/adapters/robodojo/policy.py"),
            "physical_gt_audit": bool(getattr(args, "audit_physical_gt", False)),
            "prediction_controls_execution": False,
            "audit_source_sha256": {
                str(p.relative_to(ROOT)): sha(p)
                for p in sorted((ROOT / "awam/adapters/robodojo").glob("*.py"))
            },
            "audit_interpreter_relay_sha256": sha(
                ROOT / "awam/evaluation/robodojo_audit_python.sh"
            ),
            "physical_binding_sha256": sha(
                ROOT / "train_awam/configs/robodojo/native_bindings.yaml"
            ),
            "episodes_per_task": 1,
            "eval_num_environment": "1",
            "official_tasks": tasks,
            "memory_task_mapping": {j["task"]: j["memory_task"] for j in jobs},
            "memory_runtime_sha256": {
                str(p): sha(p)
                for p in [
                    Path("awam/memory/layered.py"),
                    Path("awam/memory/materialization.py"),
                    Path("awam/adapters/robodojo/catalog.py"),
                ]
            },
            "policy_python": args.policy_python,
            "sim_python": args.sim_python,
            "deployment_config": str(args.deployment_config),
            "deployment": deployment,
            "env_cfg_type": args.env_cfg_type,
            "seed": args.seed,
        },
    )
    lock = threading.Lock()
    pending = iter(j for j in jobs if j["status"] == "PENDING")
    processes = []
    processes_lock = threading.Lock()
    finished = threading.Event()

    def launch(command, environment, logfile):
        with logfile.open("a") as log:
            p = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        with processes_lock:
            processes.append(p)
        return p

    def worker(index, policy_gpu, sim_gpu):
        worker_root = args.output / f"worker_{index}"
        worker_root.mkdir()
        port = 18850 + index
        env = dict(
            os.environ,
            PATH=str(Path(args.policy_python).parent) + ":" + os.environ["PATH"],
            CUDA_VISIBLE_DEVICES=str(policy_gpu),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
            ROBODOJO_OFFICIAL_ROOT=str(official),
        )

        def boot():
            process = launch(
                policy_command(args, worker_root, port), env, worker_root / "policy.log"
            )
            deadline = time.monotonic() + 900
            while True:
                if process.poll() is not None:
                    raise RuntimeError(
                        "policy server exited; see " + str(worker_root / "policy.log")
                    )
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("policy startup timeout")
                    time.sleep(5)
            return process

        server = None
        try:
            server = boot()
            while True:
                with lock:
                    job = next(pending, None)
                    if job is None:
                        break
                    job.update(
                        status="RUNNING",
                        policy_gpu=policy_gpu,
                        simulator_gpu=sim_gpu,
                        worker=index,
                    )
                directory = args.output / "tasks" / job["task"]
                directory.mkdir(parents=True, exist_ok=True)
                run_id = args.output.name + "_" + job["task"]
                result_dir = (
                    official
                    / "eval_result/RoboDojo"
                    / job["task"]
                    / "AWAM"
                    / args.env_cfg_type
                    / (str(args.seed) + "_" + args.output.name)
                    / run_id
                )
                tmp = directory / "tmp"
                tmp.mkdir()
                sim_env = dict(
                    env,
                    PATH=str(Path(args.sim_python).parent) + ":" + os.environ["PATH"],
                    CONDA_PREFIX=str(Path(args.sim_python).parent.parent),
                    TMPDIR=str(tmp),
                    EVAL_NUM="1",
                    ROBODOJO_RUN_ID=run_id,
                    OMNI_KIT_ACCEPT_EULA="YES",
                    ACCEPT_EULA="Y",
                    **(
                        {"AWAM_GT_AUDIT_ROOT": str((worker_root / "policy").resolve())}
                        if getattr(args, "audit_physical_gt", False)
                        else {}
                    ),
                )
                if getattr(args, "audit_physical_gt", False):
                    relay = tmp / "audit_python"
                    relay.mkdir()
                    (relay / "python").symlink_to(
                        ROOT / "awam/evaluation/robodojo_audit_python.sh"
                    )
                    sim_env.update(
                        PATH=str(relay) + ":" + sim_env["PATH"],
                        AWAM_GT_REAL_PYTHON=str(Path(args.sim_python).resolve()),
                        AWAM_GT_SENSOR_BOOTSTRAP=str(
                            ROOT / "awam/adapters/robodojo/contact_capture.py"
                        ),
                    )
                sim = launch(
                    [
                        "bash",
                        "awam/evaluation/evaluate_robodojo_official.sh",
                        "evaluate",
                        "--task_name",
                        job["task"],
                        "--env_cfg_type",
                        args.env_cfg_type,
                        "--device_id",
                        str(sim_gpu),
                        "--policy_name",
                        "AWAM",
                        "--port",
                        str(port),
                        "--additional_info",
                        args.output.name,
                        "--seed",
                        str(args.seed),
                    ],
                    sim_env,
                    directory / "evaluate.log",
                )
                write_json(
                    directory / "launch.json",
                    {
                        "evaluator_pid": sim.pid,
                        "policy_pid": server.pid,
                        "official_result_dir": str(result_dir.relative_to(ROOT)),
                        "task": job["task"],
                    },
                )
                try:
                    while sim.poll() is None:
                        if server.poll() is not None:
                            raise RuntimeError("policy server exited during evaluation")
                        time.sleep(5)
                    result = read(result_dir / "_result.json")
                    episode = find_episode(worker_root, job["task"], result)
                    if not result or result.get("eval_time") != 1 or episode is None:
                        raise RuntimeError(
                            "No completed single official episode; inspect evaluate.log and policy errors"
                        )
                    path, data = task_manifest(
                        job,
                        episode,
                        result,
                        next(iter(result_dir.glob("episode_*_cam_head_*.mp4")), None),
                    )
                    with lock:
                        job.update(
                            status=data["status"],
                            native_task_success=data["native_task_success"],
                            native_score=data["native_score"],
                            simulator_steps=data["simulator_steps"],
                            run_manifest=str(path),
                            output=str(directory),
                            official_result=str(result_dir / "_result.json"),
                            controller_execution=data["controller_execution"],
                            physical_head_validation=data.get(
                                "physical_head_validation"
                            ),
                        )
                except Exception as error:
                    with lock:
                        job.update(
                            status="ERROR", error=str(error), output=str(directory)
                        )
                finally:
                    stop(sim)
                if job["status"] == "ERROR":
                    # A failed transport may leave its policy waiting for an ack.
                    # Restart that worker before another independent official task.
                    stop(server)
                    server = boot()
        except Exception as error:
            with lock:
                # Do not leave a claimed job indefinitely RUNNING after a worker dies.
                for job in jobs:
                    if job.get("worker") == index and job["status"] == "RUNNING":
                        job.update(status="ERROR", error=str(error))
            (worker_root / "worker_error.txt").write_text(str(error) + "\n")
        finally:
            stop(server)

    def publish():
        with lock:
            snapshot = [dict(j) for j in jobs]
        paths = []
        for j in snapshot:
            directory = args.output / "tasks" / j["task"]
            directory.mkdir(parents=True, exist_ok=True)
            ep = find_episode(args.output / f'worker_{j.get("worker", -1)}', j["task"])
            if ep and j["status"] in {"RUNNING", "ERROR"}:
                path, live = task_manifest(j, ep, name="live_review_manifest.json")
                j["physical_head_validation"] = live.get("physical_head_validation")
                j["controller_execution"] = live["controller_execution"]
            elif j.get("run_manifest"):
                path = Path(j["run_manifest"])
            else:
                path = directory / "run_manifest.json"
                write_json(path, j)
            paths.append(path)
            binding = read(ep / "policy_binding.json", {}) if ep else {}
            model = str(binding.get("planner_model") or "rpent").rsplit("/", 1)[-1]
            backend = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
            j["review_url"] = f'../episodes/{j["task"]}__episode0__{backend}/index.html'
        review_status = refresh_review(paths, args.review)
        write_json(args.output / "review_status.json", review_status)
        metrics_page(args.review / "metrics", snapshot)
        write_json(
            args.output / "progress.json",
            {
                "status": "COMPLETE" if finished.is_set() else "RUNNING",
                "review": review_status,
                "jobs": snapshot,
            },
        )

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(worker, 0, 0, 0)
            while not future.done():
                try:
                    publish()
                except Exception as error:
                    (args.output / "review_error.txt").write_text(repr(error) + "\n")
                time.sleep(20)
            future.result()
        with lock:
            for job in jobs:
                if job["status"] == "PENDING":
                    job.update(
                        status="ERROR", error="No remaining healthy policy worker"
                    )
        finished.set()
        publish()
    finally:
        for process in processes:
            stop(process)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    from awam.cli.evaluate_stage1 import add_common_arguments

    add_common_arguments(parser)
    parser.add_argument(
        "--official", type=Path, default=Path("outputs/robodojo_official/source")
    )
    parser.add_argument("--review", type=Path, default=Path("outputs/robodojo_review"))
    parser.add_argument("--policy-python", default=sys.executable)
    parser.add_argument(
        "--sim-python",
        default=str(Path(sys.executable).resolve().parents[2] / "RoboDojo/bin/python"),
    )
    parser.add_argument(
        "--record-physical-head",
        action="store_true",
        help="Record same-pass predictions with a compatible Stage 1 Head",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        help="Explicit official task subset; default remains all official tasks",
    )
    parser.add_argument(
        "--audit-physical-gt",
        action="store_true",
        help="Read-only per-chunk simulator GT, never policy feedback",
    )
    parser.add_argument("--env-cfg-type", default="arx_x5")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
