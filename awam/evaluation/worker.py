"""Consume an online evaluation queue while keeping models resident per GPU."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from awam.evaluation.online import main as run_one
from awam.evaluation.suite import aggregate, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _queue_transaction(queue: Path, callback):
    lock_path = queue.with_suffix(queue.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        state = json.loads(queue.read_text())
        result = callback(state)
        if result != "WAIT":
            write_json(queue, state)
        fcntl.flock(stream, fcntl.LOCK_UN)
    return result


def _claim(queue: Path, worker_index: int) -> dict | str | None:
    def claim(state):
        pending = state.get("pending") or []
        if not pending:
            # The suite writes the complete immutable queue before workers
            # start; jobs are never appended dynamically. Once no pending job
            # remains, this worker can exit even if another worker is still
            # running. Waiting would keep its resident model and GPU allocated.
            return None
        if state.get("scheduling") == "shared_fifo_independent_tasks/v1":
            job = pending.pop(0)
            state.setdefault("running", {})[job["job_id"]] = {
                **job, "worker_index": worker_index, "started_at": time.time()}
            return job
        running = list((state.get("running") or {}).values())
        if state.get("scheduling") == "shared_task_serial/v1":
            busy = {(row.get("benchmark"), row["task"]) for row in running}
            index = next((index for index, row in enumerate(pending)
                          if (row.get("benchmark"), row["task"]) not in busy), None)
            if index is None:
                return "WAIT"
            job = pending.pop(index)
            state.setdefault("running", {})[job["job_id"]] = {
                **job, "worker_index": worker_index, "started_at": time.time()}
            return job
        active_episode = min(
            [int(row["episode"]) for row in pending + running])
        index = next((index for index, row in enumerate(pending)
                      if int(row["episode"]) == active_episode), None)
        if index is None:
            return "WAIT"
        job = pending.pop(index)
        state.setdefault("running", {})[job["job_id"]] = {
            **job, "worker_index": worker_index, "started_at": time.time()}
        return job
    return _queue_transaction(queue, claim)


def _complete(queue: Path, job: dict, worker_index: int,
              status: str, error: str | None) -> None:
    def complete(state):
        state.setdefault("running", {}).pop(job["job_id"], None)
        state.setdefault("completed", {})[job["job_id"]] = {
            **job, "worker_index": worker_index, "status": status,
            "error": error, "completed_at": time.time()}
    _queue_transaction(queue, complete)


def _all_jobs(queue: Path) -> list[dict]:
    state = json.loads(queue.read_text())
    return [*state.get("pending", []), *state.get("running", {}).values(),
            *state.get("completed", {}).values()]


def _refresh_overview(queue: Path) -> None:
    aggregate(queue.parent, _all_jobs(queue), threading.Lock())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--worker-count", type=int, required=True)
    args = parser.parse_args()
    # BiCoord changes the process cwd while constructing an environment.  A
    # resident worker serves more than one job, so every scheduler path must be
    # anchored before the first task is allowed to enter the benchmark runtime.
    args.queue = args.queue.resolve()
    resident: dict = {}
    async_review = json.loads(args.queue.read_text()).get("async_review", False)
    while True:
        job = _claim(args.queue, args.worker_index)
        if job is None:
            break
        if job == "WAIT":
            time.sleep(1)
            continue
        target = (PROJECT_ROOT / Path(job["output"])).resolve()
        print(
            f"claimed {job['job_id']}: "
            f"{job['task']} episode={job['episode']} output={target}",
            flush=True,
        )
        manifest = target / "run_manifest.json"
        target.mkdir(parents=True, exist_ok=True)
        status, error = "ERROR", None
        try:
            os.chdir(PROJECT_ROOT)
            if job.get('official_test'):
                from awam.evaluation.bicoord_screening import prepare_official_job
                prepare_official_job(job, args.queue, args.worker_index)
            run_one(job["argv_by_worker"][str(args.worker_index)],
                    resident_models=resident)
            # The benchmark runtime may change cwd.  Restore the repository
            # boundary before consuming project-relative evidence paths or
            # claiming another resident job.
            os.chdir(PROJECT_ROOT)
            if not manifest.is_file():
                raise FileNotFoundError(f"run manifest was not generated: {manifest}")
            row = json.loads(manifest.read_text())
            status, error = str(row.get("status") or "ERROR"), row.get("error")
            if not async_review:
                review = subprocess.run(
                    [sys.executable, "-m", "awam.cli.review_conversation", "--run-manifest",
                     str(manifest), "--output", str(target / "review"), "--replace"], check=False, cwd=PROJECT_ROOT,
                    capture_output=True, text=True)
                if review.returncode:
                    (target / "review_error.log").write_text(
                        review.stdout + review.stderr)
        except Exception as exc:
            status, error = "ERROR", f"{type(exc).__name__}: {exc}"
            if not manifest.is_file():
                write_json(manifest, {"benchmark":job['benchmark'], "task":job['task'],
                    "episode":job['episode'], "reset_seed":job['reset_seed'],
                    "status":status, "error":error, "native_task_success":None})
        finally:
            os.chdir(PROJECT_ROOT)
        _complete(args.queue, job, args.worker_index, status, error)
        print(
            f"completed {job['job_id']}: "
            f"status={status} error={error}",
            flush=True,
        )
        if not async_review:
            _refresh_overview(args.queue)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
