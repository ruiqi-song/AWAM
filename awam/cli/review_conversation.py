"""Render persisted full-episode evidence as the frozen RPent Conversation Review."""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path

from awam.review.conversation import (
    RPENT_CONVERSATION_REVIEW_NAME,
    render_online_runs,
    render_offline_memory_collection,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=RPENT_CONVERSATION_REVIEW_NAME)
    parser.add_argument("--run-manifest", type=Path, action="append")
    parser.add_argument(
        "--offline-run",
        type=Path,
        action="append",
        help="Frozen offline Memory run directory",
    )
    parser.add_argument(
        "--wam-inference",
        type=Path,
        action="append",
        help="Recorded WAM inference directory to attach to its exact source run",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Refresh pending offline tasks until the run finishes",
    )
    parser.add_argument("--watch-parent-pid", type=int)
    args = parser.parse_args()
    if sum(bool(value) for value in (args.run_manifest, args.offline_run)) != 1:
        parser.error("provide exactly one of --run-manifest or --offline-run")
    if args.offline_run:
        # Default to the maintained collection; explicit output isolates requested reviews.
        benchmarks = {
            json.loads((p / "run_manifest.json").read_text()).get(
                "benchmark", "robodojo"
            )
            for p in args.offline_run
        }
        if len(benchmarks) != 1:
            parser.error("offline reviews cannot mix benchmarks")
        output = args.output or Path(
            "outputs/real_robot_review"
            if benchmarks == {"real_robot"}
            else "outputs/robodojo_review"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        while True:
            with (output.parent / ("." + output.name + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                print(
                    render_offline_memory_collection(
                        args.offline_run,
                        output,
                        replace=True,
                        wam_sources=args.wam_inference,
                    ),
                    flush=True,
                )
            if not args.watch:
                break
            if (
                args.watch_parent_pid
                and not Path(f"/proc/{args.watch_parent_pid}").exists()
            ):
                break
            progress = [
                json.loads((p / "progress.json").read_text()) for p in args.offline_run
            ]
            if all(d.get("status") != "RUNNING" for d in progress):
                break
            time.sleep(30)
    elif args.output is None:
        parser.error("--output is required for non-offline reviews")
    else:
        print(render_online_runs(args.run_manifest, args.output, replace=args.replace))


if __name__ == "__main__":
    main()
