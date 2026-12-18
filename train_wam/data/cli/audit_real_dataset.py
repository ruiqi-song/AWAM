"""Audit real dataset timing and sampling against the original recording."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from awam.cli import dispatch
from train_wam.data.review.real_dataset import audit_sampling, audit_timing

# sampling


def _sampling_cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    audit_sampling(a.root, a.output)


# timing


def _timing_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            "data/datasets/piper_real_data/raw_data/number_sort_without_box_real/piper_x_dual"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/real_primitive_1/number_sort_timing_audit"),
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.root / "data").glob("*.parquet"))
    rows = []
    with (args.output / "episodes.jsonl").open("w") as out, ProcessPoolExecutor(
        max_workers=args.workers
    ) as pool:
        for row in pool.map(audit_timing, paths, chunksize=1):
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            if len(rows) % 20 == 0:
                print(f"{len(rows)}/{len(paths)}", flush=True)
    summary = dict(
        episodes=len(rows),
        videos=sum(len(r["videos"]) for r in rows),
        action_state_mismatch_episodes=[r["episode"] for r in rows if r["mismatches"]],
        parquet_index_or_time_gaps=[
            r["episode"]
            for r in rows
            if r["frame_index_gaps"] or r["global_index_gaps"] or r["timestamp_gaps"]
        ],
        video_count_or_pts_issues=[
            dict(episode=r["episode"], camera=v["camera"])
            for r in rows
            for v in r["videos"]
            if not v["frame_count_matches_parquet"]
            or v["pts_gaps"] is None
            or v["pts_gaps"]
        ],
        caveat="Uniform export timestamps, PTS and frame counts cannot rule out capture-time drops or prior reindexing/resampling; original device timestamps/capture logs are absent.",
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main(argv=None):
    return dispatch(
        __doc__,
        {
            "sampling": _sampling_cli,
            "timing": _timing_cli,
        },
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
