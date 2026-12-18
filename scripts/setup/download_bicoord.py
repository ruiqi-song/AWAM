#!/usr/bin/env python3
"""Download BiCoord from a configurable Hugging Face endpoint.

The default ``core`` profile only downloads files consumed by AWAM training:
HDF5 trajectories plus instruction/stage annotations. Existing Git-LFS pointer
files are detected and replaced; materialized files are kept for true resume.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import random
import sys
import time

# These variables must be set before importing huggingface_hub.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402


REPO_ID = "GradiusTwinbee/BiCoord"
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"
CORE_SUFFIXES = (".hdf5", "/instructions/", "/stages/", "scene_info.json", "seed.txt")


def is_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(len(LFS_HEADER)) == LFS_HEADER


def split_for(task: str, episode: int, seed: int) -> str:
    value = int(hashlib.sha256(f"{seed}:{task}:{episode}".encode()).hexdigest()[:8], 16) % 10
    return "train" if value < 8 else ("development" if value == 8 else "confirmation")


def episode_identity(filename: str) -> tuple[str, int] | None:
    parts = filename.split("/")
    if len(parts) < 4 or parts[1] != "demo_clean":
        return None
    stem = Path(parts[-1]).stem
    if not stem.startswith("episode") or not stem[7:].isdigit():
        return None
    return parts[0], int(stem[7:])


def select_files(files: list[str], profile: str, split: str, seed: int) -> list[str]:
    if profile == "full":
        selected = files
    else:
        selected = [name for name in files if name.endswith(CORE_SUFFIXES[0])
                    or any(token in name for token in CORE_SUFFIXES[1:])]
    if split == "all":
        return selected
    result = []
    for name in selected:
        identity = episode_identity(name)
        # Task-level metadata is shared by all splits.
        if identity is None or split_for(*identity, seed) == split:
            result.append(name)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/datasets/bicoord_source"))
    parser.add_argument("--profile", choices=("core", "full"), default="core",
                        help="core≈HDF5+annotations; full also downloads MP4/PKL/assets")
    parser.add_argument("--split", choices=("train", "development", "confirmation", "all"),
                        default="all")
    parser.add_argument("--split-seed", type=int, default=20260828)
    parser.add_argument("--workers", type=int, default=8,
                        help="8 is usually faster and more stable than excessive concurrency")
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--endpoint", default=os.environ["HF_ENDPOINT"])
    args = parser.parse_args(argv)
    if args.workers < 1 or args.retries < 1:
        parser.error("--workers and --retries must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    api = HfApi(endpoint=args.endpoint)
    files = api.list_repo_files(REPO_ID, repo_type="dataset")
    selected = select_files(files, args.profile, args.split, args.split_seed)
    pending = [name for name in selected
               if not (args.output / name).is_file() or is_pointer(args.output / name)]
    materialized = len(selected) - len(pending)
    print(f"endpoint={args.endpoint} profile={args.profile} split={args.split}")
    print(f"selected={len(selected)} resumed={materialized} pending={len(pending)}")
    if not pending:
        print("BiCoord download already complete.")
        return 0

    def download(name: str) -> str:
        last_error = None
        for attempt in range(1, args.retries + 1):
            try:
                hf_hub_download(
                    REPO_ID, name, repo_type="dataset", local_dir=args.output,
                    endpoint=args.endpoint,
                    # Needed because a 131-byte LFS pointer looks like an existing file.
                    force_download=is_pointer(args.output / name),
                )
                if is_pointer(args.output / name):
                    raise RuntimeError("server returned a Git-LFS pointer")
                return name
            except Exception as error:  # network errors vary across requests/httpx versions
                last_error = error
                if attempt < args.retries:
                    time.sleep(min(30.0, 1.5 ** attempt) + random.random())
        raise RuntimeError(f"failed after {args.retries} attempts: {name}: {last_error}")

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, name): name for name in pending}
        for index, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                future.result()
            except Exception as error:
                failures.append(str(error))
            if index == 1 or index % 25 == 0 or index == len(pending):
                print(f"progress={index}/{len(pending)} failures={len(failures)}", flush=True)
    if failures:
        print("\n".join(failures[:20]), file=sys.stderr)
        print("Re-run the same command to resume failed files.", file=sys.stderr)
        return 1
    print("BiCoord download complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
