"""Publish annotation-derived RoboDojo Primitive data without authorizing training."""

import argparse
import json
from pathlib import Path
from train_wam.data.construction.robodojo_primitive import build


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--labels", type=Path, default=Path("data/datasets/robodojo_label_9")
    )
    origins = p.add_mutually_exclusive_group()
    origins.add_argument(
        "--reference",
        type=Path,
        help="Frozen episode/split metadata from an existing release",
    )
    origins.add_argument(
        "--source",
        type=Path,
        help="Native task/arx_x5/data HDF5 root; no task-SFT baseline required",
    )
    p.add_argument("--rules", type=Path)
    p.add_argument("--jpeg-decoded-color-order", choices=["rgb", "bgr"])
    p.add_argument(
        "--color-order-evidence",
        help="Source-grounded reason for the encoded color convention",
    )
    p.add_argument(
        "--output", type=Path, default=Path("data/datasets/robodojo_primitive_9")
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--validation-samples",
        type=int,
        help="Two-way episode-isolated split with exactly this many validation windows",
    )
    p.add_argument("--whitelist", type=Path)
    p.add_argument(
        "--primitive-only",
        action="store_true",
        help="Do not validate Skill metadata; preserve source annotations",
    )
    p.add_argument(
        "--exclude-episode",
        action="append",
        default=[],
        metavar="TASK/EPISODE",
        help="Explicit hash-recorded source exclusion",
    )
    p.add_argument(
        "--reject-invalid-primitives",
        action="store_true",
        help="Record and exclude compositions missing required source slots instead of fabricating them",
    )
    p.add_argument(
        "--reject-invalid-episodes",
        action="store_true",
        help="Quarantine structurally invalid source episodes with source hash and exact lane error; never repair boundaries",
    )
    p.add_argument(
        "--allow-terminal-observation-omission",
        action="store_true",
        help="Allow annotations to omit exactly the final native observation; never extend labels",
    )
    a = p.parse_args()
    reference = (
        a.reference
        if a.reference is not None or a.source is not None
        else Path("data/datasets/robodojo_primitive_8")
    )
    m = build(
        a.labels,
        reference,
        a.output,
        a.workers,
        a.whitelist,
        primitive_only=a.primitive_only,
        excluded_episodes=a.exclude_episode,
        reject_invalid_primitives=a.reject_invalid_primitives,
        validation_samples=a.validation_samples,
        allow_terminal_observation_omission=a.allow_terminal_observation_omission,
        reject_invalid_episodes=a.reject_invalid_episodes,
        source=a.source,
        rules=a.rules,
        jpeg_decoded_color_order=a.jpeg_decoded_color_order,
        color_order_evidence=a.color_order_evidence,
    )
    print(
        json.dumps(
            {
                k: m[k]
                for k in (
                    "status",
                    "publication_status",
                    "split_counts",
                    "training_authorized",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
