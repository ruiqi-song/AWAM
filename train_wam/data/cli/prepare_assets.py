"""Prepare dataset statistics, asset bindings and complete instruction caches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from train_wam.data.assets import _bind, _cache, _statistics
from awam.execution.codec import PROMPT
from train_wam.data.artifacts import sha256, write_json, relative, ROOT
from awam.cli import dispatch


# dataset
def _dataset_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--model-id", type=Path, default=Path("data_public/data_models/Wan2.2-TI2V-5B")
    )
    parser.add_argument(
        "--tokenizer-id",
        type=Path,
        default=Path("data_public/data_models/Wan2.1-T2V-1.3B/google/umt5-xxl"),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bind-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--statistics-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--cache-output", type=Path)
    parser.add_argument("--inventory-output", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.bind_only:
        manifest = _bind(root)
        print(json.dumps({"asset_status": manifest["asset_status"]}, indent=2))
        return
    if args.cache_only:
        inventory = _cache(
            root,
            args.model_id.resolve(),
            args.tokenizer_id.resolve(),
            args.batch_size,
            output=(args.cache_output.resolve() if args.cache_output else None),
            inventory_path=(
                args.inventory_output.resolve() if args.inventory_output else None
            ),
            train_only=args.train_only,
        )
        print(
            json.dumps(
                {"conditions": inventory["conditions"], "status": "PASS"}, indent=2
            )
        )
        return
    if args.statistics_only:
        statistics = _statistics(root, train_only=args.train_only)
        print(
            json.dumps(
                {
                    "action_count": statistics["action"]["default"]["count"],
                    "state_count": statistics["state"]["default"]["count"],
                    "status": "PASS",
                },
                indent=2,
            )
        )
        return
    statistics = _statistics(root, train_only=args.train_only)
    inventory = _cache(
        root, args.model_id.resolve(), args.tokenizer_id.resolve(), args.batch_size
    )
    _bind(root)
    print(
        json.dumps(
            {
                "normalization_action_count": statistics["action"]["default"]["count"],
                "conditions": inventory["conditions"],
                "status": "PASS",
            },
            indent=2,
        )
    )


# primitive
def prepare_primitive_cache(root: Path, model: Path, tokenizer: Path, batch_size: int):
    sys.path.insert(0, str(ROOT / "train_wam/model/src"))
    from wam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    m = json.loads((root / "dataset_manifest.json").read_text())
    if (
        m["schema"]
        not in {"robodojo-primitive-release/v1", "piper-real-primitive-release/v1"}
        or sha256(root / "samples.jsonl") != m["artifacts_sha256"]["samples.jsonl"]
    ):
        raise ValueError("Primitive release identity mismatch")
    conditions = set()
    for line in (root / "samples.jsonl").open():
        row = json.loads(line)
        if row["split"] != "confirmation":
            conditions.add(row["wam_condition"])
    t = HuggingfaceTokenizer(name=str(tokenizer), seq_len=128, clean="whitespace")
    lengths = [
        len(
            t.tokenizer(
                t._clean(PROMPT.format(condition=c)),
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
        )
        for c in conditions
    ]
    if not lengths or max(lengths) > 128:
        raise ValueError("complete Primitive prompt exceeds encoder capacity")
    inventory = _cache(root, model, tokenizer, batch_size, exclude_confirmation=True)
    inventory.update(
        untruncated_max_tokens=max(lengths),
        confirmation_excluded=True,
        identity=dict(
            encoder=relative(model / "models_t5_umt5-xxl-enc-bf16.pth"),
            encoder_sha256=sha256(model / "models_t5_umt5-xxl-enc-bf16.pth"),
            tokenizer_files={
                p.name: sha256(p) for p in tokenizer.iterdir() if p.is_file()
            },
            prompt_template=PROMPT,
            max_length=128,
        ),
    )
    write_json(root / "condition_cache_inventory.json", inventory)
    m["condition_cache_inventory"] = "condition_cache_inventory.json"
    m["text_cache_status"] = "PASS"
    m["release_gates"]["text_cache"] = "PASS"
    m["artifacts_sha256"]["condition_cache_inventory.json"] = sha256(
        root / "condition_cache_inventory.json"
    )
    write_json(root / "dataset_manifest.json", m)
    print(
        f"Cached {len(conditions)} complete Primitive instructions; max tokens={max(lengths)}"
    )


def _primitive_cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path("data/datasets/robodojo_primitive_9")
    )
    p.add_argument(
        "--model", type=Path, default=Path("data_public/data_models/Wan2.2-TI2V-5B")
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data_public/data_models/Wan2.1-T2V-1.3B/google/umt5-xxl"),
    )
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args(argv)
    prepare_primitive_cache(a.root, a.model, a.tokenizer, a.batch_size)


def main(argv=None):
    return dispatch(
        __doc__,
        {
            "dataset": _dataset_cli,
            "primitive": _primitive_cli,
        },
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
