"""Materialize mixed-source normalization and frozen instruction embeddings."""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np
import torch

from awam.execution.codec import PROMPT, condition_cache_path
from awam.contracts.common import file_sha256 as _sha


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _statistics(root: Path, *, train_only: bool = False) -> dict:
    from train_wam.data.native_observation import open_native_hdf5

    grouped: dict[str, list[tuple[int, int, int, object, object]]] = defaultdict(list)
    with (root / "samples.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if train_only and not (
                row.get("split") == "train" and row.get("training_eligible")
            ):
                continue
            ref = row["target"]["action_ref"]
            proprio = row["model_visible"].get("proprio_ref", {})
            grouped[ref["source"]].append(
                (
                    int(ref["start"]),
                    int(ref["valid_length"]),
                    int(row["frame_index"]),
                    ref.get("dataset", "/joint_action/vector"),
                    proprio.get("dataset", "/joint_action/vector"),
                )
            )
    action_sum = np.zeros(14, dtype=np.float64)
    action_square_sum = np.zeros(14, dtype=np.float64)
    state_sum = np.zeros(14, dtype=np.float64)
    state_square_sum = np.zeros(14, dtype=np.float64)
    action_count = state_count = 0

    def accumulate(values, total, square):
        total += values.sum(axis=0)
        square += np.square(values).sum(axis=0)

    for source, rows in grouped.items():
        path = Path(source)
        with open_native_hdf5(str(path)) as handle:
            for start, valid, frame, names, state_names in rows:
                names = [names] if isinstance(names, str) else list(names)
                values = np.concatenate(
                    [
                        np.asarray(
                            handle[name][start : start + valid], dtype=np.float64
                        )
                        for name in names
                    ],
                    axis=1,
                )
                accumulate(values, action_sum, action_square_sum)
                action_count += len(values)
                state_names = (
                    [state_names] if isinstance(state_names, str) else list(state_names)
                )
                values = np.concatenate(
                    [
                        np.asarray(handle[name][[frame]], dtype=np.float64)
                        for name in state_names
                    ],
                    axis=1,
                )
                accumulate(values, state_sum, state_square_sum)
                state_count += 1
    if not action_count or not state_count:
        raise ValueError("no normalization observations")

    def payload(total: np.ndarray, square: np.ndarray, count: int) -> dict:
        mean = total / count
        variance = np.maximum(square / count - np.square(mean), 0.0)
        return {
            "global_mean": mean.tolist(),
            "global_std": np.maximum(np.sqrt(variance), 1e-6).tolist(),
            "count": int(count),
        }

    result = {
        "schema": "primitivewam-normalization-v1",
        "source_dataset_sha256": _sha(root / "samples.jsonl"),
        "action": {"default": payload(action_sum, action_square_sum, action_count)},
        "state": {"default": payload(state_sum, state_square_sum, state_count)},
    }
    _atomic_json(root / "normalization.json", result)
    return result


def _cache(
    root: Path,
    model_id: Path,
    tokenizer_id: Path,
    batch_size: int,
    *,
    output: Path | None = None,
    inventory_path: Path | None = None,
    train_only: bool = False,
    exclude_confirmation: bool = False,
) -> dict:
    wam = Path("train_wam/model/src").resolve()
    if str(wam) not in sys.path:
        sys.path.insert(0, str(wam))
    from wam.models.wan22.helpers.loader import _load_registered_model
    from wam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    conditions = set()
    with (root / "samples.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if exclude_confirmation and row.get("split") == "confirmation":
                continue
            if not train_only or (
                row.get("split") == "train" and row.get("training_eligible")
            ):
                conditions.add(row["wam_condition"])
    prompts = [
        (condition, PROMPT.format(condition=condition))
        for condition in sorted(conditions)
    ]
    output = output or (root / "text_cache")
    output.mkdir(exist_ok=True)
    prompts = [
        (condition, prompt)
        for condition, prompt in prompts
        if not condition_cache_path(output, condition).is_file()
    ]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if prompts:
        encoder_path = (
            model_id / "models_t5_umt5-xxl-enc-bf16.pth"
            if model_id.is_dir()
            else model_id
        )
        encoder = _load_registered_model(
            str(encoder_path),
            "wan_video_text_encoder",
            torch_dtype=torch.bfloat16,
            device=device,
        ).eval()
        tokenizer = HuggingfaceTokenizer(
            name=str(tokenizer_id), seq_len=128, clean="whitespace"
        )
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                text = [value[1] for value in batch]
                ids, mask = tokenizer(text, return_mask=True, add_special_tokens=True)
                ids, mask = ids.to(device), mask.to(device=device, dtype=torch.bool)
                context = encoder(ids, mask)
                for index, (condition, _) in enumerate(batch):
                    path = condition_cache_path(output, condition)
                    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
                    torch.save(
                        {
                            "context": context[index].detach().cpu().to(torch.bfloat16),
                            "mask": mask[index].detach().cpu(),
                        },
                        temporary,
                    )
                    os.replace(temporary, path)
        del encoder
        torch.cuda.empty_cache()
    files = sorted(condition_cache_path(output, condition) for condition in conditions)
    inventory = {
        "schema": "primitivewam-condition-cache-inventory-v1",
        "conditions": len(conditions),
        "files": len(files),
        "source_dataset_sha256": _sha(root / "samples.jsonl"),
        "entries": [{"name": path.name, "sha256": _sha(path)} for path in files],
    }
    _atomic_json(inventory_path or (root / "condition_cache_inventory.json"), inventory)
    return inventory


def _bind(root: Path) -> dict:
    manifest_path = root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    normalization = root / "normalization.json"
    inventory = root / "condition_cache_inventory.json"
    if not normalization.is_file() or not inventory.is_file():
        raise FileNotFoundError("normalization or condition cache inventory is missing")
    manifest["normalization"] = "normalization.json"
    manifest["normalization_sha256"] = _sha(normalization)
    manifest["condition_cache"] = "text_cache"
    manifest["condition_cache_inventory"] = "condition_cache_inventory.json"
    manifest["condition_cache_inventory_sha256"] = _sha(inventory)
    manifest["asset_status"] = "PASS"
    _atomic_json(manifest_path, manifest)
    return manifest
