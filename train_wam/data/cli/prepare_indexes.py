"""Prepare condition catalogs and fixed training/validation indexes."""
from __future__ import annotations

import argparse
import json
import hashlib
import os
from pathlib import Path
from train_wam.data.catalog import build as build_catalog
from collections import defaultdict
from copy import deepcopy
from awam.cli import dispatch
from awam.contracts.common import file_sha256


# catalog
def _catalog_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/primitivewam_10"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewed-override", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    result = build_catalog(args.dataset, args.output,
                   reviewed_overrides=tuple(args.reviewed_override))
    print(json.dumps({"status": result["status"], **result["counts"],
                      "catalog_hash": result["catalog_hash"]}, indent=2))


# validation
def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")) + "\n")


def _rank(seed: int, sample_id: str) -> str:
    return hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()


def _validation_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--validation-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    if manifest.get("status") != "PASS" or not manifest.get("training_authorized"):
        raise ValueError("Dataset 11 is not accepted for training smoke")

    review = json.loads((root / "review_records.json").read_text())
    skill_by_card = {}
    for episode in review["episodes"]:
        for card in episode["cards"]:
            skill_by_card[(episode["task"], int(episode["episode"]),
                           int(card["card"]))] = " + ".join(card["skill_names"])

    train: list[dict] = []
    development: list[dict] = []
    with (root / "samples.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            entry = {
                "sample_id": row["sample_id"], "split": row["split"],
                "task": row["task"], "episode": row["episode"],
                "lineage": row["global_lineage_id"], "repeat": False,
            }
            step = row["model_visible"]["step"]
            entry["primitive_pattern"] = "|".join(
                f"{arm}:{step[arm]['primitive']}" if step.get(arm) else f"{arm}:inactive"
                for arm in ("left", "right"))
            entry["skill_pattern"] = skill_by_card[
                (row["task"], int(row["episode"]), int(row["card"]))]
            if row["split"] == "train":
                train.append(entry)
            elif row["split"] == "development":
                development.append(entry)

    expected = manifest["split_counts"]
    if len(train) != expected["train"] or len(development) != expected["development"]:
        raise ValueError("split count differs from Dataset 11 manifest")
    train.sort(key=lambda row: _rank(args.seed, row["sample_id"]))
    for index, row in enumerate(train):
        row["draw_index"] = index

    # Match v2.12 exactly: freeze a joint Task/Skill/Primitive-stratified
    # development panel. Confirmation remains untouched.
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in development:
        groups[(row["task"], row["skill_pattern"],
                row["primitive_pattern"])].append(row)
    if args.validation_size < len(groups) or args.validation_size > len(development):
        raise ValueError("validation size cannot cover all Task/Skill/Primitive strata")
    quotas = {key: 1 for key in groups}
    remaining = args.validation_size - len(groups)
    residual_total = len(development) - len(groups)
    exact = {key: remaining * (len(rows) - 1) / residual_total if residual_total else 0.0
             for key, rows in groups.items()}
    for key, value in exact.items():
        quotas[key] += int(value)
    remainder = args.validation_size - sum(quotas.values())
    for key in sorted(groups, key=lambda item: (
            -(exact[item] - int(exact[item])), item))[:remainder]:
        quotas[key] += 1
    selected = []
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda row: _rank(args.seed, row["sample_id"]))
        selected.extend(rows[:quotas[key]])
    selected.sort(key=lambda row: (row["task"], row["sample_id"]))

    _write(root / "train_all_index.jsonl", train)
    _write(root / "validation_typical_1000_index.jsonl", selected)
    manifest["indices"] = {
        "sparse_candidate_train": {"path": "train_all_index.jsonl", "samples": len(train),
                  "sha256": file_sha256(root / "train_all_index.jsonl"),
                  "policy": "all train-split samples in deterministic hash order"},
        "validation": {"path": "validation_typical_1000_index.jsonl",
                       "samples": len(selected),
                       "sha256": file_sha256(root / "validation_typical_1000_index.jsonl"),
                       "policy": "joint Task/Skill/Primitive-stratified deterministic development-only panel"},
    }
    all_frames_path = root / "training_all_frames_manifest.json"
    if all_frames_path.is_file():
        all_frames = json.loads(all_frames_path.read_text())
        if (all_frames.get("status") != "FROZEN" or
                all_frames.get("source_sha256") != manifest["dataset_hash"]):
            raise ValueError("all-frame view does not bind the accepted Dataset 11 payload")
        manifest["indices"]["train"] = {
            "path": all_frames["index"], "samples": all_frames["sample_count"],
            "sha256": all_frames["index_sha256"],
            "samples_path": all_frames["samples"],
            "samples_sha256": all_frames["samples_sha256"],
            "policy": all_frames["selection"],
        }
    (root / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({"train": len(train), "validation": len(selected),
                      "validation_tasks": len({row['task'] for row in selected})}))


# training
def _write_row(stream, row: dict) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":")) + "\n")


def _training_cli(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--samples", default="training_all_frames.jsonl")
    parser.add_argument("--index", default="training_all_frames_index.jsonl")
    parser.add_argument("--manifest", default="training_all_frames_manifest.json")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    source = root / "samples.jsonl"
    output = root / args.samples
    index = root / args.index
    manifest_path = root / args.manifest

    # Every card has a mandatory start-boundary sample. Use that reviewed,
    # canonical-condition row as the immutable template for all frames in the
    # same composition. Development/confirmation rows are never admitted.
    templates: dict[tuple[str, int], dict] = {}
    source_train_samples = 0
    train_lineages: set[str] = set()
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train":
                continue
            source_train_samples += 1
            train_lineages.add(str(row["global_lineage_id"]))
            if int(row["frame_index"]) == int(row["composition_interval"][0]):
                key = (str(row["global_lineage_id"]), int(row["card"]))
                if key in templates:
                    raise RuntimeError(f"duplicate start-boundary template: {key}")
                templates[key] = row
    if not templates:
        raise RuntimeError("no train composition templates found")

    output_tmp = output.with_suffix(output.suffix + ".tmp")
    index_tmp = index.with_suffix(index.suffix + ".tmp")
    count = 0
    with output_tmp.open("w", encoding="utf-8") as sample_stream,\
            index_tmp.open("w", encoding="utf-8") as index_stream:
        for key in sorted(templates):
            template = templates[key]
            start, end = map(int, template["composition_interval"])
            if end <= start:
                raise RuntimeError(f"empty composition interval: {key}")
            for frame in range(start, end):
                row = deepcopy(template)
                valid = min(32, end - frame)
                sample_id = f"{template['episode_id']}__c{template['card']}__f{frame}"
                row["sample_id"] = sample_id
                row["frame_index"] = frame
                row["model_visible"]["proprio_ref"]["frame"] = frame
                row["target"]["action_ref"]["start"] = frame + 1
                row["target"]["action_ref"]["valid_length"] = valid
                row["target"]["prefix_valid_mask"] = [1] * valid + [0] * (32 - valid)
                requested = list(range(frame, frame + 33, 4))
                row["video_target"]["requested_frames"] = requested
                row["video_target"]["source_frames"] = [min(value, end) for value in requested]
                row["video_target"]["prefix_valid_mask"] = [
                    int(value <= end) for value in requested]
                row["sampling_bucket"] = "all_frames"
                row["sampling_memberships"] = [{
                    "stream": "all_frames", "stride": 1,
                    "composition_start": start, "composition_end": end,
                }]
                _write_row(sample_stream, row)
                _write_row(index_stream, {
                    "draw_index": count,
                    "sample_id": sample_id,
                    "repeat": False,
                })
                count += 1
    os.replace(output_tmp, output)
    os.replace(index_tmp, index)
    manifest = {
        "schema": "train-wam-all-frame-training-view/v1",
        "status": "FROZEN",
        "source": "samples.jsonl",
        "source_sha256": file_sha256(source),
        "source_train_samples": source_train_samples,
        "split": "train",
        "train_lineages": len(train_lineages),
        "compositions": len(templates),
        "selection": "every integer frame in each train composition interval [start,end)",
        "stride": 1,
        "samples": args.samples,
        "samples_sha256": file_sha256(output),
        "index": args.index,
        "index_sha256": file_sha256(index),
        "sample_count": count,
        "validation_and_confirmation_included": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def main(argv=None):
    return dispatch(__doc__, {
        'catalog': _catalog_cli,
        'validation': _validation_cli,
        'training': _training_cli,
    }, argv)


if __name__ == '__main__':
    raise SystemExit(main())
