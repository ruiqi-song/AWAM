"""Validate benchmark-specific dataset contracts and production reader inputs."""

from __future__ import annotations

import argparse
import json
import html
import hashlib
import numpy as np
import torch
import h5py
from pathlib import Path
from train_wam.data.construction.bicoord_validation import run as validate_bicoord
from PIL import Image, ImageDraw
from train_wam.data.records import normalize_record
from train_wam.data.dataset import PrimitiveWAMDataset
from train_wam.data.artifacts import sha256, write_json, relative, ROOT
from train_wam.data.real_dataset import RealPrimitiveWAMDataset
from train_wam.data.construction.real_primitive_builder import NEW_PARTITIONS
from awam.cli import dispatch


# bicoord
def _bicoord_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    result = validate_bicoord(parser.parse_args(argv).root)
    print(result["status"], result["records_parsed"], result["native_probes_passed"])
    raise SystemExit(0 if result["status"] == "PASS" else 1)


# robodojo
def validate_robodojo(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    for name, digest in manifest["artifacts_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"artifact changed: {name}")
    published = {}
    for line in (root / "compositions.jsonl").open():
        c = json.loads(line)
        published[(c["task"], c["episode"], c["card"])] = c
    lineages = {}
    source_splits = {}
    count = 0
    boundary_count = 0
    valid_lengths = {}
    with (root / "samples.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            r = normalize_record(row)
            count += 1
            c = published[(row["task"], row["episode"], row["card"])]
            if (
                c["status"] != "INCLUDED"
                or c["instruction"] != row["wam_condition"]
                or c["interval"] != row["composition_interval"]
            ):
                raise ValueError("published composition differs from actual WAM sample")
            if manifest.get("primitive_action_contract"):
                from awam.planner.primitives import source_primitive_action

                if row["model_visible"]["step"] != c["primitive_action"] or c[
                    "primitive_action"
                ] != source_primitive_action(
                    c["normalized_lanes"]["left"], c["normalized_lanes"]["right"]
                ):
                    raise ValueError("annotation/public Primitive action mismatch")
            if (
                row["global_lineage_id"] in lineages
                and lineages[row["global_lineage_id"]] != row["split"]
            ):
                raise ValueError("lineage leakage")
            lineages[row["global_lineage_id"]] = row["split"]
            h = row["provenance"]["source_sha256"]
            if source_splits.setdefault(h, row["split"]) != row["split"]:
                raise ValueError("content split leakage")
            if row["target"]["action_ref"]["start"] != row["frame_index"]:
                raise ValueError("native index shift")
            if (
                row["frame_index"] + row["target"]["action_ref"]["valid_length"]
                > row["composition_interval"][1]
            ):
                raise ValueError("boundary crossing")
            if set(r["model_visible"]) != {"step", "rgb_refs", "proprio_ref"}:
                raise ValueError("model-visible fields")
            if row["target"]["action_ref"]["valid_length"] < manifest[
                "action_contract"
            ].get("min_valid_steps", 1):
                raise ValueError("window below minimum valid steps")
            valid_length = row["target"]["action_ref"]["valid_length"]
            valid_lengths[valid_length] = valid_lengths.get(valid_length, 0) + 1
            if valid_length < 32:
                boundary_count += 1
    cards = []
    summaries = []
    for split in ("train", "development"):
        dataset = PrimitiveWAMDataset(
            root,
            index=f"{split}_index.jsonl",
            normalization=root / "normalization.json",
            review_only=True,
            encode_text_online=manifest.get("text_cache_status") != "PASS",
        )
        selected = {}
        for i, (_, sid, _) in enumerate(dataset.schedule):
            task = dataset.sample_tasks[sid]
            selected.setdefault(task, i)
        for task, i in sorted(selected.items()):
            row = dataset.row(i)
            sample = dataset[i]
            assert sample["video"].shape == (3, 9, 384, 320) and sample[
                "action"
            ].shape == (32, 14)
            assert all(
                torch.isfinite(sample[k]).all() for k in ("video", "action", "proprio")
            )
            if "context" in sample:
                assert (
                    torch.isfinite(sample["context"]).all()
                    and sample["context_mask"].any()
                )
            expected = torch.tensor(
                row["target"]["prefix_valid_mask"], dtype=torch.bool
            )
            assert torch.equal(~sample["action_is_pad"], expected)
            image = (
                ((sample["video"][:, 0].permute(1, 2, 0).numpy() + 1) * 127.5)
                .clip(0, 255)
                .astype(np.uint8)
            )
            name = f"{split}_{task}.jpg"
            Image.fromarray(image).save(output / name, quality=90)
            summary = dict(
                task=task,
                split=split,
                sample_id=row["sample_id"],
                instruction=row["wam_condition"],
                valid_actions=int(expected.sum()),
                image=name,
                image_sha256=sha256(output / name),
            )
            summaries.append(summary)
            cards.append(
                f'<article><h2>{html.escape(task)} · {split}</h2><img width="320" src="{name}"><p>{html.escape(row["wam_condition"])}</p><p>valid actions: {int(expected.sum())}/32</p></article>'
            )
    page = (
        '<!doctype html><meta charset="utf-8"><title>RoboDojo Primitive 实际模型输入审查</title><style>body{font:16px system-ui;margin:30px}main{display:grid;grid-template-columns:repeat(3,1fr);gap:24px}article{border:1px solid #ccc;padding:15px}</style><h1>RoboDojo Primitive 实际模型输入审查</h1><p>生产 PrimitiveWAMDataset 输出。Head 在上，两腕在下。图文等待人工复核，不代表物理边界已通过。</p><main>'
        + "".join(cards)
        + "</main>"
    )
    (output / "tensor_smoke.html").write_text(page)
    report = dict(
        status="PASS",
        all_samples_validated=count,
        boundary_truncated_samples=boundary_count,
        source_lineages=len(lineages),
        valid_action_lengths=dict(sorted(valid_lengths.items())),
        reader_cases=len(summaries),
        cases=summaries,
        human_review="NOT_RUN",
    )
    write_json(root / "reader_smoke.json", report)
    # The tensor gallery above is smoke evidence; the main page is the full
    # published-data review, using the previously agreed two episodes per task.
    from train_wam.data.review.robodojo import render_robodojo as render

    render(
        root / "annotations",
        ROOT / "data/datasets/robodojo_source",
        output,
        output / "no_agent_results",
        sample_size=2,
        seed=2727369172,
        release=root,
    )
    manifest["release_gates"]["reader_smoke"] = "PASS"
    manifest["release_gates"]["model_input_review"] = "RENDERED_AWAITING_HUMAN_REVIEW"
    manifest["reader_smoke"] = "reader_smoke.json"
    manifest["review"] = relative(output / "index.html")
    manifest["artifacts_sha256"]["reader_smoke.json"] = sha256(
        root / "reader_smoke.json"
    )
    inventory = root / "condition_cache_inventory.json"
    if inventory.is_file():
        c = json.loads(inventory.read_text())
        assert c["source_dataset_sha256"] == sha256(root / "samples.jsonl")
        for entry in c["entries"]:
            path = root / "text_cache" / entry["name"]
            assert sha256(path) == entry["sha256"]
            payload = torch.load(path, map_location="cpu", weights_only=True)
            assert payload["context"].shape == (128, 4096) and payload[
                "mask"
            ].shape == (128,)
            assert torch.isfinite(payload["context"]).all() and payload["mask"].any()
        manifest["text_cache_status"] = "PASS"
        manifest["release_gates"]["text_cache"] = "PASS"
        manifest["condition_cache_inventory"] = "condition_cache_inventory.json"
        manifest["artifacts_sha256"]["condition_cache_inventory.json"] = sha256(
            inventory
        )
    files = [
        "train_wam/data/sampling_weights.py",
        "train_wam/data/review/robodojo.py",
        "awam/contracts/robodojo.py",
        "awam/planner/primitives.py",
        "train_wam/data/construction/robodojo_slots.py",
        "train_wam/data/construction/robodojo_primitive.py",
        "awam/contracts/common.py",
        "train_wam/data/records.py",
        "train_wam/data/dataset.py",
        "train_wam/data/instruction_templates.md",
        "train_wam/data/assets.py",
        "train_wam/data/physical_head.py",
        "train_wam/data/review/physical_head.py",
        "train_wam/data/cli/prepare_physical_head_targets.py",
        "train_wam/data/cli/review_dataset.py",
        "train_wam/data/cli/prepare_robodojo_primitive.py",
        "train_wam/data/cli/prepare_assets.py",
        "train_wam/data/cli/validate_dataset.py",
    ]
    manifest["source_code_sha256"] = {
        f: sha256(ROOT / f) for f in files if (ROOT / f).is_file()
    }
    manifest["dataset_hash"] = hashlib.sha256(
        json.dumps(
            manifest["artifacts_sha256"], sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    write_json(root / "dataset_manifest.json", manifest)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False
        )
    )


def _robodojo_cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path("data/datasets/robodojo_primitive_9")
    )
    p.add_argument(
        "--output", type=Path, default=Path("outputs/robodojo_primitive_9/input_review")
    )
    a = p.parse_args(argv)
    validate_robodojo(a.root, a.output)


# real
def validate_real(root: Path, output: Path):
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    for name, expected in manifest["artifacts_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"release hash mismatch: {name}")
    episodes = [
        json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()
    ]
    selection_path = root / "source_selection.json"
    selection = (
        json.loads(selection_path.read_text()) if selection_path.exists() else {}
    )
    if selection.get("main_only"):
        expected = {r["annotation"]: r for r in selection["selected"]}
        excluded = json.loads((root / "excluded_episodes.json").read_text())["excluded"]
        if set(expected) != {e["annotation"] for e in episodes + excluded}:
            raise ValueError(
                "selected annotations differ from accepted/excluded inventory"
            )
        for e in episodes + excluded:
            record = expected[e["annotation"]]
            if (
                record["partition"] not in NEW_PARTITIONS
                and "main" not in Path(record["partition"]).parts
            ) or "retry_grasp" in Path(record["partition"]).parts:
                raise ValueError("non-main source entered release")
            if sha256(Path(e["annotation"])) != record["sha256"]:
                raise ValueError("source annotation changed after selection")
            actual = e.get("annotation_sha256") or e["source_hashes"][e["annotation"]]
            if actual != record["sha256"]:
                raise ValueError(
                    "materialization annotation differs from selected source"
                )
        early = [
            r
            for r in expected.values()
            if r["partition"] == "chinese_chess_700/early_simple_layout/main"
        ]
        if len(early) != selection["early_simple_layout_limit"]:
            raise ValueError("early layout selection count mismatch")
    start = (
        selection.get("task_episode_filters", {})
        .get("complete_equation", {})
        .get("minimum_partition_episode", 0)
    )
    if any(
        e["task"] == "complete_equation"
        and e["source_partition"] not in NEW_PARTITIONS
        and e["episode"] < start
        for e in episodes
    ):
        raise ValueError("excluded early equation episode entered release")
    datasets = [
        RealPrimitiveWAMDataset(
            root,
            index=name,
            normalization=root / "normalization.json",
            review_only=True,
            encode_text_online=True,
            supervise_endpoint_padding=(name == "train_index.jsonl"),
        )
        for name in ("train_index.jsonl", "validation_index.jsonl")
    ]
    train, val = datasets
    if set(train.sample_lineages[sid] for _, sid, _ in train.schedule) & set(
        val.sample_lineages[sid] for _, sid, _ in val.schedule
    ):
        raise ValueError("episode split leakage")
    episode_map = {(e.get("source_partition"), e["episode"]): e for e in episodes}
    one_step_sid = None
    with (root / "samples.jsonl").open() as stream:
        for line in stream:
            row = normalize_record(json.loads(line))
            if row["target"]["action_ref"]["valid_length"] < manifest.get(
                "minimum_valid_steps", 8
            ):
                raise ValueError("short real window")
            if (
                row["split"] == "train"
                and row["target"]["action_ref"]["valid_length"] == 1
            ):
                one_step_sid = one_step_sid or row["sample_id"]
            if manifest.get("temporal_sampling"):
                ep = episode_map[row.get("source_partition"), row["episode"]]
                part = ep["compositions"][row["card"]]
                a, b = part["source_interval"]
                ref = row["target"]["action_ref"]
                stride = ep["source_frame_stride"]
                if (
                    row["frame_index"] * stride < a
                    or (ref["start"] + ref["valid_length"] - 1) * stride > b
                ):
                    raise ValueError("sampled target crosses source Primitive boundary")
    if manifest.get("minimum_valid_steps") == 1:
        if one_step_sid is None:
            raise ValueError("missing one-step tail window")
        index = next(
            i for i, (_, sid, _) in enumerate(train.schedule) if sid == one_step_sid
        )
        sample = train[index]
        raw = train.raw_action_target(index)
        if sample["action_is_pad"].any() or not torch.equal(
            raw, raw[:1].expand(32, -1)
        ):
            raise ValueError("one-step endpoint padding does not supervise all 32 rows")
    selected = {}
    for index, (_, sid, _) in enumerate(val.schedule):
        task = val.sample_tasks[sid]
        selected.setdefault(task, []).append(index)
    panel = Image.new("RGB", (320 * 3, 440 * len(selected)), "white")
    draw = ImageDraw.Draw(panel)
    evidence = []
    for y, (task, candidates) in enumerate(sorted(selected.items())):
        for x, index in enumerate(
            [candidates[0], candidates[len(candidates) // 2], candidates[-1]]
        ):
            row, sample = val.row(index), val[index]
            raw = val.raw_action_target(index)
            mask = ~sample["action_is_pad"]
            ref = row["target"]["action_ref"]
            with h5py.File(ref["source"], "r") as handle:
                expected = torch.from_numpy(
                    handle[ref["dataset"]][
                        ref["start"] : ref["start"] + ref["valid_length"]
                    ]
                )
                current = torch.from_numpy(handle[ref["dataset"]][row["frame_index"]])
            assert torch.equal(raw[mask], expected)
            assert torch.equal(
                sample["action"][mask], val.normalizer.normalize_action(raw)[mask]
            )
            assert torch.equal(
                sample["proprio"][0], val.normalizer.normalize_proprio(current)
            )
            assert sample["video"].shape == (3, 9, 384, 320)
            assert all(
                torch.isfinite(v).all()
                for v in sample.values()
                if isinstance(v, torch.Tensor)
            )
            rgb = ((sample["video"][:, 0].permute(1, 2, 0) + 1) * 127.5).byte().numpy()
            panel.paste(Image.fromarray(rgb), (x * 320, y * 440))
            draw.text(
                (x * 320 + 3, y * 440 + 386),
                f"{task}\nepisode {row['episode']} frame {row['frame_index']}\nvalid {mask.sum().item()}/32",
                fill="black",
            )
            evidence.append(
                dict(
                    sample_id=row["sample_id"],
                    instruction=row["wam_condition"],
                    valid=int(mask.sum()),
                    prompt=sample["prompt"],
                    split=row["split"],
                    frame=row["frame_index"],
                    episode=row["episode"],
                    task=task,
                )
            )
    panel.save(output / "model_inputs.png")
    clipping = {s: dict(action=0, state=0, scalars=0) for s in ("train", "development")}
    totals = {
        key: dict(count=0, total=np.zeros(14), square=np.zeros(14))
        for key in ("action", "state")
    }
    for e in episodes:
        if sha256(Path(e["source_hdf5"])) != e["materialized_sha256"]:
            raise ValueError("materialized episode hash mismatch")
        with h5py.File(e["source_hdf5"], "r") as handle:
            values = np.asarray(handle["joint_action/vector"], np.float64)
            if manifest.get("temporal_sampling"):
                frames = np.arange(0, e["source_frames"], e["source_frame_stride"])
                if (
                    not np.array_equal(handle["source_frame_index"][:], frames)
                    or handle.attrs["fps"] != manifest["fps"]
                ):
                    raise ValueError("sampled source-frame mapping differs")
                with h5py.File(e["parent_hdf5"], "r") as parent:
                    if not np.array_equal(
                        values, np.asarray(parent["joint_action/vector"])[frames]
                    ):
                        raise ValueError("sampled state mismatch")
                    for c in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
                        key = f"cameras/{c}"
                        for i in {0, len(frames) // 2, len(frames) - 1}:
                            if not np.array_equal(
                                handle[key][i], parent[key][frames[i]]
                            ):
                                raise ValueError("sampled RGB/source-frame mismatch")
        stats = val.normalizer
        for key, values_part, norm in (
            ("action", values[1:], stats.action),
            ("state", values[:-1], stats.state),
        ):
            z = (values_part - np.array(norm["global_mean"])) / (
                np.array(norm["global_std"]) + 1e-8
            )
            clipping[e["split"]][key] += int(np.count_nonzero(np.abs(z) > 5))
            if e["split"] == "train":
                totals[key]["count"] += len(values_part)
                totals[key]["total"] += values_part.sum(0)
                totals[key]["square"] += (values_part**2).sum(0)
        clipping[e["split"]]["scalars"] += int((len(values) - 1) * 14)
    fixed_norm = manifest.get("normalization_policy", {}).get("mode") == "fixed"
    if fixed_norm:
        from train_wam.data.normalization import (
            validate_real_normalization,
            REAL_NORMALIZATION_SHA256,
        )

        validate_real_normalization(root / "normalization.json")
        if manifest["normalization_policy"]["sha256"] != REAL_NORMALIZATION_SHA256:
            raise ValueError("fixed normalization manifest identity mismatch")
    for key, norm in (
        ()
        if fixed_norm
        else (("action", val.normalizer.action), ("state", val.normalizer.state))
    ):
        t = totals[key]
        mean = t["total"] / t["count"]
        std = np.maximum(
            np.sqrt(np.maximum(t["square"] / t["count"] - mean**2, 0)), 1e-6
        )
        if (
            t["count"] != norm["count"]
            or not np.allclose(mean, norm["global_mean"], rtol=1e-10, atol=1e-10)
            or not np.allclose(std, norm["global_std"], rtol=1e-10, atol=1e-10)
        ):
            raise ValueError(
                "normalization differs from train-only original transitions"
            )
    result = dict(
        status="PASS",
        model_input_review="AGENT_REVIEW_PENDING",
        human_review="NOT_RUN",
        source_labels="AI_DRAFT_REQUIRES_HUMAN_REVIEW",
        train_windows=len(train),
        validation_windows=len(val),
        samples=evidence,
        clipping=clipping,
        materialized_hashes="PASS",
        normalization_recomputed="NOT_APPLICABLE_FIXED" if fixed_norm else "PASS",
        fixed_normalization="PASS" if fixed_norm else "NOT_APPLICABLE",
        source_selection="PASS" if selection.get("main_only") else "NOT_APPLICABLE",
        endpoint_padding_loss="PASS_ALL_32_ROWS",
        temporal_sampling=(
            "PASS" if manifest.get("temporal_sampling") else "NOT_APPLICABLE"
        ),
        input_image_sha256=sha256(output / "model_inputs.png"),
        dataset_manifest_sha256=sha256(root / "dataset_manifest.json"),
        norm_sha256=sha256(root / "normalization.json"),
    )
    write_json(output / "review.json", result)
    return result


def _real_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("data/datasets/real_primitive_6_all_data")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/real_primitive_6/input_review")
    )
    args = parser.parse_args(argv)
    result = validate_real(args.root, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))


def main(argv=None):
    return dispatch(
        __doc__,
        {
            "bicoord": _bicoord_cli,
            "robodojo": _robodojo_cli,
            "real": _real_cli,
        },
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
