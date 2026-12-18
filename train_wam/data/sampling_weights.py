"""Source-bound dataset sampling weights."""

from __future__ import annotations
import hashlib
import json
import numpy as np
import torch
from collections import Counter, defaultdict
from pathlib import Path
from awam.contracts.common import file_sha256

KEY_PRIMITIVES = {
    "match_blocks_with_signs": {"Grasp", "Align", "Handover", "Place"},
    "handover_block_with_bowls": {"Grasp", "Pour", "Place"},
    "divide_block_tower": {"Grasp", "Place"},
    "extract_bottom_block_to_top": {"Grasp", "Place"},
    "exchange_pots": {"Grasp", "Place"},
    "cook": {"Grasp", "Place", "Shake", "Pour"},
    "put_objects_cabinet": {"Grasp", "Pull", "Push", "Place"},
}


SPECIAL_PRIMITIVES = {"Handover", "Pour", "Shake", "Pull", "Push"}


def operation_factor(row):
    """Use declared operations/boundaries, never inferred physical success."""
    task = row["task"]
    step = row["model_visible"]["step"]
    primitives = {
        lane["primitive"] for side in ("left", "right") if (lane := step.get(side))
    }
    if task not in KEY_PRIMITIVES:
        return 1.0, False, tuple(sorted(primitives))
    key = primitives & KEY_PRIMITIVES[task]
    factor = 3.0 if key & SPECIAL_PRIMITIVES else (2.0 if key else 1.0)
    instruction = row.get("wam_condition", "").lower()
    if (
        (task == "divide_block_tower" and "Place" in key and "on top" in instruction)
        or (task == "extract_bottom_block_to_top" and "bottom block" in instruction)
        or (
            task == "exchange_pots"
            and "Place" in key
            and "initial place" in instruction
        )
    ):
        factor = max(factor, 3.0)
    start, end = row["composition_interval"]
    frame = row["frame_index"]
    boundary = frame - start < 8 or end - frame <= 8
    if boundary:
        factor *= 1.5
    return factor, boundary, tuple(sorted(primitives))


def build_bicoord_sampling(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "sampling_weights.pt"
    if destination.exists():
        raise FileExistsError(destination)
    features, factors, counts, totals = [], [], Counter(), Counter()
    digest = hashlib.sha256()
    samples = root / "training_all_frames.jsonl"
    index = root / "training_all_frames_index.jsonl"
    from itertools import zip_longest

    with samples.open() as sample_stream, index.open() as index_stream:
        for sample_line, index_line in zip_longest(sample_stream, index_stream):
            if sample_line is None or index_line is None:
                raise ValueError("sample/index lengths differ")
            row, entry = json.loads(sample_line), json.loads(index_line)
            if row["split"] != "train" or row["sample_id"] != entry["sample_id"]:
                raise ValueError("weights require exact train-only index order")
            factor, boundary, primitives = operation_factor(row)
            task = row["task"]
            features.append((task, boundary, primitives))
            factors.append(factor)
            counts[task] += 1
            totals[task] += factor
            digest.update((row["sample_id"] + "\n").encode())
    if set(KEY_PRIMITIVES) - set(counts):
        raise ValueError("requested task absent from train split")
    # Task mass is exactly doubled; operation emphasis only redistributes it
    # inside the same task, avoiding accidental unequal task-level boosts.
    weights = np.asarray(
        [
            factor
            / (totals[task] / counts[task])
            * (2.0 if task in KEY_PRIMITIVES else 1.0)
            for factor, (task, _, _) in zip(factors, features)
        ],
        dtype=np.float64,
    )
    weights /= weights.mean()
    payload = {
        "weights": torch.from_numpy(weights),
        "sample_ids_sha256": digest.hexdigest(),
        "train_index_sha256": file_sha256(index),
        "samples_sha256": file_sha256(samples),
    }
    torch.save(payload, destination)
    mass, primitive_mass, primitive_before = Counter(), Counter(), Counter()
    for (task, _, primitives), weight in zip(features, weights):
        mass[task] += float(weight)
        for primitive in primitives:
            primitive_mass[f"{task}/{primitive}"] += float(weight)
            primitive_before[f"{task}/{primitive}"] += 1
    boundary = np.asarray([f[1] for f in features])
    draw = torch.multinomial(
        payload["weights"],
        len(features),
        replacement=True,
        generator=torch.Generator().manual_seed(42),
    ).numpy()
    observed = Counter(features[i][0] for i in draw)
    report = {
        "status": "PASS",
        "samples": len(features),
        "weights_sha256": file_sha256(destination),
        "sample_ids_sha256": digest.hexdigest(),
        "train_index_sha256": payload["train_index_sha256"],
        "samples_sha256": payload["samples_sha256"],
        "task_factor": 2.0,
        "key_primitives": {k: sorted(v) for k, v in KEY_PRIMITIVES.items()},
        "policy": "N weighted replacement draws per epoch; target task mass x2; within-task key operations x2; handover/pour/shake/pull/push and annotated stacking/bottom-block/final-pot-placement x3; first/final8 composition frames x1.5; within-task normalization",
        "boundary_claim": "annotation composition boundary, not physical completion",
        "per_task": {
            t: {
                "windows": n,
                "before_share": n / len(features),
                "expected_share": mass[t] / weights.sum(),
                "dry_draw_share": observed[t] / len(features),
            }
            for t, n in sorted(counts.items())
        },
        "per_task_primitive": {
            k: {"before_mass": n, "expected_mass": primitive_mass[k]}
            for k, n in sorted(primitive_before.items())
        },
        "target_boundary_share_before": float(boundary.mean()),
        "target_boundary_share_expected": float(
            weights[boundary].sum() / weights.sum()
        ),
        "validation_unchanged": True,
        "split": "train",
    }
    (output / "sampling_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"status": "PASS", "samples": len(features), "per_task": report["per_task"]}
        )
    )


def sampling_features(row, composition):
    """Separate the joint instruction boundary from original lane completion."""
    active = [
        v
        for v in composition["original_lanes"].values()
        if v["primitive"] not in {"inactive", "Reset", "Observe"}
    ]
    if not active:
        raise ValueError("sample has no active original Primitive")
    end = row["frame_index"] + row["target"]["action_ref"]["valid_length"]
    endpoint = any(row["frame_index"] < v["end_frame"] <= end for v in active)
    instruction_end = row["frame_index"] < composition["interval"][1] <= end
    return tuple(sorted({v["primitive"] for v in active})), instruction_end, endpoint


def boundary_factor(instruction_end, primitive_end):
    # Every joint instruction ending matters. True lane completion adds emphasis.
    return (3.0 if instruction_end else 1.0) * (1.5 if primitive_end else 1.0)


def build_robodojo_sampling(root, evaluation, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "sampling_weights.pt"
    if path.exists():
        raise ValueError("refuse overwriting frozen sampling weights")
    compositions = {}
    for line in (root / "compositions.jsonl").open():
        r = json.loads(line)
        if r["split"] == "train" and r["status"] == "INCLUDED":
            compositions[r["task"], r["episode"], r["card"]] = r
    features = {}
    primitive_counts = Counter()
    for line in (root / "samples.jsonl").open():
        r = json.loads(line)
        if r["split"] != "train":
            continue
        primitives, instruction_end, endpoint = sampling_features(
            r, compositions[r["task"], r["episode"], r["card"]]
        )
        features[r["sample_id"]] = (r["task"], primitives, instruction_end, endpoint)
        for p in primitives:
            primitive_counts[p] += 1 / len(primitives)
    metrics = json.loads(Path(evaluation).read_text())
    tasks = metrics.get("evaluation", metrics)["per_task"]
    median_error = float(np.median([r["action_l2"] for r in tasks.values()]))
    task_factors = {
        t: float(np.clip(np.sqrt(r["action_l2"] / median_error), 1.0, 1.5))
        for t, r in tasks.items()
    }
    median_count = float(np.median(list(primitive_counts.values())))
    primitive_factors = {
        p: float(np.clip(np.sqrt(median_count / n), 0.5, 2.0))
        for p, n in primitive_counts.items()
    }
    rows = [json.loads(line) for line in (root / "train_index.jsonl").open()]
    selected = [features[r["sample_id"]] for r in rows]
    # Cap combined emphasis, then reserve 25% of probability for uniform draws.
    raw = np.array(
        [
            min(
                4.0,
                task_factors[t]
                * np.mean([primitive_factors[p] for p in ps])
                * boundary_factor(instruction_end, endpoint),
            )
            for t, ps, instruction_end, endpoint in selected
        ]
    )
    weights = 0.25 + 0.75 * raw / raw.mean()
    digest = hashlib.sha256()
    for r in rows:
        digest.update((r["sample_id"] + "\n").encode())

    def file_sha256(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    payload = {
        "weights": torch.from_numpy(weights),
        "sample_ids_sha256": digest.hexdigest(),
        "train_index_sha256": file_sha256(root / "train_index.jsonl"),
        "samples_sha256": file_sha256(root / "samples.jsonl"),
    }
    torch.save(payload, path)
    instruction_end = np.array([r[2] for r in selected])
    endpoint = np.array([r[3] for r in selected])
    instruction_only = instruction_end & ~endpoint

    def shares(values):
        task, primitive = Counter(), Counter()
        for (t, ps, _, _), w in zip(selected, values):
            task[t] += float(w)
            for p in ps:
                primitive[p] += float(w) / len(ps)
        return {
            "task": {t: n / values.sum() for t, n in task.items()},
            "primitive": {p: n / values.sum() for p, n in primitive.items()},
        }

    report = {
        "status": "PASS",
        "samples": len(rows),
        "weights_sha256": file_sha256(path),
        "sample_ids_sha256": digest.hexdigest(),
        "train_index_sha256": payload["train_index_sha256"],
        "task_metric_source": str(evaluation),
        "task_metric_source_sha256": file_sha256(evaluation),
        "policy": "fixed with-replacement weights; task error sqrt capped1.5; inverse-sqrt Primitive count capped[0.5,2]; joint instruction boundary boost3; original active Primitive end extra1.5; combined raw cap4; uniform probability mixture25%",
        "instruction_boundary_definition": "target action window reaches current composition/instruction interval end, including other-arm switches",
        "endpoint_definition": "target action window reaches at least one active original Primitive end; independent of joint instruction boundary; completion labels unchanged",
        "instruction_end_share_before": float(instruction_end.mean()),
        "instruction_end_share_expected": float(
            weights[instruction_end].sum() / weights.sum()
        ),
        "instruction_only_end_share_before": float(instruction_only.mean()),
        "instruction_only_end_share_expected": float(
            weights[instruction_only].sum() / weights.sum()
        ),
        "endpoint_share_before": float(endpoint.mean()),
        "endpoint_share_expected": float(weights[endpoint].sum() / weights.sum()),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "task_factors": task_factors,
        "primitive_counts": dict(primitive_counts),
        "primitive_factors": primitive_factors,
        "before": shares(np.ones(len(rows))),
        "expected": shares(weights),
        "validation_unchanged": True,
        "claim": "sampling distribution only; not effectiveness evidence",
    }
    # A deterministic dry draw verifies the actual sampler distribution.
    g = torch.Generator().manual_seed(47)  # next epoch: seed42 + epoch5
    draw = torch.multinomial(
        payload["weights"], len(rows), replacement=True, generator=g
    ).numpy()
    report["dry_draw_endpoint_share"] = float(endpoint[draw].mean())
    report["dry_draw_unique_samples"] = len(np.unique(draw))
    (output / "sampling_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "status",
                    "samples",
                    "endpoint_share_before",
                    "endpoint_share_expected",
                    "dry_draw_endpoint_share",
                    "weight_min",
                    "weight_max",
                ]
            },
            indent=2,
        )
    )


def balance_weights(groups, cap=2.0):
    counts = Counter(groups)
    median = float(np.median(list(counts.values())))
    factors = {
        k: float(np.clip(np.sqrt(median / n), 0.5, cap)) for k, n in counts.items()
    }
    return counts, factors


def keep_interval(row, primitives, stride):
    """Thin only pure Grasp/Place interiors; retain boundary context and rare peers."""
    if stride == 1 or not set(primitives) <= {"Grasp", "Place"}:
        return True
    start, end = row["composition_interval"]
    frame = row["frame_index"]
    return frame - start < 4 or end - frame <= 16 or (frame - start) % stride == 0


def build_primitive_balance(
    root, evaluation_dir, output, gp_stride=1, uniform_mixture=0.5, factor_cap=2.0
):
    if gp_stride < 1 or not 0 <= uniform_mixture <= 1 or factor_cap < 1:
        raise ValueError("invalid stride, mixture or factor cap")
    root, evaluation_dir, output = map(Path, (root, evaluation_dir, output))
    output.mkdir(parents=True, exist_ok=False)
    compositions = {}
    for line in (root / "compositions.jsonl").open():
        r = json.loads(line)
        if r["status"] != "INCLUDED":
            continue
        lanes = r["original_lanes"]
        combo = "|".join(
            f'{arm}:{v["primitive"]}'
            for arm, v in sorted(lanes.items())
            if v["primitive"] not in {"inactive", "Reset", "Observe"}
        )
        primitives = tuple(
            sorted(
                {
                    v["primitive"]
                    for v in lanes.values()
                    if v["primitive"] not in {"inactive", "Reset", "Observe"}
                }
            )
        )
        compositions[r["task"], r["episode"], r["card"]] = (
            r["task"],
            primitives,
            combo,
        )
    latest = sorted(evaluation_dir.glob("task_metrics_step_*.json"))[-1]
    step = latest.stem.rsplit("_", 1)[1]
    errors = {}
    for p in evaluation_dir.glob(f"task_samples_step_{step}_rank_*.jsonl"):
        for line in p.open():
            r = json.loads(line)
            errors[r["sample_id"]] = r["action_l2"]
    features, eligibility, eval_groups = {}, {}, defaultdict(list)
    for line in (root / "samples.jsonl").open():
        r = json.loads(line)
        f = compositions[r["task"], r["episode"], r["card"]]
        if r["split"] == "train":
            features[r["sample_id"]] = f
            eligibility[r["sample_id"]] = keep_interval(r, f[1], gp_stride)
        if r["sample_id"] in errors:
            for category, keys in [
                ("task", [f[0]]),
                ("primitive", f[1]),
                ("combination", [f[2]]),
            ]:
                for key in keys:
                    eval_groups[category, key].append(errors[r["sample_id"]])
    selected = []
    eligible = []
    digest = hashlib.sha256()
    for line in (root / "train_index.jsonl").open():
        sid = json.loads(line)["sample_id"]
        digest.update((sid + "\n").encode())
        selected.append(features[sid])
        eligible.append(eligibility[sid])
    eligible = np.asarray(eligible, dtype=bool)
    pc = Counter(p for (_, ps, _), keep in zip(selected, eligible) if keep for p in ps)
    median = float(np.median(list(pc.values())))
    pf = {
        p: float(np.clip(np.sqrt(median / n), 0.5, factor_cap)) for p, n in pc.items()
    }
    cc, cf = balance_weights(
        [f[2] for f, keep in zip(selected, eligible) if keep], factor_cap
    )
    raw = np.array(
        [
            np.clip(np.sqrt(np.mean([pf[p] for p in ps]) * cf[c]), 0.5, factor_cap)
            for _, ps, c in selected
        ]
    )
    weights = np.zeros(len(selected), dtype=np.float64)
    weights[eligible] = (
        uniform_mixture + (1 - uniform_mixture) * raw[eligible] / raw[eligible].mean()
    )
    weights *= len(weights) / weights.sum()

    def file_sha256(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    path = output / "sampling_weights.pt"
    torch.save(
        {
            "weights": torch.from_numpy(weights),
            "sample_ids_sha256": digest.hexdigest(),
            "train_index_sha256": file_sha256(root / "train_index.jsonl"),
            "samples_sha256": file_sha256(root / "samples.jsonl"),
        },
        path,
    )
    report = {
        "policy": "inverse sqrt eligible counts; geometric mean Primitive/arm factors; uniform mixture over eligible pool; pure Grasp/Place interior stride; no loss/boundary boost",
        "gp_stride": gp_stride,
        "uniform_mixture": uniform_mixture,
        "factor_cap": factor_cap,
        "eligible_windows": int(eligible.sum()),
        "samples": len(selected),
        "weights_sha256": file_sha256(path),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "evaluation_source": str(latest),
        "validation_unchanged": True,
        "groups": {},
    }
    for category in ["task", "primitive", "combination"]:
        before, after = Counter(), Counter()
        for (task, ps, c), w in zip(selected, weights):
            keys = (
                [task] if category == "task" else ps if category == "primitive" else [c]
            )
            for k in keys:
                before[k] += 1
                after[k] += float(w)
        report["groups"][category] = {
            k: {
                "train_count": n,
                "uniform_share": n / sum(before.values()),
                "weighted_share": after[k] / sum(after.values()),
                "expected_draws_per_epoch": after[k] / weights.sum() * len(selected),
                "validation_windows": len(eval_groups[category, k]),
                "validation_mean_window_mse": (
                    float(np.mean(eval_groups[category, k]))
                    if eval_groups[category, k]
                    else None
                ),
            }
            for k, n in before.items()
        }
    (output / "sampling_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "groups"}, indent=2))
