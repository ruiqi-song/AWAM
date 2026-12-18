"""Build the runtime condition catalog from the frozen PrimitiveWAM release."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

from awam.contracts.common import canonical_hash, file_sha256
from train_wam.data.artifacts import write_json

V10_JOINT_RENDERER_CONTRACT = "primitivewam-v10-joint-reviewed-exact-current-step/v1"
V10_SOURCE_RENDERER_CONTRACTS = {
    "primitivewam-v9-reviewed-exact-current-step/v1",
    "primitivewam-v10-reviewed-exact-current-step/v1",
}
V9_DATASET_SCHEMA = "primitivewam-v9-bicoord-release/v1"
V9_RENDERER_CONTRACT = "primitivewam-v9-reviewed-exact-current-step/v1"

V11_DATASET_SCHEMA = "primitivewam-v11-bicoord-unambiguous-candidate/v4"
V11_RENDERER_CONTRACT = "primitivewam-v11-control-goal-ontology/v3"
V12_DATASET_SCHEMA = "primitivewam-v12-revised-annotation-candidate/v1"
V13_DATASET_SCHEMA = "primitivewam-v13-corrected-bicoord-release/v1"
V12_RENDERER_CONTRACT = "primitivewam-v12-control-goal-ontology/v1"


def _is_released_instruction(row, *, joint_v10=False, exact_v9=False, refinement=False, revision=False):
    contract = str(row.get("instruction_renderer_contract") or "")
    if revision:
        return contract in {V11_RENDERER_CONTRACT, V12_RENDERER_CONTRACT}
    if joint_v10:
        return contract in V10_SOURCE_RENDERER_CONTRACTS
    if exact_v9:
        return contract == V9_RENDERER_CONTRACT
    return refinement and contract == V11_RENDERER_CONTRACT


def model_step(step):
    """Project reviewed annotation arguments into the condition-native catalog."""
    from awam.contracts.conditions import language_arguments, expression
    from awam.contracts.conditions import PRIMITIVE_ARGUMENTS
    result = {}
    for arm in ("left", "right"):
        lane = step.get(arm)
        if not lane:
            result[arm] = None
            continue
        arguments = lane.get("arguments") or language_arguments(lane, arm)
        allowed = {*PRIMITIVE_ARGUMENTS[lane["primitive"]], "tool", "effect_description"}
        result[arm] = {"primitive": lane["primitive"], "arguments": {
            key: expression(value) for key, value in arguments.items()
            if key in allowed and expression(value) is not None}}
    return result

SCHEMA = "primitivewam-released-condition-catalog-v1"


def _json_array_items(path: Path, key: str):
    """Stream one top-level JSON array without materializing a multi-GB review file."""
    decoder, buffer, position, started = json.JSONDecoder(), "", 0, False
    marker = json.dumps(key)
    with path.open() as stream:
        while True:
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk and position >= len(buffer):
                break
            buffer = buffer[position:] + chunk
            position = 0
            if not started:
                index = buffer.find(marker)
                if index < 0:
                    if chunk:
                        buffer = buffer[-len(marker):]
                        continue
                    raise ValueError(f"{key!r} array missing from {path}")
                array_start = buffer.find("[", index + len(marker))
                if array_start < 0:
                    if chunk:
                        buffer = buffer[index:]
                        continue
                    raise ValueError(f"{key!r} array missing from {path}")
                position = array_start + 1
                started = True
            while True:
                while position < len(buffer) and buffer[position] in " \r\n\t,":
                    position += 1
                if position >= len(buffer):
                    break
                if buffer[position] == "]":
                    return
                try:
                    value, position = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    break
                yield value
            if not chunk:
                raise ValueError(f"truncated {key!r} array in {path}")


def build(dataset: Path, output: Path, *, reviewed_overrides: tuple[Path, ...] = ()) -> dict:
    dataset, output = dataset.resolve(), output.resolve()
    manifest_path = dataset / "dataset_manifest.json"
    samples_path = dataset / "samples.jsonl"
    review_path = dataset / "review_records.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "PASS" or not manifest.get("training_authorized"):
        raise ValueError("PrimitiveWAM dataset is not a PASS release")
    renderer_contract = str(manifest.get("instruction_renderer", {}).get("contract") or "")
    joint_v10 = manifest.get("schema") == "primitivewam-v10-joint-release/v1"
    exact_v9 = manifest.get("schema") == V9_DATASET_SCHEMA
    refinement = manifest.get("schema") == V11_DATASET_SCHEMA
    revision = manifest.get("schema") in {V12_DATASET_SCHEMA, V13_DATASET_SCHEMA}
    if revision:
        renderer_contract = V12_RENDERER_CONTRACT
    elif joint_v10:
        renderer_contract = V10_JOINT_RENDERER_CONTRACT
    elif exact_v9:
        renderer_contract = V9_RENDERER_CONTRACT
    elif refinement:
        renderer_contract = str(manifest.get("instruction_renderer", {}).get("contract") or V11_RENDERER_CONTRACT)
    else:
        raise ValueError("unsupported condition-native dataset schema")
    expected_samples_hash = (manifest.get("artifacts_sha256", {}).get("samples.jsonl") or
                             manifest.get("dataset_hash"))
    if expected_samples_hash != file_sha256(samples_path):
        raise ValueError("PrimitiveWAM samples.jsonl hash drift")

    unique: dict[str, dict[str, dict]] = defaultdict(dict)
    counts = Counter()
    lineage_splits: dict[str, set[str]] = defaultdict(set)
    with samples_path.open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not _is_released_instruction(
                    row, joint_v10=joint_v10, exact_v9=exact_v9, refinement=refinement, revision=revision):
                continue
            task, condition, step = row["task"], row["wam_condition"], row["step"]
            lineage_splits[str(row.get("global_lineage_id"))].add(str(row.get("split")))
            if (joint_v10 and row.get("instruction_renderer_contract") not in
                    V10_SOURCE_RENDERER_CONTRACTS):
                raise ValueError(f"renderer provenance mismatch at samples line {number}")
            if (not joint_v10 and not refinement and not revision and
                    row.get("instruction_renderer_contract") != renderer_contract):
                raise ValueError(f"renderer provenance mismatch at samples line {number}")
            if row.get("model_visible", {}).get("step") != step:
                raise ValueError(f"model-visible step drift at samples line {number}")
            key = canonical_hash({"step": step, "condition": condition})
            item = unique[task].setdefault(key, {
                "condition": condition, "step": step, "lineages": set(),
                "splits": Counter(), "sample_count": 0, "occurrences": set(),
            })
            item["lineages"].add(row["global_lineage_id"])
            item["splits"][row["split"]] += 1
            item["sample_count"] += 1
            item["occurrences"].add((row["global_lineage_id"],
                                     *row["composition_interval"]))
            counts[task] += 1

    override_provenance = []
    for override_path in reviewed_overrides:
        override_path = Path(override_path).resolve()
        override = json.loads(override_path.read_text())
        task = str(override.get("task") or "")
        lineage = ":".join(map(str, override.get("identity") or ()))
        if not task or lineage_splits.get(lineage) != {"train"}:
            raise ValueError(f"reviewed condition override lacks exclusive train lineage: {override_path}")
        # Remove the superseded annotation for this exact lineage while
        # preserving conditions independently supported by other lineages.
        for key, item in list(unique[task].items()):
            item["lineages"].discard(lineage)
            item["occurrences"] = {value for value in item["occurrences"] if value[0] != lineage}
            if not item["lineages"]:
                del unique[task][key]
        for card in override.get("cards", ()):
            if card.get("instruction_issues") or card.get("contract_issues"):
                raise ValueError(f"reviewed condition override is incomplete: {override_path}")
            condition = str(card.get("executable_condition") or "")
            step = model_step(card.get("step") or {})
            if not condition:
                raise ValueError(f"reviewed condition override has no condition: {override_path}")
            key = canonical_hash({"step": step, "condition": condition})
            item = unique[task].setdefault(key, {
                "condition": condition, "step": step, "lineages": set(),
                "splits": Counter(), "sample_count": 0, "occurrences": set(),
            })
            item["lineages"].add(lineage)
            item["splits"]["train"] += 0
            item["occurrences"].add((lineage, *card["interval"]))
        override_provenance.append({"task": task, "lineage": lineage,
                                    "path": str(override_path),
                                    "sha256": file_sha256(override_path)})

    tasks = {}
    for task, entries in sorted(unique.items()):
        tasks[task] = []
        for key, item in sorted(entries.items()):
            tasks[task].append({
                "entry_id": key, "condition": item["condition"], "step": item["step"],
                "lineages": sorted(item["lineages"]), "splits": dict(item["splits"]),
                "sample_count": item["sample_count"],
                "occurrences": [list(value) for value in sorted(item["occurrences"])],
            })
    skill_references: dict[str, dict[str, dict]] = defaultdict(dict)
    review_episodes = (_json_array_items(review_path, "episodes")
                       if review_path.is_file() else ())
    for episode in review_episodes:
        task = episode.get("task")
        if task not in tasks:
            continue
        lineage = f"{episode.get('benchmark')}:{task}:{episode.get('variant')}:{episode.get('episode')}"
        for card in episode.get("cards", ()):
            instruction = card.get("skill_instruction")
            skill_id = (card.get("step", {}).get("skill_id") or
                        card.get("skill_instance", {}).get("skill_id"))
            if not instruction or not skill_id:
                continue
            key = canonical_hash({"lineage": lineage, "skill_id": skill_id,
                                  "instruction": instruction})
            item = skill_references[task].setdefault(key, {
                "skill_id": skill_id, "skill_name": card.get("skill_name"),
                "instruction": instruction, "lineage": lineage, "intervals": [],
            })
            interval = list(card["interval"])
            if interval not in item["intervals"]:
                item["intervals"].append(interval)
    for row in override_provenance:
        task, lineage = row["task"], row["lineage"]
        skill_references[task] = {
            key: value for key, value in skill_references[task].items()
            if value.get("lineage") != lineage
        }
        override = json.loads(Path(row["path"]).read_text())
        for card in override["cards"]:
            instruction = card.get("skill_instruction")
            skill_id = (card.get("step", {}).get("skill_id") or
                        card.get("skill_instance", {}).get("skill_id"))
            if not instruction or not skill_id:
                continue
            key = canonical_hash({"lineage": lineage, "skill_id": skill_id,
                                  "instruction": instruction})
            item = skill_references[task].setdefault(key, {
                "skill_id": skill_id, "skill_name": card.get("skill_name"),
                "instruction": instruction, "lineage": lineage, "intervals": [],
            })
            if list(card["interval"]) not in item["intervals"]:
                item["intervals"].append(list(card["interval"]))
    payload = {
        "schema": SCHEMA, "status": "PASS",
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": file_sha256(manifest_path),
        "source_samples": str(samples_path), "source_samples_sha256": expected_samples_hash,
        "dataset_hash": manifest["dataset_hash"], "renderer_contract": renderer_contract,
        "tasks": tasks,
        "skill_references": {task: list(rows.values())
                             for task, rows in sorted(skill_references.items())},
        "reviewed_timeline_overrides": override_provenance,
        "counts": {"tasks": len(tasks),
            "canonical_samples": sum(counts.values()),
            "unique_task_conditions": sum(len(rows) for rows in tasks.values()),
            "skill_references": sum(len(rows) for rows in skill_references.values())},
        "catalog_hash": canonical_hash({"tasks": tasks, "skills": skill_references}),
        "claim_boundary": ("Exact canonical conditions from the released dataset plus explicit "
                           "human-reviewed train-lineage timeline replacements; no runtime grounding is inferred."),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "catalog.json", payload)
    return payload
