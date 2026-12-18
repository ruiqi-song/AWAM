"""Hash-bound structural and native-input reader smoke for semantic releases."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from awam.execution.observation import build_three_camera_mosaic
from train_wam.data.native_observation import decode_camera_frame, open_native_hdf5
def _probe(row: dict) -> dict:
    normalized = row
    refs = normalized["model_visible"]["rgb_refs"]
    frames = normalized["video_target"]["source_frames"]
    with open_native_hdf5(refs[0]["source"]) as handle:
        mosaics = [build_three_camera_mosaic(*[
            decode_camera_frame(handle, ref, int(frame)) for ref in refs
        ]) for frame in frames]
        proprio_ref = normalized["model_visible"]["proprio_ref"]
        proprio = np.asarray(handle[proprio_ref["dataset"]][row["frame_index"]])
        action_ref = normalized["target"]["action_ref"]
        action = np.asarray(handle[action_ref["dataset"]][
            action_ref["start"]:action_ref["start"] + action_ref["valid_length"]])
    if len(mosaics) != 9 or any(np.asarray(value).shape != (384, 320, 3) for value in mosaics):
        raise ValueError("mosaic shape")
    if proprio.shape != (14,) or action.shape != (action_ref["valid_length"], 14):
        raise ValueError("proprio/action shape")
    if not np.isfinite(proprio).all() or not np.isfinite(action).all():
        raise ValueError("nonfinite native input")
    return {"sample_id": row["sample_id"], "task": row["task"], "status": "PASS"}


def run(root: Path) -> dict:
    root = Path(root)
    manifest_path = root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    version = str(manifest.get("schema_version", "11.0")).split(".", 1)[0]
    failures, ids, lineage_split = [], set(), {}
    counts, by_task = Counter(), defaultdict(list)
    with (root / "samples.jsonl").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream):
            try:
                row = json.loads(line)
            except Exception as error:
                failures.append({"line": number, "code": "JSON_PARSE", "error": str(error)})
                continue
            sample_id = row.get("sample_id")
            if not sample_id or sample_id in ids:
                failures.append({"line": number, "code": "DUPLICATE_SAMPLE_ID"})
            ids.add(sample_id)
            split, lineage = row["split"], row["global_lineage_id"]
            if lineage in lineage_split and lineage_split[lineage] != split:
                failures.append({"line": number, "code": "SPLIT_LEAKAGE"})
            lineage_split[lineage] = split
            start, end = row["composition_interval"]
            frame = row["frame_index"]
            action = row["target"]["action_ref"]
            valid = action["valid_length"]
            refs = row["model_visible"]["rgb_refs"]
            proprio = row["model_visible"]["proprio_ref"]
            native_sources = [ref["source"] for ref in refs] + [proprio["source"], action["source"]]
            if (len(set(native_sources)) != 1
                    or not native_sources[0].startswith("data/datasets/bicoord_new/")):
                failures.append({"line": number, "code": "NON_BICOORD_NEW_NATIVE_SOURCE",
                                 "sources": sorted(set(native_sources))})
            if not (start <= frame < end and action["start"] == frame + 1
                    and 8 <= valid <= 32 and action["start"] + valid - 1 <= end):
                failures.append({"line": number, "code": "WINDOW_CONTRACT"})
            if row["target"]["prefix_valid_mask"] != [1] * valid + [0] * (32 - valid):
                failures.append({"line": number, "code": "PREFIX_MASK"})
            counts[split] += 1
            by_task[row["task"]].append(row)
    probes = []
    for task, rows in sorted(by_task.items()):
        rows.sort(key=lambda row: (row["episode"], row["frame_index"], row["sample_id"]))
        for row in (rows[0], rows[len(rows) // 2], rows[-1]):
            try:
                probes.append(_probe(row))
            except Exception as error:
                failures.append({"task": task, "sample_id": row["sample_id"],
                                 "code": "NATIVE_READER_PROBE", "error": str(error)})
    return {"schema": f"primitivewam-v{version}-reader-smoke/v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "PASS" if not failures else "FAIL",
            "records_parsed": len(ids), "tasks": len(by_task),
            "lineages": len(lineage_split), "split_counts": dict(counts),
            "native_probes_planned": len(by_task) * 3,
            "native_probes_passed": len(probes), "failures": failures, "probes": probes,
            "claim_boundary": "Reader/input compatibility only; no model or effectiveness claim."}
