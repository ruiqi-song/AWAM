"""Publish source-annotated Physical Head supervision beside unchanged WAM samples."""

import argparse
import json
import hashlib
from pathlib import Path
from train_wam.data.physical_head import build_targets, supervision_names
from train_wam.data.artifacts import sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--samples",
        default="samples.jsonl",
        help="Exact sample view used by the joint reader",
    )
    p.add_argument(
        "--prefix",
        default="physical_head",
        help="Distinct artifact names for train/validation sample views",
    )
    p.add_argument("--evidence", type=Path)
    a = p.parse_args()
    manifest = json.loads((a.root / "dataset_manifest.json").read_text())
    required = [a.samples]
    if (a.root / "compositions.jsonl").is_file():
        required.append("compositions.jsonl")
    for name in required:
        if sha256(a.root / name) != manifest["artifacts_sha256"].get(name):
            raise ValueError("release source hash mismatch")
    report = build_targets(a.root, a.evidence, samples=a.samples, prefix=a.prefix)
    manifest["dataset_components"] = ["wam", "physical_head"]
    manifest["publication_scope"] = "WAM+PhysicalHead"
    manifest["physical_head"] = report
    for name in supervision_names(a.prefix):
        manifest["artifacts_sha256"][name] = sha256(a.root / name)
    manifest.setdefault("release_gates", {})[
        "physical_head_supervision"
    ] = "PASS_SOURCE_BOUND"
    manifest["dataset_hash"] = hashlib.sha256(
        json.dumps(
            manifest["artifacts_sha256"], sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    write_json(a.root / "dataset_manifest.json", manifest)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
