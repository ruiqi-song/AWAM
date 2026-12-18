"""Bind real review decisions and completed training checks to a dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from train_wam.data.artifacts import write_json
from datetime import datetime, timezone
from awam.cli import dispatch
from awam.contracts.common import file_sha256


# bind
def _bind_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.dataset.resolve()
    review_manifest = json.loads((root / "review/manifest.json").read_text())
    if (
        review_manifest.get("dataset") != str(root)
        or review_manifest.get("render_status") != "PASS"
    ):
        raise ValueError("review is not a successful render of this dataset")
    manifest_path = root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["review"] = {
        "index": "review/index.html",
        "manifest": "review/manifest.json",
        "render_status": "PASS",
        "human_review": review_manifest.get("human_review", "NOT_RUN"),
        "episodes": review_manifest["episodes"],
        "tasks": review_manifest["tasks"],
    }
    manifest["release_gates"]["joint_visual_review"] = "RENDER_PASS_HUMAN_NOT_RUN"
    manifest["artifacts_sha256"]["review/index.html"] = file_sha256(
        root / "review/index.html"
    )
    manifest["artifacts_sha256"]["review/manifest.json"] = file_sha256(
        root / "review/manifest.json"
    )
    write_json(manifest_path, manifest)


# accept
def _accept_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--review-manifest", type=Path, action="append", required=True)
    parser.add_argument("--decision", default="PASS_USER_ACCEPTED")
    parser.add_argument("--scope", required=True)
    parser.add_argument(
        "--authorize-training-smoke",
        action="store_true",
        help="Promote a structurally passed candidate to the training-smoke gate.",
    )
    args = parser.parse_args(argv)
    dataset = args.dataset.resolve()
    reviews = []
    for path in args.review_manifest:
        path = path.resolve()
        manifest = json.loads(path.read_text())
        bound_dataset = Path(str(manifest.get("dataset", "")))
        if not bound_dataset.is_absolute():
            bound_dataset = (Path.cwd() / bound_dataset).resolve()
        if bound_dataset != dataset:
            raise ValueError(f"review does not bind dataset: {path}")
        manifest["human_review"] = args.decision
        manifest["human_review_scope"] = args.scope
        write_json(path, manifest)
        reviews.append(
            {
                "manifest": str(path),
                "sha256": file_sha256(path),
                "episodes": manifest.get("episodes"),
                "tasks": manifest.get("tasks"),
            }
        )
    decision = {
        "schema": "primitivewam-human-review-decision-v1",
        "decision": args.decision,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "scope": args.scope,
        "dataset": str(dataset),
        "reviews": reviews,
        "claim_boundary": (
            "Acceptance applies only to the displayed image-text evidence; "
            "unshown episodes and other release gates are not implicitly accepted."
        ),
    }
    write_json(dataset / "human_review_decision.json", decision)
    manifest_path = dataset / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["human_review_decision"] = decision
    gates = manifest.setdefault("release_gates", {})
    gates["human_review"] = args.decision
    gates["annotation_image_text_review"] = args.decision
    if args.authorize_training_smoke:
        prerequisites = {
            "lineage_split": "PASS",
            "ontology_transform": "PASS_STRUCTURAL",
            "reader_smoke": "PASS",
            "source_lineage": "PASS",
            "visual_review_render": "PASS",
        }
        mismatches = {
            key: gates.get(key)
            for key, expected in prerequisites.items()
            if gates.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                f"cannot authorize training smoke; gate mismatch: {mismatches}"
            )
        ontology_path = dataset / "ontology_contract.json"
        ontology = json.loads(ontology_path.read_text())
        ontology["status"] = args.decision
        write_json(ontology_path, ontology)
        registries_path = dataset / "registries.json"
        registries = json.loads(registries_path.read_text())
        registries["capability_acceptance"] = args.decision
        write_json(registries_path, registries)
        manifest["status"] = "PASS"
        manifest["training_authorized"] = True
        gates["training_smoke"] = "NOT_RUN"
        gates["publication"] = "BLOCKED_BY_TRAINING_SMOKE"
        artifacts = manifest.setdefault("artifacts_sha256", {})
        artifacts["ontology_contract.json"] = file_sha256(ontology_path)
        artifacts["registries.json"] = file_sha256(registries_path)
        for review in reviews:
            review_path = Path(review["manifest"])
            try:
                relative = review_path.relative_to(dataset)
            except ValueError:
                manifest["reviews"]["canonical"]["manifest_sha256"] = review["sha256"]
            else:
                artifacts[str(relative)] = review["sha256"]
                manifest["reviews"]["co_located"]["manifest_sha256"] = review["sha256"]
        manifest["review_acceptance_scope"] = args.scope
    write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "decision": args.decision,
                "reviews": len(reviews),
                "training_smoke_authorized": args.authorize_training_smoke,
            },
            ensure_ascii=False,
        )
    )


# training-smoke
def _training_smoke_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--smoke-output", type=Path, required=True)
    args = parser.parse_args(argv)
    dataset = args.dataset.resolve()
    smoke = args.smoke_output.resolve()
    required = [
        smoke / "checkpoints/weights/last.pt",
        smoke / "checkpoints/weights/best.pt",
        smoke / "eval/boundary_metrics.jsonl",
    ]
    missing = [
        str(path) for path in required if not path.is_file() or not path.stat().st_size
    ]
    if missing:
        raise FileNotFoundError(f"training smoke artifacts missing: {missing}")
    metrics = [
        json.loads(line) for line in required[-1].read_text().splitlines() if line
    ]
    if not metrics or not all(
        key in metrics[-1]
        for key in ("val_loss", "val_loss_action", "val_loss_video", "action_l2")
    ):
        raise ValueError(
            "training smoke did not produce the required validation metrics"
        )
    manifest_path = dataset / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("release_gates", {}).get("human_review") != "PASS_USER_ACCEPTED":
        raise ValueError("human review acceptance is missing")
    manifest["release_gates"]["training_smoke"] = "PASS"
    manifest["release_gates"]["publication"] = "PASS"
    manifest["training_smoke"] = {
        "output": str(args.smoke_output),
        "last_weights_sha256": file_sha256(required[0]),
        "best_weights_sha256": file_sha256(required[1]),
        "metrics": metrics[-1],
    }
    write_json(manifest_path, manifest)
    print(json.dumps({"status": "PASS", "metrics": metrics[-1]}, sort_keys=True))


def main(argv=None):
    return dispatch(
        __doc__,
        {
            "bind": _bind_cli,
            "accept": _accept_cli,
            "training-smoke": _training_smoke_cli,
        },
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
