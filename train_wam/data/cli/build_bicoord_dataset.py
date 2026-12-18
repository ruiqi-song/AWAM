"""Build BiCoord data from frozen semantics and reviewed corrections."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from train_wam.data.artifacts import write_json
from train_wam.data.construction.bicoord_semantics import (
    UNAMBIGUOUS_TASKS,
    build as build_semantics,
)
from train_wam.data.construction.bicoord_validation import run as reader_smoke
from train_wam.data.review.render import render
from train_wam.data.construction.bicoord_revision import build as build_revision
from train_wam.data.review.static_validation import validate as validate_review
from train_wam.data.construction.bicoord_label_corrections import (
    build as apply_label_corrections,
    sha,
    finalize_assets,
)
from awam.cli import dispatch
from awam.contracts.common import file_sha256


# semantics
def _semantics_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build a review-gated semantic refinement from frozen BiCoord annotations")
    parser.add_argument("--source-annotations", type=Path, required=True,
                        help="Complete frozen 18-task/1800-episode annotation tree")
    parser.add_argument("--source-release", type=Path, default=Path("data/datasets/primitivewam_9"),
                        help="Source release supplying the hash-bound registry and normalization")
    parser.add_argument("--output", type=Path, default=Path("data/datasets/wam_semantic_candidate"))
    parser.add_argument("--canonical-review", type=Path,
                        default=Path("outputs/awam/review/wam_semantics"))
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=list(UNAMBIGUOUS_TASKS),
                        help="Explicit fail-closed task whitelist for this partial candidate")
    args = parser.parse_args(argv)
    manifest = build_semantics(args.source_annotations, args.output, replace=args.replace,
                     selected_tasks=tuple(args.tasks), source_release=args.source_release)
    co_located = render(args.output, args.output / "review", replace=args.replace,
                        one_per_task=True, episodes_per_task=3)
    canonical = render(args.output, args.canonical_review, replace=args.replace,
                       one_per_task=True, episodes_per_task=3)
    manifest_path = args.output / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reader = reader_smoke(args.output)
    write_json(args.output / "reader_smoke.json", reader)
    manifest["release_gates"]["reader_smoke"] = reader["status"]
    manifest["release_gates"]["training_smoke"] = "BLOCKED_BY_HUMAN_REVIEW"
    manifest["reader_smoke"] = {"path": "reader_smoke.json",
                                "sha256": file_sha256(args.output / "reader_smoke.json")}
    manifest["release_gates"]["visual_review_render"] = (
        "PASS" if co_located["render_status"] == canonical["render_status"] == "PASS" else "GAP")
    manifest["reviews"] = {
        "co_located": {"path": "review/index.html", "manifest": "review/manifest.json",
                         "manifest_sha256": file_sha256(args.output / "review/manifest.json")},
        "canonical": {"path": str(args.canonical_review),
                       "manifest_sha256": file_sha256(args.canonical_review / "manifest.json")},
    }
    manifest["artifacts_sha256"].update({
        "review/index.html": file_sha256(args.output / "review/index.html"),
        "review/manifest.json": file_sha256(args.output / "review/manifest.json"),
        "reader_smoke.json": file_sha256(args.output / "reader_smoke.json"),
    })
    write_json(manifest_path, manifest)
    print(manifest["status"], manifest["episodes"], manifest["samples"], args.output)


# revision
def _revision_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Overlay a frozen revision set on an accepted semantic release and render review evidence")
    parser.add_argument("--base", type=Path, default=Path("data/datasets/primitivewam_11"))
    parser.add_argument("--revisions", type=Path,
                        default=Path("data/datasets/bicoord_5tasks_preannotate_500"))
    parser.add_argument("--output", type=Path, default=Path("data/datasets/primitivewam_12"))
    parser.add_argument("--canonical-review", type=Path,
                        default=Path("outputs/awam/review/data__gate__primitivewam_12"))
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args(argv)

    build_revision(args.base, args.revisions, args.output, replace=args.replace)
    co_located = render(args.output, args.output / "review", replace=args.replace,
                        one_per_task=True, episodes_per_task=args.episodes_per_task)
    canonical = render(args.output, args.canonical_review, replace=args.replace,
                       one_per_task=True, episodes_per_task=args.episodes_per_task)
    static_review = {
        "schema": "primitivewam-v12-review-static-validation/v1",
        "co_located": validate_review(args.output / "review"),
        "canonical": validate_review(args.canonical_review),
    }
    static_review["status"] = (
        "PASS" if static_review["co_located"]["status"]
        == static_review["canonical"]["status"] == "PASS" else "FAIL")
    write_json(args.output / "review_static_check.json", static_review)
    manifest_path = args.output / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reader = reader_smoke(args.output)
    write_json(args.output / "reader_smoke.json", reader)
    manifest["release_gates"]["reader_smoke"] = reader["status"]
    manifest["release_gates"]["visual_review_render"] = (
        "PASS" if co_located["render_status"] == canonical["render_status"] == "PASS" else "GAP")
    manifest["release_gates"]["review_static_assets"] = static_review["status"]
    manifest["reader_smoke"] = {
        "path": "reader_smoke.json",
        "sha256": file_sha256(args.output / "reader_smoke.json"),
    }
    manifest["reviews"] = {
        "co_located": {
            "path": "review/index.html",
            "manifest": "review/manifest.json",
            "manifest_sha256": file_sha256(args.output / "review/manifest.json"),
        },
        "canonical": {
            "path": str(args.canonical_review),
            "manifest_sha256": file_sha256(args.canonical_review / "manifest.json"),
        },
    }
    manifest["artifacts_sha256"].update({
        "review/index.html": file_sha256(args.output / "review/index.html"),
        "review/manifest.json": file_sha256(args.output / "review/manifest.json"),
        "reader_smoke.json": file_sha256(args.output / "reader_smoke.json"),
        "review_static_check.json": file_sha256(args.output / "review_static_check.json"),
    })
    write_json(manifest_path, manifest)
    print(manifest["status"], manifest["tasks"], manifest["episodes"],
          manifest["samples"], args.output)


# correct
def _correct_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('data/datasets/primitivewam_12'))
    parser.add_argument('--corrected-match', type=Path, default=Path(
        'data/datasets/bicoord_5tasks_preannotate_500/match_blocks_with_signs_100eps'))
    parser.add_argument('--replay-audit', type=Path, default=Path(
        'outputs/bicoord_five_task_label_audit_20261117/native_replay_audit.json'))
    parser.add_argument('--output', type=Path, default=Path('data/datasets/primitivewam_13'))
    parser.add_argument('--prepare-assets', action='store_true',
                        help='Also materialize non-confirmation frozen text embeddings')
    args = parser.parse_args(argv)
    apply_label_corrections(args.base, args.corrected_match, args.output, replay_audit=args.replay_audit)
    from train_wam.data.construction.bicoord_validation import run
    receipt = run(args.output)
    write_json(args.output/'reader_smoke.json', receipt)
    if receipt['status'] != 'PASS':
        raise ValueError(receipt['failures'])
    for command in ('validation', 'training'):
        subprocess.run([sys.executable, '-m', 'train_wam.data.cli.prepare_indexes', command,
                        '--root', str(args.output)], check=True)
    manifest_path = args.output/'dataset_manifest.json'
    m = json.loads(manifest_path.read_text())
    m['release_gates']['reader_smoke'] = 'PASS'
    m['artifacts_sha256'].update({str(p.relative_to(args.output)):sha(p)
        for p in args.output.iterdir() if p.is_file() and p.name != 'dataset_manifest.json'})
    write_json(manifest_path, m)
    from train_wam.data.catalog import build as catalog
    from train_wam.data.review.render import render
    from train_wam.data.review.static_validation import validate
    render(args.output, args.output/'review', replace=False,
           one_per_task=True, episodes_per_task=2)
    check = validate(args.output/'review')
    write_json(args.output/'review_static_check.json', check)
    if check['status'] != 'PASS':
        raise ValueError(check)
    m = json.loads(manifest_path.read_text())
    m['release_gates'].update(visual_review_render='PASS', review_static_assets='PASS',
                             runtime_catalog='PASS')
    m['artifacts_sha256'].update({str(p.relative_to(args.output)):sha(p)
        for p in args.output.rglob('*') if p.is_file() and p.name != 'dataset_manifest.json'
        and 'condition_catalog_v1' not in p.parts})
    write_json(manifest_path, m)
    # The catalog binds the final manifest; hashing the catalog back into that
    # manifest would make the two identities circular.
    catalog(args.output, args.output/'condition_catalog_v1')
    if args.prepare_assets:
        finalize_assets(args.output, args.base)
    print('DATASET_COMPLETE', args.output, m['episodes'], m['samples'], flush=True)


def main(argv=None):
    return dispatch(__doc__, {
        'semantics': _semantics_cli,
        'revision': _revision_cli,
        'correct': _correct_cli,
    }, argv)


if __name__ == '__main__':
    raise SystemExit(main())
