"""Native-source path resolution and condition-native record validation."""
from pathlib import Path
from functools import lru_cache

# Repository location is process-stable; native source existence remains live.
_SOURCE_REPO = Path(__file__).resolve().parents[2]

def _canonical_source(value: str) -> str:
    # Resolve this live: a fallback must not stay cached after copying finishes.
    outer, marker, member = value.partition("::")
    if "_replay" in outer or "/replay/" in outer:
        raise ValueError(f"training runtime source must not be replay evidence: {outer}")
    repo = _SOURCE_REPO
    candidate = Path(outer)
    candidate = candidate if candidate.is_absolute() else repo / candidate
    local_root = repo / "data/datasets/robodojo_source"
    public_root = repo / "data_public/awam_data/robodojo_source"
    for root in (local_root, public_root):
        try:
            relative = candidate.relative_to(root)
        except ValueError:
            continue
        local, public = local_root / relative, public_root / relative
        if local.is_file() and (not public.is_file() or local.stat().st_size == public.stat().st_size):
            return str(local) + (marker + member if marker else "")
        if public.is_file():
            return str(public) + (marker + member if marker else "")
        raise FileNotFoundError(f"native source is unavailable: {local} (fallback: {public})")
    return _canonical_other_source(value)


@lru_cache(maxsize=65536)
def _canonical_other_source(value: str) -> str:
    outer, marker, member = value.partition("::")
    if "_replay" in outer or "/replay/" in outer:
        raise ValueError(f"training runtime source must not be replay evidence: {outer}")
    try:
        if Path(outer).is_file():
            return outer + (marker + member if marker else "")
    except OSError:
        # Stale absolute paths can live below an inaccessible home directory.
        # Resolve registered project-local aliases before failing the record.
        pass
    legacy_marker = "/RoboDojo/Source_data/data/RoboDojo/"
    if legacy_marker in outer:
        outer = str((_SOURCE_REPO / "datasets/robodojo_source/Raw_data" /
                     outer.split(legacy_marker, 1)[1]).resolve())
    if not Path(outer).is_file():
        raise FileNotFoundError(f"native source is unavailable: {outer}")
    return outer + (marker + member if marker else "")


def normalize_record(row: dict) -> dict:
    """Resolve source aliases while preserving the released condition and next-state target."""
    source_schema = (row.get("schema"), str(row.get("schema_version")))
    if source_schema not in {
            ("primitivev4_dataset_record", "4.0"),
            ("primitivewam-v11-dataset-record", "11.0"),
            ("primitivewam-v12-dataset-record", "12.0"),
            ("robodojo-primitive-record", "1.0"),
            ("piper-real-primitive-record", "1.0"),
    }:
        raise ValueError(f"unsupported source record: {row.get('sample_id')}")
    model_visible = row.get("model_visible") or {}
    rgb_refs = model_visible.get("rgb_refs")
    step = model_visible.get("step") or row.get("step")
    if not isinstance(rgb_refs, list) or len(rgb_refs) != 3 or not step:
        raise ValueError(f"invalid model-visible observation: {row.get('sample_id')}")
    target = row.get("target") or {}
    action_ref = dict(target.get("action_ref") or {})
    frame = int(row["frame_index"])
    start = int(action_ref.pop("start_frame", action_ref.get("start", frame + 1)))
    valid = int(action_ref.get("valid_length", 0))
    interval = row.get("composition_interval")
    native_robodojo = source_schema == ("robodojo-primitive-record", "1.0")
    expected_start = frame if native_robodojo else frame + 1
    if (not isinstance(interval, list) or len(interval) != 2
            or not int(interval[0]) <= frame < int(interval[1])
            or start != expected_start or not 0 < valid <= 32
            or frame + valid > int(interval[1])):
        raise ValueError(f"invalid next-state target: {row.get('sample_id')}")
    if action_ref.get("dimension", 14) != 14 or action_ref.get("horizon", 32) != 32:
        raise ValueError(f"invalid action tensor dimensions: {row.get('sample_id')}")
    action_ref.update({
        "start": start,
        "horizon": 32,
        "dimension": 14,
        "dataset": action_ref.get("dataset", "/joint_action/vector"),
        "index_semantics": "native_action[t]=state[t+1]" if native_robodojo else "native_joint_action[t+1]",
    })
    mask = target.get("prefix_valid_mask")
    if mask != [1] * valid + [0] * (32 - valid):
        raise ValueError(f"invalid prefix mask: {row.get('sample_id')}")
    source = action_ref.get("source") or row.get("provenance", {}).get("source_hdf5")
    if not source:
        raise ValueError(f"missing native source: {row.get('sample_id')}")
    source = _canonical_source(str(source))
    action_ref["source"] = source
    normalized_rgb_refs = []
    for ref in rgb_refs:
        normalized_ref = dict(ref)
        normalized_ref["source"] = _canonical_source(str(ref.get("source") or source))
        normalized_rgb_refs.append(normalized_ref)
    result = dict(row)
    proprio = dict(model_visible.get("proprio_ref") or {})
    result["model_visible"] = {
        "rgb_refs": normalized_rgb_refs,
        "proprio_ref": {
            "source": source,
            "dataset": proprio.get("dataset", "/joint_action/vector"),
            "frame": frame,
            "shape": [14],
        },
        "step": step,
    }
    result["target"] = {"action_ref": action_ref, "prefix_valid_mask": mask}
    condition = result.get("wam_condition") or result.get("executable_condition")
    if not isinstance(condition, str) or not condition.strip():
        raise ValueError(f"missing grounded condition: {row.get('sample_id')}")
    result["wam_condition"] = condition
    result.setdefault("global_lineage_id", "/".join((
        str(result.get("benchmark_origin")), str(result.get("task")),
        str(result.get("source_variant", "clean")), str(result.get("episode")))))
    return result
