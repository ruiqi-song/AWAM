"""Condition-native WAM reader for one frozen training or validation index."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from awam.execution.codec import (
    DatasetContractError, PROMPT, ZScoreNormalizer, condition_cache_path,
    prepare_cached_context,
)
from train_wam.data.records import normalize_record

MODEL_KEYS = frozenset({"video", "action", "proprio", "prompt", "context", "context_mask",
                        "image_is_pad", "action_is_pad", "proprio_is_pad"})
RELEASE_SCHEMAS = {
    "piper-real-primitive-release/v1",
    "robodojo-primitive-release/v1",
    "primitivewam-v9-bicoord-release/v1",
    "primitivewam-v10-joint-release/v1",
    "primitivewam-v11-bicoord-unambiguous-candidate/v4",
    "primitivewam-v12-revised-annotation-candidate/v1",
    "primitivewam-v13-corrected-bicoord-release/v1",
}

class PrimitiveWAMDataset(Dataset):
    """Keep native record provenance outside the model-visible tensor mapping."""

    def __init__(self, root: str | Path, *, index: str,
                 normalization: str | Path, max_samples: int | None = None,
                 pretrained_norm_stats: str | Path | None = None,
                 condition_cache: str | Path | None = None,
                 encode_text_online: bool = False,
                 samples: str = "samples.jsonl", review_only: bool = False,
                 training_authorization: str | None = None,
                 supervise_endpoint_padding: bool = False,
                 padding: str = "legacy", padding_in_loss: bool = False):
        self.supervise_endpoint_padding = bool(supervise_endpoint_padding)
        self.review_only = bool(review_only)
        self.root = Path(root).resolve()
        if padding not in {"legacy", "endpoint"}:
            raise DatasetContractError(f"unsupported padding: {padding}")
        self.padding = padding
        self.padding_in_loss = bool(padding_in_loss)
        if self.padding_in_loss and padding != "endpoint":
            raise DatasetContractError("padding loss requires endpoint padding")
        normalization_path = Path(normalization).resolve()
        if (pretrained_norm_stats is not None and
                Path(pretrained_norm_stats).resolve() != normalization_path):
            raise DatasetContractError("training and validation normalization differ")
        if max_samples is not None and max_samples < 1:
            raise DatasetContractError("max_samples must be positive")
        self.normalizer = ZScoreNormalizer(normalization_path)
        self.condition_cache = Path(condition_cache or self.root / "text_cache").resolve()
        self.encode_text_online = bool(encode_text_online)
        self.manifest = json.loads((self.root / "dataset_manifest.json").read_text())
        if (self.manifest.get("schema") not in RELEASE_SCHEMAS
                or self.manifest.get("status") != "PASS"
                or (not review_only and not self.manifest.get("training_authorized")
                    and not (isinstance(training_authorization,str) and training_authorization.strip()))):
            raise DatasetContractError("WAM release is not training-authorized")
        if self.manifest.get("schema") in {"robodojo-primitive-release/v1", "piper-real-primitive-release/v1"}:
            from train_wam.data.artifacts import sha256
            from train_wam.data.normalization import is_managed_robodojo_normalization, is_managed_real_normalization
            for name in (samples, index):
                path = self._resolve_view(name)
                expected = self.manifest.get("artifacts_sha256", {}).get(path.name)
                if not expected or sha256(path) != expected:
                    raise DatasetContractError(f"RoboDojo Primitive artifact hash mismatch: {path.name}")
            managed = (is_managed_real_normalization(normalization_path)
                       if self.manifest.get('benchmark') == 'real_robot'
                       else is_managed_robodojo_normalization(normalization_path))
            if not managed:
                expected = self.manifest.get('artifacts_sha256', {}).get(normalization_path.name)
                if not expected or sha256(normalization_path) != expected:
                    raise DatasetContractError('RoboDojo Primitive normalization hash mismatch')
        self._cache_hashes = {}
        self._checked_cache_files = set()
        if self.manifest.get("schema") in {"robodojo-primitive-release/v1", "piper-real-primitive-release/v1"} and not self.encode_text_online:
            inventory_path = self.root / self.manifest.get("condition_cache_inventory", "condition_cache_inventory.json")
            from train_wam.data.artifacts import sha256
            expected = self.manifest.get("artifacts_sha256", {}).get(inventory_path.name)
            if not expected or not inventory_path.is_file() or sha256(inventory_path) != expected:
                raise DatasetContractError("RoboDojo Primitive text cache inventory hash mismatch")
            self._cache_hashes = {entry["name"]: entry["sha256"] for entry in json.loads(inventory_path.read_text())["entries"]}
        self.samples_path = self._resolve_view(samples)
        self.offsets: dict[str, int] = {}
        self.conditions: set[str] = set()
        self.origins: set[str] = set()
        self.sample_tasks: dict[str, str] = {}
        self.sample_lineages: dict[str, str] = {}
        self._index_samples()
        schedule = []
        selected_splits = set()
        with self._resolve_view(index).open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                sample_id = str(row.get("sample_id", ""))
                if sample_id not in self.offsets:
                    raise DatasetContractError(f"index references unknown sample at line {number}: {sample_id}")
                split = self.sample_splits[sample_id]
                if row.get("split", split) != split:
                    raise DatasetContractError(f"index split differs from source: {sample_id}")
                if split not in {"train", "development"}:
                    raise DatasetContractError("training/validation index contains confirmation lineage")
                selected_splits.add(split)
                schedule.append((self.offsets[sample_id], sample_id, bool(row.get("repeat", False))))
                if max_samples is not None and len(schedule) >= max_samples:
                    break
        if not schedule or len(selected_splits) != 1:
            raise DatasetContractError("index must select one nonempty train or development split")
        self.schedule = schedule

    def _resolve_view(self, value: str | Path) -> Path:
        path = Path(value)
        path = (path if path.is_absolute() or path.is_file() else self.root / path).resolve()
        if not path.is_file():
            raise DatasetContractError(f"dataset view is unavailable: {path}")
        return path

    def _index_samples(self) -> None:
        self.sample_splits = {}
        lineage_splits = {}
        with self.samples_path.open(encoding="utf-8") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                row = json.loads(line)
                sample_id = str(row.get("sample_id", ""))
                condition = row.get("wam_condition")
                if not sample_id or sample_id in self.offsets:
                    raise DatasetContractError("missing or duplicate sample_id")
                if not isinstance(condition, str) or not condition.strip():
                    raise DatasetContractError(f"missing current Primitive condition: {sample_id}")
                lineage = str(row.get("global_lineage_id") or "")
                split = str(row.get("split") or "")
                if not lineage or lineage_splits.setdefault(lineage, split) != split:
                    raise DatasetContractError(f"missing or leaking lineage: {sample_id}")
                self.offsets[sample_id] = offset
                self.conditions.add(condition)
                self.origins.add(str(row.get("benchmark_origin", "")))
                self.sample_tasks[sample_id] = str(row.get("task", ""))
                self.sample_lineages[sample_id] = lineage
                self.sample_splits[sample_id] = split

    def __len__(self) -> int:
        return len(self.schedule)

    def row(self, index: int) -> dict[str, Any]:
        offset, sample_id, _ = self.schedule[index]
        with self.samples_path.open(encoding="utf-8") as stream:
            stream.seek(offset)
            row = json.loads(stream.readline())
        if row.get("sample_id") != sample_id:
            raise DatasetContractError("sample file changed after indexing")
        if self.manifest.get("source_path_base") == "dataset_root":
            # Public self-contained releases keep native files relative to their root.
            def resolve_reference(ref):
                if isinstance(ref, dict) and ref.get("source"):
                    path = Path(ref["source"])
                    if not path.is_absolute():
                        ref["source"] = str(self.root / path)
            resolve_reference(row.get("target", {}).get("action_ref"))
            resolve_reference(row.get("model_visible", {}).get("proprio_ref"))
            for ref in row.get("model_visible", {}).get("rgb_refs", []):
                resolve_reference(ref)
            provenance = row.get("provenance", {})
            if provenance.get("source_hdf5"):
                path = Path(provenance["source_hdf5"])
                if not path.is_absolute():
                    provenance["source_hdf5"] = str(self.root / path)
        return normalize_record(row)

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Production PrimitiveWAM must remain independent of the historical
        # xprimitive reference implementation.
        from train_wam.data.native_observation import open_native_hdf5, decode_camera_frame

        row = self.row(index)
        native_robodojo = row.get("schema") == "robodojo-primitive-record"
        action_ref = row["target"]["action_ref"]
        frame = int(row["frame_index"])
        valid = int(action_ref["valid_length"])
        source = Path(action_ref.get("source") or row["provenance"]["source_hdf5"])
        primitive_end = int(row["composition_interval"][1])
        rgb_refs = row["model_visible"]["rgb_refs"]
        action = torch.zeros(32, 14, dtype=torch.float32)
        proprio = torch.zeros(32, 14, dtype=torch.float32)
        action_is_pad = torch.ones(32, dtype=torch.bool)
        image_is_pad = torch.zeros(9, dtype=torch.bool)
        cameras: list[list[torch.Tensor]] = [[], [], []]
        with open_native_hdf5(str(source)) as handle:
            start = int(action_ref["start"])
            action_datasets = action_ref["dataset"]
            action_datasets = ([action_datasets] if isinstance(action_datasets, str)
                               else list(action_datasets))
            valid = min(valid, *(max(0, len(handle[name]) - start)
                                 for name in action_datasets))
            if valid <= 0:
                raise DatasetContractError(
                    f"no source action remains after next-state alignment: {row['sample_id']}")
            if native_robodojo:
                from train_wam.data.native_observation import read_native_joints
                action_values = read_native_joints(handle, action_datasets, slice(start, start + valid), len(handle[action_datasets[0]]))
            else:
                action_values = np.concatenate([
                    np.asarray(handle[name][start:start + valid], dtype=np.float32)
                    for name in action_datasets], axis=1)
            if action_values.shape != (valid, 14):
                raise DatasetContractError(
                    f"action shape mismatch for {row['sample_id']}: {action_values.shape}")
            action[:valid] = torch.from_numpy(action_values)
            if (self.supervise_endpoint_padding or native_robodojo
                    or row.get('schema') == 'piper-real-primitive-record') or self.padding == "endpoint":
                action[valid:] = action[valid - 1]
            proprio_ref = row["model_visible"]["proprio_ref"]
            proprio_datasets = proprio_ref.get("dataset", "/joint_action/vector")
            proprio_datasets = ([proprio_datasets] if isinstance(proprio_datasets, str)
                                else list(proprio_datasets))
            current = torch.from_numpy(np.concatenate([
                np.atleast_1d(np.asarray(handle[name][int(proprio_ref.get("frame", frame))],
                                         dtype=np.float32))
                for name in proprio_datasets]))
            if current.shape != (14,):
                raise DatasetContractError(f"proprio shape mismatch for {row['sample_id']}: {tuple(current.shape)}")
            proprio[:] = current
            action_is_pad[:valid] = False
            for position, offset in enumerate(range(0, 33, 4)):
                requested = frame + offset
                source_frame = min(requested, primitive_end)
                image_is_pad[position] = requested > primitive_end
                for camera_index, ref in enumerate(rgb_refs):
                    if native_robodojo:
                        from train_wam.data.native_observation import decode_native_rgb
                        rgb = decode_native_rgb(handle, ref, source_frame)
                    else:
                        rgb = decode_camera_frame(handle, ref, source_frame)
                    cameras[camera_index].append(
                        torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0)
        condition = row["wam_condition"]
        prompt = PROMPT.format(condition=condition)
        from awam.execution.observation import compose_primitive_cameras, compose_robodojo_cameras
        compose = compose_robodojo_cameras if native_robodojo else compose_primitive_cameras
        if self.padding_in_loss:
            action_is_pad.zero_()
            image_is_pad.zero_()
        sample = {
            "video": compose([torch.stack(value) for value in cameras]),
            "action": self.normalizer.normalize_action(action),
            "proprio": self.normalizer.normalize_proprio(proprio),
            "prompt": prompt,
            "image_is_pad": image_is_pad, "action_is_pad": action_is_pad,
            "proprio_is_pad": action_is_pad.clone(),
        }
        if self.supervise_endpoint_padding:
            # Repeated endpoint commands teach holding still. Preserve source
            # validity for proprio/video while supervising every action row.
            sample['action_is_pad'] = torch.zeros_like(action_is_pad)
        if not self.encode_text_online:
            cache_path = condition_cache_path(self.condition_cache, condition)
            if self.manifest.get("schema") in {"robodojo-primitive-release/v1", "piper-real-primitive-release/v1"} and cache_path.name not in self._checked_cache_files:
                from train_wam.data.artifacts import sha256
                if not cache_path.is_file() or sha256(cache_path) != self._cache_hashes.get(cache_path.name):
                    raise DatasetContractError("RoboDojo Primitive text cache file hash mismatch")
                self._checked_cache_files.add(cache_path.name)
            cache = torch.load(cache_path, map_location="cpu", weights_only=True)
            context, context_mask = prepare_cached_context(cache)
            sample.update(context=context, context_mask=context_mask)
        expected_keys = (MODEL_KEYS if not self.encode_text_online else
                         MODEL_KEYS - {"context", "context_mask"})
        if set(sample) != expected_keys:
            raise DatasetContractError("native sample key contract drift")
        return sample
