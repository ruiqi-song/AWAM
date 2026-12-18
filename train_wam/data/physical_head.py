"""Joint WAM/Physical Head data; annotation supervision stays outside model inputs."""

from pathlib import Path
import json
import re
import torch
from torch.utils.data import Dataset
from train_wam.data.artifacts import sha256, write_json

from awam.execution.physical_head import LABELS, ANNOTATION_TRAINING_MASK

REGISTRY_ID = "primitivephead-five-label-v1"
PERSISTENT_CONTROL = {"Carry", "Hold", "Place", "Pour"}
QUIET = {"Reset", "inactive", "Observe"}
TRAINING_ENABLED = ANNOTATION_TRAINING_MASK


def supervision_names(prefix):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", prefix):
        raise ValueError("invalid Physical Head artifact prefix")
    return f"{prefix}_targets.jsonl", f"{prefix}_inventory.json"


def window_binding(sample):
    """Bind supervision to source bytes, public condition and native window."""
    frame = sample["frame_index"]
    ref = sample["target"]["action_ref"]
    valid = ref["valid_length"]
    if not 0 < valid <= 32 or frame + valid > sample["composition_interval"][1]:
        raise ValueError("Physical Head window crosses composition")
    return dict(
        source_sha256=sample["provenance"]["source_sha256"],
        instruction=sample["wam_condition"],
        observation_interval=[frame, frame + valid],
        action_interval=[ref["start"], ref["start"] + valid - 1],
    )


def validate(value):
    if value.get("registry_id") != REGISTRY_ID or value.get("label_order") != list(
        LABELS
    ):
        raise ValueError("Physical Head registry mismatch")
    target, mask = value["target"], value["mask"]
    if (
        len(target) != 5
        or len(mask) != 5
        or any(type(x) is not int or x not in (0, 1) for x in target)
        or any(type(x) is not bool for x in mask)
    ):
        raise ValueError("Physical Head target/mask type or shape")
    if any(m and not enabled for m, enabled in zip(mask, TRAINING_ENABLED)):
        raise ValueError(
            "event labels are not trainable under the current training policy"
        )
    if any(mask[:3]) and (not all(mask[:3]) or sum(target[:3]) != 1):
        raise ValueError("supervised result must be a complete one-hot triplet")
    annotated = (
        value.get("verification") == "ANNOTATION_DERIVED"
        and value.get("annotation_policy") == "original_active_primitive_endpoints/v1"
    )
    if any(mask) and (
        not value.get("evidence_ref")
        or (not annotated and value.get("verification") != "VERIFIED")
    ):
        raise ValueError("missing Physical Head evidence provenance")


def annotation_target(sample, composition):
    endpoint = sample["frame_index"] + sample["target"]["action_ref"]["valid_length"]
    active = [
        composition["original_lanes"][arm]
        for arm in ("left", "right")
        if composition["original_lanes"][arm]["primitive"] not in QUIET
    ]
    if not active:
        raise ValueError("Physical Head requires an active source Primitive")
    complete = all(endpoint >= s["end_frame"] for s in active)
    interaction = all(
        s["primitive"] in PERSISTENT_CONTROL or endpoint >= s["end_frame"]
        for s in active
    )
    return dict(
        target=[int(complete), int(not complete), 0, 0, int(interaction)],
        mask=list(TRAINING_ENABLED),
        verification="ANNOTATION_DERIVED",
        mask_semantics="eligible for training loss at the current stage; not label certainty",
        label_status=["ANNOTATION_DERIVED"] * 3
        + [
            "NO_SIMULATOR_EVIDENCE",
            (
                "ANNOTATION_DERIVED_POSITIVE"
                if interaction
                else "NOT_ESTABLISHED_BY_ANNOTATION"
            ),
        ],
        disabled_reasons={
            "forbidden_collision": "no simulator collision evidence",
            "interaction_formed": "positive-only annotation proxies; no simulator verification",
        },
        annotation_policy="original_active_primitive_endpoints/v1",
        evidence_ref=composition["annotation"],
        annotation_sha256=composition["annotation_sha256"],
        source_primitive_intervals=[[s["start_frame"], s["end_frame"]] for s in active],
    )


def build_targets(
    root: Path,
    evidence: Path | None = None,
    *,
    samples="samples.jsonl",
    prefix="physical_head",
):
    targets_name, inventory_name = supervision_names(prefix)
    compositions = {}
    composition_path = root / "compositions.jsonl"
    if composition_path.is_file():
        for line in composition_path.open():
            c = json.loads(line)
            key = (c["task"], c["episode"], c["card"])
            if key in compositions:
                raise ValueError("duplicate Physical Head source composition")
            compositions[key] = c
    elif not evidence:
        raise ValueError(
            "Physical Head requires original compositions or complete explicit evidence"
        )
    supplied = {}
    if evidence:
        for line in evidence.open():
            row = json.loads(line)
            if row["sample_id"] in supplied:
                raise ValueError("duplicate Physical Head evidence")
            supplied[row["sample_id"]] = row
    count = 0
    enabled_counts = [0] * 5
    positive = [0] * 5
    raw_positive = [0] * 5
    seen = set()
    used = set()
    pending = root / (targets_name + ".tmp")
    with (root / samples).open() as source, pending.open("w") as output:
        for line in source:
            s = json.loads(line)
            sid = s["sample_id"]
            frame = s["frame_index"]
            if sid in seen:
                raise ValueError("duplicate WAM sample")
            seen.add(sid)
            c = (
                compositions[(s["task"], s["episode"], s["card"])]
                if compositions
                else None
            )
            if c is not None and (
                c["status"] != "INCLUDED"
                or c["instruction"] != s["wam_condition"]
                or c["interval"] != s["composition_interval"]
            ):
                raise ValueError("annotation/sample composition mismatch")
            valid = s["target"]["action_ref"]["valid_length"]
            if not 0 < valid <= 32 or frame + valid > s["composition_interval"][1]:
                raise ValueError("Physical Head window crosses composition")
            binding = window_binding(s)
            row = dict(
                schema="physical-head-supervision/v1",
                registry_id=REGISTRY_ID,
                label_order=list(LABELS),
                sample_id=sid,
                binding=binding,
                **(annotation_target(s, c) if c is not None else {}),
            )
            if sid in supplied:
                if supplied[sid].get("binding") != binding:
                    raise ValueError("Physical Head evidence/window binding mismatch")
                row.update(supplied[sid])
                used.add(sid)
            elif c is None:
                raise ValueError(
                    "explicit Physical Head evidence must cover every sample"
                )
            validate(row)
            intervals = row.get("source_primitive_intervals")
            if not intervals or any(len(i) != 2 or i[0] >= i[1] for i in intervals):
                raise ValueError("Physical Head requires source Primitive intervals")
            enabled_counts = [n + int(m) for n, m in zip(enabled_counts, row["mask"])]
            positive = [
                n + int(t and m)
                for n, t, m in zip(positive, row["target"], row["mask"])
            ]
            raw_positive = [n + t for n, t in zip(raw_positive, row["target"])]
            output.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            count += 1
    if used != set(supplied):
        raise ValueError("Physical Head evidence references unknown samples")
    pending.replace(root / targets_name)
    report = dict(
        schema="physical-head-supervision-inventory/v1",
        registry_id=REGISTRY_ID,
        label_order=list(LABELS),
        samples=count,
        training_enabled_labels=dict(zip(LABELS, enabled_counts)),
        supervised_positive_labels=dict(zip(LABELS, positive)),
        annotation_positive_labels=dict(zip(LABELS, raw_positive)),
        mask_semantics="eligible for current-stage training loss; not known/unknown",
        training_policy=dict(zip(LABELS, TRAINING_ENABLED)),
        training_ready=any(enabled_counts),
        samples_file=samples,
        samples_sha256=sha256(root / samples),
        compositions_sha256=sha256(composition_path) if compositions else None,
        evidence_sha256=sha256(evidence) if evidence else None,
        targets_sha256=sha256(root / targets_name),
        supervision_source="explicit source-bound evidence with original annotation fallback when available",
        result_policy="all original active Primitive endpoints; never Reset/other-arm cuts",
        interaction_policy="all active lanes: persistent control or completed annotated interaction; acquisition negatives unknown",
        result_assumption="annotation fallback assumes clean demonstrations; failure positives require explicit evidence",
        collision_supervision="DISABLED: no simulator evidence",
        interaction_supervision="DISABLED: positive-only proxies without simulator verification",
    )
    write_json(root / inventory_name, report)
    return report


class PhysicalHeadDataset(Dataset):
    """Shared WAM sample plus two five-dimensional supervision tensors."""

    def __init__(
        self,
        root,
        *,
        endpoint_tail_steps=0,
        endpoint_loss_weight=2.0,
        physical_head_prefix="physical_head",
        **kwargs,
    ):
        from train_wam.data.dataset import PrimitiveWAMDataset

        self.root = Path(root)
        self.base = PrimitiveWAMDataset(root, **kwargs)
        if endpoint_tail_steps not in (0, 4, 8):
            raise ValueError("endpoint_tail_steps must be 0, 4 or 8")
        if (
            not torch.isfinite(torch.tensor(endpoint_loss_weight))
            or endpoint_loss_weight < 1
        ):
            raise ValueError("endpoint_loss_weight must be finite and >=1")
        self.endpoint_tail_steps = endpoint_tail_steps
        self.endpoint_loss_weight = endpoint_loss_weight
        manifest = json.loads((self.root / "dataset_manifest.json").read_text())
        targets_name, inventory_name = supervision_names(physical_head_prefix)
        for name in (targets_name, inventory_name):
            if sha256(self.root / name) != manifest["artifacts_sha256"].get(name):
                raise ValueError("Physical Head artifact hash mismatch")
        inventory = json.loads((self.root / inventory_name).read_text())
        if inventory["samples_sha256"] != sha256(self.base.samples_path) or (
            inventory.get("compositions_sha256") is not None
            and inventory["compositions_sha256"]
            != sha256(self.root / "compositions.jsonl")
        ):
            raise ValueError("Physical Head sample binding mismatch")
        if inventory["targets_sha256"] != sha256(self.root / targets_name):
            raise ValueError("Physical Head inventory target binding mismatch")
        self.path = self.root / targets_name
        self.offsets = {}
        with self.path.open() as stream, self.base.samples_path.open() as samples_stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                row = json.loads(line)
                validate(row)
                if row["sample_id"] in self.offsets:
                    raise ValueError("duplicate Physical Head sample")
                sample_offset = self.base.offsets.get(row["sample_id"])
                if sample_offset is None:
                    raise ValueError("Physical Head sample coverage mismatch")
                samples_stream.seek(sample_offset)
                sample_row = json.loads(samples_stream.readline())
                if row.get("binding") != window_binding(sample_row):
                    raise ValueError("Physical Head evidence/window binding mismatch")
                self.offsets[row["sample_id"]] = offset
        if set(self.offsets) != set(self.base.offsets):
            raise ValueError("Physical Head sample coverage mismatch")
        for name in (
            "conditions",
            "origins",
            "sample_tasks",
            "sample_lineages",
            "sample_splits",
            "schedule",
            "normalizer",
            "review_only",
        ):
            setattr(self, name, getattr(self.base, name))

    def __len__(self):
        return len(self.base)

    def row(self, index):
        return self.base.row(index)

    def endpoint_info(self, index):
        from train_wam.training.endpoints import boundary_flags

        sid = self.schedule[index][1]
        with self.path.open() as stream:
            stream.seek(self.offsets[sid])
            supervision = json.loads(stream.readline())
        return boundary_flags(
            self.row(index), supervision["source_primitive_intervals"]
        )

    def __getitem__(self, index):
        sample = self.base[index]
        sid = self.base.schedule[index][1]
        with self.path.open() as stream:
            stream.seek(self.offsets[sid])
            row = json.loads(stream.readline())
        if row["sample_id"] != sid:
            raise ValueError("Physical Head target changed after indexing")
        if self.endpoint_tail_steps:
            from train_wam.training.endpoints import boundary_flags, endpoint_weights

            flags = boundary_flags(self.row(index), row["source_primitive_intervals"])
            # Proprio retains the source-valid mask when action endpoint holds
            # are supervised. Keep extra tail weighting on real source actions.
            sample["action_loss_weights"] = endpoint_weights(
                sample["proprio_is_pad"],
                flags,
                steps=self.endpoint_tail_steps,
                factor=self.endpoint_loss_weight,
            )
        return dict(
            sample,
            physical_head_target=torch.tensor(row["target"], dtype=torch.float32),
            physical_head_mask=torch.tensor(row["mask"], dtype=torch.bool),
        )
