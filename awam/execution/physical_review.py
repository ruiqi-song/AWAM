"""Physical inference recording and optional Stage2 execution review."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable


@dataclass(frozen=True)
class PhysicalPrediction:
    invocation_id: str
    checkpoint_sha256: str
    success: float
    intermediate: float
    failure: float
    forbidden_collision: float | None = None
    interaction_formed: float | None = None
    source: str = "imagined_physical_head"

    def validate(self):
        if (
            not self.invocation_id
            or len(self.checkpoint_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.checkpoint_sha256)
            or self.source != "imagined_physical_head"
        ):
            raise ValueError(
                "Physical prediction requires invocation and model provenance"
            )
        values = (self.success, self.intermediate, self.failure)
        for value in (*values, self.forbidden_collision, self.interaction_formed):
            if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError("Physical probabilities must be finite and in [0,1]")
        if not math.isclose(sum(values), 1.0, abs_tol=1e-5):
            raise ValueError("Physical result triplet must sum to one")
        return self


class PhysicalReviewer:
    """Reject predicted failures; uncertain results return to RPent without motion.

    Intermediate is eligible: a 28-row chunk need not finish its Primitive.
    Untrained event dimensions must remain None, never a confident safe label.
    """

    def __init__(self, *, max_failure=0.4, max_collision=0.1, min_confidence=0.5):
        for value in (max_failure, max_collision, min_confidence):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Review thresholds must lie in [0,1]")
        self.max_failure, self.max_collision, self.min_confidence = (
            max_failure,
            max_collision,
            min_confidence,
        )

    def __call__(self, prediction: PhysicalPrediction):
        prediction.validate()
        if prediction.failure >= self.max_failure:
            decision = "reject"
        elif (
            prediction.forbidden_collision is not None
            and prediction.forbidden_collision >= self.max_collision
        ):
            decision = "reject"
        elif max(prediction.success, prediction.intermediate) < self.min_confidence:
            decision = "uncertain"
        else:
            decision = "pass"
        return {
            "decision": decision,
            "prediction": asdict(prediction),
            "evidence_kind": "prediction_not_observation",
            "replan_required": decision != "pass",
        }


class ReviewedPrimitiveExecutor:
    """Compose capture → imagine → review → execute the exact cached candidate.

    A rejected call consumes planning budget but performs zero environment steps.
    Controllers use the caller's separate controller route. A fresh call captures
    a fresh observation; rejected futures are never cached across RPent decisions.
    """

    def __init__(
        self,
        *,
        capture: Callable,
        imagine: Callable,
        execute_cached: Callable,
        reviewer=None,
        max_decisions=100,
        on_outcome=None,
        on_review=None,
    ):
        if type(max_decisions) is not int or max_decisions < 1:
            raise ValueError("Positive planning budget required")
        self.capture, self.imagine, self.execute_cached = (
            capture,
            imagine,
            execute_cached,
        )
        self.reviewer = reviewer or PhysicalReviewer()
        self.on_review = on_review
        self.max_decisions, self.decisions, self.on_outcome = (
            max_decisions,
            0,
            on_outcome,
        )

    def __call__(self, planned, **controller_lanes):
        if self.decisions >= self.max_decisions:
            return {
                "executed_rows": 0,
                "error": "physical_review_planning_budget_exhausted",
            }
        self.decisions += 1
        observation = self.capture()
        candidate, prediction = self.imagine(observation, planned)
        review = self.reviewer(prediction)
        if self.on_review is not None:
            self.on_review(planned, candidate, prediction, review)
        if review["decision"] != "pass":
            return {
                "executed_rows": 0,
                "dispatch_completed": False,
                "error": "physical_review_" + review["decision"],
                "physical_feedback": review,
            }
        # The backend executes this candidate directly: it must not resample.
        result = dict(self.execute_cached(candidate, planned, **controller_lanes))
        if controller_lanes.get("reset_arm") is not None:
            result["physical_review_scope"] = "wam_operation_only; reset_not_predicted"
        result["physical_feedback"] = review
        if self.on_outcome is not None:
            try:
                memory = self.on_outcome(planned, prediction, result)
            except Exception as exc:
                # Motion has already occurred. Preserve its result if learning fails.
                result["memory_update_error"] = type(exc).__name__
            else:
                if memory is not None:
                    result["memory_feedback"] = memory
        return result


def load_physical_head(checkpoint, *, expected_sha256, device="cpu"):
    """Load only a trained, hash-bound head. No random-head fallback."""
    import torch
    from awam.contracts.common import file_sha256
    from awam.execution.physical_head import (
        INPUT_CONTRACT,
        LABELS,
        PhysicalHead,
        validate_training_mask,
    )

    if file_sha256(checkpoint) != expected_sha256:
        raise ValueError("Physical Head checkpoint hash mismatch")
    # A joint checkpoint also contains billions of WAM parameters. Map it so
    # loading the small head does not materialize the unrelated tensors.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config = payload.get("physical_head_config", {})
    if config.get("input_contract") != INPUT_CONTRACT:
        raise ValueError(
            "Physical Head input contract mismatch: a video-only trained Head is required"
        )
    if (
        config.get("label_order") != list(LABELS)
        or "physical_head" not in payload
        or config.get("feature_source") != "native_training_forward_world_feature"
    ):
        raise ValueError("Unsupported Physical Head checkpoint feature/label contract")
    mask = validate_training_mask(config.get("training_mask"))
    head = PhysicalHead(
        input_dim=config.get("input_dim", 3072), hidden_dim=config["hidden_dim"]
    ).to(device)
    head.load_state_dict(payload["physical_head"], strict=True)
    if any(not torch.isfinite(value).all() for value in head.state_dict().values()):
        raise ValueError("Physical Head checkpoint contains nonfinite weights")
    head.eval().requires_grad_(False)
    head.training_mask = tuple(mask)
    head.checkpoint_sha256 = expected_sha256
    head.wam_checkpoint_sha256 = payload.get("base_wam_sha256", expected_sha256)
    head.action_checkpoint_sha256 = payload.get("action_checkpoint_sha256")
    return head, tuple(mask)


def load_stage2_manifest(directory, *, base_wam_sha256, frozen_revision=None):
    """One integrity contract shared by training resume and production loading."""
    import json
    from pathlib import Path
    from awam.contracts.common import file_sha256

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    files = {"action.pt", "physical_head.pt", "optimizer.pt", "critic.pt"}
    if (
        manifest.get("schema") != "awam-fpo-plus-plus-checkpoint/v2"
        or manifest.get("base_wam_sha256") != base_wam_sha256
        or type(manifest.get("policy_version")) is not int
        or manifest["policy_version"] < 1
        or manifest.get("advantage") != "temporal_GAE"
        or manifest.get("critic_required") is not True
        or (
            frozen_revision is not None
            and manifest.get("frozen_revision") != frozen_revision
        )
        or set(manifest.get("files_sha256", {})) != files
    ):
        raise ValueError("Complete paired Stage2 checkpoint/base required")
    for name, sha in manifest["files_sha256"].items():
        if file_sha256(directory / name) != sha:
            raise ValueError("Stage2 paired file hash mismatch: " + name)
    return manifest


def load_stage2_physical_head(directory, *, base_wam_sha256, device="cpu"):
    """Load the trained Head only, after checking the complete paired version."""
    from pathlib import Path

    directory = Path(directory)
    manifest = load_stage2_manifest(directory, base_wam_sha256=base_wam_sha256)
    head, mask = load_physical_head(
        directory / "physical_head.pt",
        expected_sha256=manifest["files_sha256"]["physical_head.pt"],
        device=device,
    )
    if (
        head.wam_checkpoint_sha256 != base_wam_sha256
        or head.action_checkpoint_sha256 != manifest["files_sha256"]["action.pt"]
    ):
        raise ValueError("Stage2 Physical Head/actor/base lineage mismatch")
    return head, mask, manifest


def physical_probabilities(logits, training_mask):
    """Decode a forecast, masking event dimensions that have not been trained."""
    import torch
    from awam.execution.physical_head import validate_training_mask

    training_mask = validate_training_mask(training_mask)
    if logits.shape != (1, 5) or not torch.isfinite(logits).all():
        raise ValueError("One finite five-dimensional Physical Head forecast required")
    result = logits.detach()[0, :3].softmax(-1).tolist()
    events = logits.detach()[0, 3:].sigmoid().tolist()
    return dict(
        success=result[0],
        intermediate=result[1],
        failure=result[2],
        forbidden_collision=events[0] if training_mask[3] else None,
        interaction_formed=events[1] if training_mask[4] else None,
    )


def predict_physical(
    head,
    world_feature,
    *,
    invocation_id,
    checkpoint_sha256,
    training_mask,
):
    """Decode supervised dimensions from the shared imagined video feature."""
    import torch

    if head.training or any(p.requires_grad for p in head.parameters()):
        raise ValueError("Inference Physical Head must be frozen and in eval mode")
    parameter = next(head.parameters())
    with torch.no_grad():
        logits = head(world_feature.to(parameter))
    return PhysicalPrediction(
        invocation_id,
        checkpoint_sha256,
        **physical_probabilities(logits, training_mask),
    ).validate()


def public_physical_feedback(value):
    """Whitelist predictions for RPent; never forward private simulator facts."""
    if not isinstance(value, dict) or value.get("decision") not in {
        "pass",
        "reject",
        "uncertain",
    }:
        raise ValueError("Invalid physical review feedback")
    prediction = PhysicalPrediction(**value["prediction"]).validate()
    decision = value["decision"]
    return {
        "decision": decision,
        "prediction": asdict(prediction),
        "evidence_kind": "prediction_not_observation",
        "replan_required": decision != "pass",
    }


class NativePhysicalImagination:
    """Read the official one-pass shared video feature without extra inference.

    execute_cached must send candidate['commands'][:28] directly to the existing
    executor and retain its normal posture, budget and observation contracts.
    """

    def __init__(self, native_policy, head, *, checkpoint_sha256, training_mask):
        if native_policy.action_infer_mode != "one_pass_future_cache":
            raise ValueError(
                "Physical review requires the official one_pass_future_cache path"
            )
        from awam.contracts.common import file_sha256

        checkpoint = getattr(native_policy, "checkpoint_path", None)
        if (
            checkpoint is None
            or getattr(head, "training_mask", None) != tuple(training_mask)
            or getattr(head, "checkpoint_sha256", None) != checkpoint_sha256
            or file_sha256(checkpoint) != getattr(head, "wam_checkpoint_sha256", None)
            or getattr(native_policy, "deployment_identity", {}).get(
                "action_checkpoint_sha256"
            )
            != getattr(head, "action_checkpoint_sha256", None)
        ):
            raise ValueError("Physical Head and native WAM checkpoint lineage mismatch")
        self.policy, self.head = native_policy, head
        self.checkpoint_sha256, self.training_mask = checkpoint_sha256, training_mask

    def __call__(self, observation, planned):
        import hashlib
        from copy import deepcopy
        import numpy as np
        from awam.contracts.common import canonical_hash

        observation = deepcopy(observation)
        instruction = planned.condition
        from awam.execution.physical_head import capture_video_feature

        with capture_video_feature(self.policy.model) as captured:
            commands = self.policy._infer_action_chunk(observation, instruction)
        if np.asarray(commands).shape != (32, 14) or not np.isfinite(commands).all():
            raise ValueError("Imagined commands must be finite [32,14]")
        world = captured.feature.detach().float().cpu()
        action = self.policy.last_normalized_action
        if world is None or action is None:
            raise ValueError(
                "Native inference did not return its exact rollout feature/action"
            )
        action = action.reshape(1, 32, 14)
        identity = canonical_hash(
            {
                "instruction": instruction,
                "world_sha256": hashlib.sha256(
                    world.detach().float().cpu().contiguous().numpy().tobytes()
                ).hexdigest(),
                "action_sha256": hashlib.sha256(
                    action.detach().float().cpu().contiguous().numpy().tobytes()
                ).hexdigest(),
            }
        )
        prediction = predict_physical(
            self.head,
            world,
            invocation_id=identity,
            checkpoint_sha256=self.checkpoint_sha256,
            training_mask=self.training_mask,
        )
        return {
            "commands": commands.copy(),
            "commands_sha256": canonical_hash(commands),
            "instruction": instruction,
            "observation_identity": observation_identity(observation),
            "observation": observation,
            "world_feature": world.clone(),
            "normalized_action": action.clone(),
            "invocation_id": identity,
        }, prediction


class PhysicalHeadDiagnosticPolicy:
    """Record each official one-pass action and head result without deciding execution.

    This Stage1 diagnostic returns the exact sampled commands regardless of
    predicted outcome. It never publishes prediction feedback or updates Memory.
    """

    def __init__(self, policy, head, output, *, checkpoint_sha256, training_mask):
        from pathlib import Path

        self.policy = policy
        self.imagine = NativePhysicalImagination(
            policy,
            head,
            checkpoint_sha256=checkpoint_sha256,
            training_mask=training_mask,
        )
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.calls = 0
        self.last_diagnostic = None

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def imagine_and_record(self, observation, planned, *, controls_execution=False):
        """Persist the same forecast in diagnostic and feedback modes."""
        import json
        import numpy as np
        from awam.contracts.common import file_sha256

        candidate, prediction = self.imagine(observation, planned)
        stem = f"chunk_{self.calls:05d}"
        arrays = self.output / (stem + ".npz")
        np.savez_compressed(
            arrays,
            commands=candidate["commands"],
            world_feature=candidate["world_feature"].detach().float().cpu().numpy(),
            normalized_action=candidate["normalized_action"]
            .detach()
            .float()
            .cpu()
            .numpy(),
        )
        record = {
            "call_index": self.calls,
            "instruction": planned.condition,
            "observation_identity": candidate["observation_identity"],
            "commands_sha256": candidate["commands_sha256"],
            "prediction": asdict(prediction),
            "prediction_controls_execution": controls_execution,
            "arrays": arrays.name,
            "arrays_sha256": file_sha256(arrays),
            "inference_mode": "one_pass_future_cache",
            "video_role": "shared_latent_only; no denoised video generated",
        }
        with (self.output / "predictions.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.last_diagnostic = record
        candidate["diagnostic"] = record
        self.calls += 1
        return candidate, prediction

    def _infer_action_chunk(self, observation, instruction):
        from types import SimpleNamespace

        candidate, _ = self.imagine_and_record(
            observation, SimpleNamespace(condition=instruction)
        )
        return candidate["commands"]


def public_memory_feedback(value):
    keys = (
        "source",
        "task",
        "instruction",
        "summary",
        "observation_ref",
        "observation_sha256",
    )
    if (
        not isinstance(value, dict)
        or value.get("source") != "observed_execution"
        or any(not isinstance(value.get(k), str) or not value[k].strip() for k in keys)
    ):
        raise ValueError("Memory refresh requires observed execution provenance")
    return {key: value[key] for key in keys}


def observation_identity(observation):
    from awam.contracts.common import canonical_hash
    from awam.execution.observation import CAMERAS, validate_native_observation

    state = validate_native_observation(observation)
    return canonical_hash(
        {
            "state": state,
            "rgb": {name: observation["observation"][name]["rgb"] for name in CAMERAS},
        }
    )


class ReviewedCandidatePolicy:
    """Single-use cached action adapter for the existing PrimitiveWAMExecutor."""

    def __init__(self, candidate):
        self.candidate = candidate
        self.last_diagnostic = candidate.get("diagnostic")

    def _infer_action_chunk(self, observation, instruction):
        from awam.contracts.common import canonical_hash

        candidate = self.candidate
        if (
            candidate.get("_consumed")
            or instruction != candidate["instruction"]
            or observation_identity(observation) != candidate["observation_identity"]
            or canonical_hash(candidate["commands"]) != candidate["commands_sha256"]
        ):
            raise ValueError(
                "Reviewed candidate was consumed, mutated or no longer matches current observation/instruction"
            )
        candidate["_consumed"] = True
        return candidate["commands"].copy()
