"""Native video/action SFT plus annotation-masked Physical Head supervision."""

from __future__ import annotations
import math
import torch
from torch import nn
from awam.execution.physical_head import (
    INPUT_CONTRACT,
    LABELS,
    ANNOTATION_TRAINING_MASK as TRAINING_ENABLED,
    PhysicalHead,
    masked_physical_head_loss,
)


class JointPhysicalHeadModel(nn.Module):
    """One native differentiable forward; WAM deployment methods stay available."""

    def __init__(self, wam, hidden_dim=256, loss_weight=1.0):
        super().__init__()
        if not math.isfinite(loss_weight) or loss_weight <= 0:
            raise ValueError("joint training requires finite positive head weight")
        self.wam = wam
        self.loss_weight = float(loss_weight)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.physical_head = PhysicalHead(hidden_dim=hidden_dim).to(
                device=wam.device, dtype=torch.float32
            )

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("wam"), name)

    def training_loss(self, sample, **kwargs):
        target, mask = sample["physical_head_target"], sample["physical_head_mask"]
        if mask[:, 3:].any():
            raise ValueError("event labels are not trainable under the current policy")
        native = {
            k: v
            for k, v in sample.items()
            if not k.startswith("physical_head_") and k != "action_loss_weights"
        }
        loss, details, aux = self.wam.training_loss(native, return_aux=True, **kwargs)
        if "action_loss_weights" in sample:
            from train_wam.training.endpoints import action_loss_increment

            increment = self.wam.loss_lambda_action * action_loss_increment(
                aux, sample["action_loss_weights"]
            )
            details = {
                **details,
                "loss_action_unweighted": details["loss_action"],
                "loss_action_endpoint_increment": float(increment.detach()),
                "loss_action": details["loss_action"] + float(increment.detach()),
            }
            loss = loss + increment
        dtype = next(self.physical_head.parameters()).dtype
        logits = self.physical_head(aux["world_feature"].to(dtype))
        physical, metrics = masked_physical_head_loss(logits, target, mask)
        total = loss + self.loss_weight * physical
        return total, {
            **details,
            **metrics,
            "loss_native": float(loss.detach()),
            "loss_physical_head": float((self.loss_weight * physical).detach()),
            "physical_head_collision_supervised": int(mask[:, 3].sum()),
            "physical_head_interaction_supervised": int(mask[:, 4].sum()),
        }

    def forward(self, sample):
        return self.training_loss(sample)

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "proprio_encoder": self.proprio_encoder.state_dict(),
            "physical_head": self.physical_head.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "joint_schema": "wam-physical-head/v1",
            "physical_head_config": {
                "label_order": list(LABELS),
                "training_mask": list(TRAINING_ENABLED),
                "hidden_dim": self.physical_head.network[1].out_features,
                "gradient_mode": "joint_video",
                "loss_weight": self.loss_weight,
                "feature_source": "native_training_forward_world_feature",
                "input_contract": INPUT_CONTRACT,
            },
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        # Reject semantic mismatches before the native loader changes any WAM
        # tensors. A plain parent WAM intentionally initializes a fresh head.
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.validate_head_checkpoint(saved)
        modules = {"mot": self.mot, "proprio_encoder": self.proprio_encoder}
        if "physical_head" in saved:
            modules["physical_head"] = self.physical_head
        for name, module in modules.items():
            expected, found = module.state_dict(), saved.get(name, {})
            if (
                not isinstance(found, dict)
                or set(expected) != set(found)
                or any(
                    not isinstance(found[k], torch.Tensor)
                    or expected[k].shape != found[k].shape
                    or not torch.isfinite(found[k]).all()
                    for k in expected
                )
            ):
                raise ValueError(f"joint WAM checkpoint tensor mismatch: {name}")
        for name, module in modules.items():
            module.load_state_dict(saved[name], strict=True)
        if optimizer is not None and "optimizer" in saved:
            optimizer.load_state_dict(saved["optimizer"])
        return saved

    def validate_head_checkpoint(self, payload):
        if "physical_head" not in payload:
            return
        if payload.get("joint_schema") != "wam-physical-head/v1":
            raise ValueError("Physical Head checkpoint schema mismatch")
        config = payload.get("physical_head_config", {})
        expected = {
            "label_order": list(LABELS),
            "training_mask": list(TRAINING_ENABLED),
            "hidden_dim": self.physical_head.network[1].out_features,
            "gradient_mode": "joint_video",
            "feature_source": "native_training_forward_world_feature",
            "input_contract": INPUT_CONTRACT,
        }
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Physical Head checkpoint supervision/architecture mismatch"
            )
        state = self.physical_head.state_dict()
        found = payload["physical_head"]
        if (
            not isinstance(found, dict)
            or set(state) != set(found)
            or any(
                not isinstance(found[k], torch.Tensor)
                or state[k].shape != found[k].shape
                or not torch.isfinite(found[k]).all()
                for k in state
            )
        ):
            raise ValueError("Physical Head checkpoint tensor mismatch")


def create_joint_wam(
    physical_head_hidden_dim=256, physical_head_loss_weight=1.0, **kwargs
):
    from wam.runtime import create_wam

    return JointPhysicalHeadModel(
        create_wam(**kwargs), physical_head_hidden_dim, physical_head_loss_weight
    )
