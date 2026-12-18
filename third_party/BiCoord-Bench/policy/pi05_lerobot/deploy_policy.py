"""BiCoord official-evaluator adapter for LeRobot PI0.5 checkpoints."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import lerobot.policies  # noqa: F401 - register PI05 config
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors


class LeRobotPI05:
    def __init__(self, checkpoint: str | Path, action_horizon: int | None = None):
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not (checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(f"PI0.5 checkpoint is incomplete: {checkpoint}")
        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.device = "cuda"
        config.gradient_checkpointing = False
        self.policy = PI05Policy.from_pretrained(
            checkpoint, config=config, local_files_only=True
        ).eval()
        overrides = {"device_processor": {"device": "cuda"}}
        local_tokenizer = checkpoint / "paligemma_tokenizer"
        if local_tokenizer.is_dir():
            overrides["tokenizer_processor"] = {"tokenizer_name": str(local_tokenizer)}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=checkpoint,
            preprocessor_overrides=overrides,
        )
        # ``chunk_size`` is the number of actions predicted by the flow model,
        # while ``n_action_steps`` is the number that may be executed before a
        # fresh observation is required.  Executing the whole predicted chunk
        # silently violates the checkpoint's closed-loop deployment contract.
        configured_horizon = int(config.n_action_steps)
        requested_horizon = configured_horizon if action_horizon is None else int(action_horizon)
        if requested_horizon < 1:
            raise ValueError(f"action_horizon must be positive, got {requested_horizon}")
        self.action_horizon = min(requested_horizon, configured_horizon, int(config.chunk_size))
        self.configured_action_horizon = configured_horizon

    def infer(self, observation: dict) -> np.ndarray:
        images = observation["observation"]
        batch = {
            "observation.images.cam_high": self._image(images["head_camera"]["rgb"]),
            "observation.images.cam_left_wrist": self._image(images["left_camera"]["rgb"]),
            "observation.images.cam_right_wrist": self._image(images["right_camera"]["rgb"]),
            "observation.state": torch.as_tensor(
                observation["joint_action"]["vector"], dtype=torch.float32
            ).unsqueeze(0),
            "task": [observation["instruction"]],
        }
        batch = self.preprocessor(batch)
        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(batch)
            actions = self.postprocessor(actions)
        return actions[0, : self.action_horizon, :14].detach().cpu().numpy()

    @staticmethod
    def _image(image: np.ndarray) -> torch.Tensor:
        array = np.asarray(image)
        if array.dtype != np.uint8:
            raise TypeError(f"expected uint8 camera image, got {array.dtype}")
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255).unsqueeze(0)

    def reset(self) -> None:
        self.policy.reset()


def get_model(usr_args):
    checkpoint = usr_args.get("checkpoint_path") or os.environ.get("PI05_CHECKPOINT")
    if not checkpoint:
        raise ValueError("checkpoint_path is required")
    requested = usr_args.get("pi0_step")
    return LeRobotPI05(checkpoint, None if requested is None else int(requested))


def eval(task_env, model: LeRobotPI05, observation):
    payload = dict(observation)
    payload["instruction"] = task_env.get_instruction()
    for action in model.infer(payload):
        task_env.take_action(action)
        if task_env.eval_success or task_env.take_action_cnt >= task_env.step_lim:
            break


def reset_model(model: LeRobotPI05):
    model.reset()
