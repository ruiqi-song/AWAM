"""Frozen local Qwen model loading for the RPent PydanticAI adapter."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from awam.contracts.common import ContractError, require

PLANNER_CAMERAS = ("head_camera", "left_camera", "right_camera")


@dataclass(frozen=True)
class InProcessQwenConfig:
    model_path: str
    max_new_tokens: int = 1024
    dtype: str = "bfloat16"
    device_map: str = "auto"
    local_files_only: bool = True
    do_sample: bool = False
    enable_thinking: bool = False
    camera_mode: str = "harnessvla_views"
    require_tool_call: bool = False

    def validate(self) -> "InProcessQwenConfig":
        path = Path(self.model_path).expanduser().resolve()
        require(path.is_dir(), f"Qwen model directory is missing: {path}")
        require(self.max_new_tokens > 0, "Qwen output budget must be positive")
        require(self.dtype in {"bfloat16", "float16", "float32"}, "unsupported Qwen dtype")
        require(self.device_map in {"auto", "cpu", "cuda", "cuda:0", "cuda:1",
                                    "awam_single_gpu_offload",
                                    "awam_two_gpu_sharded", "awam_three_gpu_sharded",
                                    "awam_four_gpu_sharded"}
                or (self.device_map.startswith("cuda:")
                    and self.device_map.removeprefix("cuda:").isdigit()),
                "unsupported Qwen device map")
        require(self.local_files_only is True, "formal HarnessWAM must use frozen local Qwen files")
        require(self.do_sample is False, "formal HarnessWAM Qwen decoding must be greedy")
        require(self.enable_thinking is False,
                "HarnessWAM requires direct non-thinking native tool-call output")
        require(self.camera_mode == "harnessvla_views",
                "unsupported Planner camera mode")
        return self


def _model_placement(device_map: str) -> dict[str, Any]:
    """Reserve activation headroom when AWAM models share the first GPU."""
    if device_map == "awam_single_gpu_offload":
        # One physical GPU also owns PrimitiveWAM and RoboDojo Isaac. Keep the
        # formal single-GPU allocation and offload Qwen weights to CPU rather
        # than silently changing the evaluation protocol to paired GPUs.
        return {"device_map": "auto", "max_memory": {0: "9GiB", "cpu": "64GiB"}}
    if device_map == "awam_four_gpu_sharded":
        return {"device_map": "auto", "max_memory": {
            0: "1GiB", 1: "25GiB", 2: "25GiB", 3: "50GiB"}}
    if device_map == "awam_three_gpu_sharded":
        return {"device_map": "auto", "max_memory": {
            0: "1GiB", 1: "35GiB", 2: "60GiB"}}
    if device_map == "awam_two_gpu_sharded":
        # GPU 0 also owns PrimitiveWAM/PHead and the Qwen input activations.
        # The former 35/65 split left too little peak-generation headroom on
        # long tasks such as stack_blocks_three.
        return {"device_map": "auto", "max_memory": {
            0: "15GiB", 1: "75GiB"}}
    return {"device_map": device_map}


class InProcessQwenAgent:
    """Frozen multimodal backend for native Agent messages and tool schemas.

    It renders and decodes tool calls but never executes a robot tool itself.
    """

    backend = "inprocess_transformers_qwen"

    def __init__(self, *, config: InProcessQwenConfig, model: Any = None, processor: Any = None):
        self.config = config.validate()
        if (model is None) != (processor is None):
            raise ContractError("model and processor must be injected together")
        self.model = model
        self.processor = processor

    def load(self) -> "InProcessQwenAgent":
        if self.model is not None:
            return self
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ContractError("transformers and torch are required for in-process Qwen") from exc
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.config.model_path, local_files_only=self.config.local_files_only,
            )
            placement = _model_placement(self.config.device_map)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.config.model_path,
                dtype=getattr(torch, self.config.dtype),
                **placement,
                local_files_only=self.config.local_files_only,
            )
            self.model.eval()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
        except Exception as exc:
            self.model = None
            self.processor = None
            raise ContractError(f"Qwen in-process load failure: {type(exc).__name__}: {exc}") from exc
        return self
