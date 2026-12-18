"""Native WAM observation validation and camera mosaics for review."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from awam.contracts.common import ContractError


CAMERAS = ("head_camera", "left_camera", "right_camera")
THREE_CAMERA_LAYOUT_ID = "wam-head-top-left-right-bottom-384x320-v1"


def compose_primitive_cameras(cameras):
    """BiCoord/real training and inference: one bilinear resize per camera."""
    import torch
    import torch.nn.functional as F
    if len(cameras) != 3 or any(value.ndim != 4 or value.shape[1] != 3 for value in cameras):
        raise ContractError('expected three [T,3,H,W] camera tensors')
    head, left, right = [F.interpolate(value, size=size, mode='bilinear', align_corners=False)
                         for value, size in zip(cameras, ((256, 320), (128, 160), (128, 160)))]
    return (torch.cat((head, torch.cat((left, right), dim=-1)), dim=-2)*2-1).permute(1,0,2,3).contiguous()


def _image_tensor(observation, compose, *, device, dtype):
    import torch
    cameras = []
    for key in CAMERAS:
        rgb = np.asarray(observation['observation'][key]['rgb'])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ContractError(f'{key}.rgb must be uint8 HxWx3')
        cameras.append(torch.from_numpy(rgb.copy()).permute(2,0,1).unsqueeze(0).float()/255)
    return compose(cameras)[:,0].unsqueeze(0).to(device=device, dtype=dtype)


def primitive_image_tensor(observation: dict, *, device, dtype):
    return _image_tensor(observation, compose_primitive_cameras, device=device, dtype=dtype)


def compose_robodojo_cameras(cameras):
    """Native RoboDojo training pixels: resize to 240x320, then camera layout."""
    import torch
    import torch.nn.functional as F
    if len(cameras) != 3 or any(value.ndim != 4 or value.shape[1] != 3 for value in cameras):
        raise ContractError('expected three [T,3,H,W] camera tensors')
    resized = [F.interpolate(value, size=(240, 320), mode='bilinear',
                             align_corners=False, antialias=True) for value in cameras]
    head, left, right = [F.interpolate(value, size=size, mode='bilinear',
                                     align_corners=False, antialias=True)
                         for value, size in zip(resized, ((256,320),(128,160),(128,160)))]
    return (torch.cat((head, torch.cat((left,right), dim=-1)), dim=-2)*2-1).permute(1,0,2,3).contiguous()


def robodojo_image_tensor(observation, *, device, dtype):
    """Match native RoboDojo training without changing other benchmarks' codec."""
    return _image_tensor(observation, compose_robodojo_cameras, device=device, dtype=dtype)


def build_three_camera_mosaic(head: np.ndarray, left: np.ndarray,
                              right: np.ndarray) -> np.ndarray:
    """Render the head-top, wrists-bottom layout for review using PIL.

    Training and native inference retain their own tensor interpolation.
    """
    def resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        value = np.asarray(image, dtype=np.uint8)
        if value.ndim != 3 or value.shape[-1] != 3:
            raise ContractError(f"camera RGB must be [H,W,3], got {value.shape}")
        return np.asarray(Image.fromarray(value).resize(
            size, resample=Image.Resampling.BILINEAR), dtype=np.uint8)
    head_image = resize(head, (320, 256))
    bottom = np.concatenate([resize(left, (160, 128)),
                             resize(right, (160, 128))], axis=1)
    result = np.concatenate([head_image, bottom], axis=0)
    if result.shape != (384, 320, 3):
        raise ContractError(f"WAM mosaic must be [384,320,3], got {result.shape}")
    return result


def validate_native_observation(observation: Any) -> np.ndarray:
    """Validate the exact three-camera/14-D codec consumed by the frozen WAM."""
    if not isinstance(observation, dict) or not isinstance(observation.get("observation"), dict):
        raise ContractError("PrimitiveWAM observation mapping is missing")
    camera_root = observation["observation"]
    for camera in ("head_camera", "left_camera", "right_camera"):
        try:
            rgb = np.asarray(camera_root[camera]["rgb"])
        except (KeyError, TypeError) as exc:
            raise ContractError(f"PrimitiveWAM requires {camera}.rgb") from exc
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ContractError(f"{camera}.rgb must be uint8 HxWx3")
    try:
        proprio = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("PrimitiveWAM requires joint_action.vector") from exc
    if proprio.shape != (14,) or not np.isfinite(proprio).all():
        raise ContractError("PrimitiveWAM proprioception must be finite [14]")
    return proprio
