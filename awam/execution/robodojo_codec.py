"""Lossless RoboDojo joint-command conversions, independent of training code.

WAM uses [left arm 6, left gripper, right arm 6, right gripper]. RPent's
flat interface uses [left arm 6, right arm 6, left gripper, right gripper].
Values retain their native units: absolute joint radians and gripper commands
(zero closed, one open). Conversion neither clamps nor changes joint semantics.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from awam.execution.codec import DatasetContractError


NATIVE_KEYS = (
    "left_arm_joint_state", "left_ee_joint_state",
    "right_arm_joint_state", "right_ee_joint_state",
)
NATIVE_WIDTHS = (6, 1, 6, 1)
WAM_TO_RPENT = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13)
RPENT_TO_WAM = tuple(int(index) for index in np.argsort(WAM_TO_RPENT))


def _vector(value: object) -> np.ndarray:
    result = np.asarray(value)
    if (result.ndim < 1 or result.shape[-1] != 14
            or not np.issubdtype(result.dtype, np.number)
            or not np.isfinite(result).all()):
        raise DatasetContractError("RoboDojo command must be finite with trailing dimension 14")
    return result


def wam_to_rpent_action(value: object) -> np.ndarray:
    """Reorder one command or a batch to the RPent flat-vector interface."""
    return _vector(value)[..., WAM_TO_RPENT].copy()


def rpent_to_wam_action(value: object) -> np.ndarray:
    """Inverse of :func:`wam_to_rpent_action`, without numerical changes."""
    return _vector(value)[..., RPENT_TO_WAM].copy()


def wam_to_native_action(value: object) -> dict[str, np.ndarray]:
    """Construct the native singular-key action dictionary for one command."""
    command = _vector(value)
    if command.shape != (14,):
        raise DatasetContractError("native RoboDojo action requires exactly one 14-D command")
    return dict(zip(NATIVE_KEYS, (part.copy() for part in np.split(command, (6, 7, 13)))))


def native_to_wam(value: Mapping[str, object]) -> np.ndarray:
    """Extract the native observation's ``state`` or an action dictionary.

    The gripper state must already follow RoboDojo's command-valued state
    convention. Measured finger joint positions cannot be substituted here.
    """
    state = value.get("state", value)
    if not isinstance(state, Mapping):
        raise DatasetContractError("RoboDojo native state must be a mapping")
    parts = []
    for name, width in zip(NATIVE_KEYS, NATIVE_WIDTHS):
        if name not in state:
            raise DatasetContractError(f"missing native RoboDojo state: {name}")
        part = np.asarray(state[name])
        if width == 1 and part.ndim == 0:
            part = part.reshape(1)
        if part.shape != (width,):
            raise DatasetContractError(f"native RoboDojo {name} must have shape ({width},)")
        parts.append(part)
    return _vector(np.concatenate(parts)).copy()
