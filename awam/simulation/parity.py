"""BiCoord source-native replay capture and parity helpers.

The trusted replay input is the saved dense planner trajectory in `_traj_data`.
HDF5 joint actions are reference observations, not commands to be re-interpolated.
"""

from __future__ import annotations

import numpy as np

REPLAY_SCHEMA = "bicoord-source-native-replay-v1"


def _parity_result(source, replay, absolute, *, max_abs_tolerance):
    maximum = float(absolute.max()) if absolute.size else 0.0
    return {
        "shape_match": True,
        "source_shape": list(source.shape),
        "replay_shape": list(replay.shape),
        "mean_abs": float(absolute.mean()) if absolute.size else 0.0,
        "max_abs": maximum,
        "passed": maximum <= max_abs_tolerance,
        "max_abs_tolerance": float(max_abs_tolerance),
    }


def compare_replay_arrays(
    source: np.ndarray, replay: np.ndarray, *, max_abs_tolerance: float
) -> dict:
    source = np.asarray(source, dtype=np.float64)
    replay = np.asarray(replay, dtype=np.float64)
    shape_match = source.shape == replay.shape
    if not shape_match:
        return {
            "shape_match": False,
            "source_shape": list(source.shape),
            "replay_shape": list(replay.shape),
            "mean_abs": None,
            "max_abs": None,
            "passed": False,
            "max_abs_tolerance": float(max_abs_tolerance),
        }
    absolute = np.abs(source - replay)
    return _parity_result(source, replay, absolute, max_abs_tolerance=max_abs_tolerance)


def compare_replay_endpose(
    source: np.ndarray, replay: np.ndarray, *, max_abs_tolerance: float
) -> dict:
    """Compare xyz/RPY/gripper while respecting equivalent Euler branches."""
    source = np.asarray(source, dtype=np.float64)
    replay = np.asarray(replay, dtype=np.float64)
    if source.shape != replay.shape:
        return compare_replay_arrays(
            source, replay, max_abs_tolerance=max_abs_tolerance
        )
    delta = replay - source
    # [left xyz, left rpy, left gripper, right xyz, right rpy, right gripper]
    angular_dimensions = (3, 4, 5, 10, 11, 12)
    delta[..., angular_dimensions] = np.arctan2(
        np.sin(delta[..., angular_dimensions]), np.cos(delta[..., angular_dimensions])
    )
    absolute = np.abs(delta)
    result = _parity_result(
        source, replay, absolute, max_abs_tolerance=max_abs_tolerance
    )
    result.update(
        angular_distance="wrapped_to_minus_pi_pi",
        angular_dimensions=list(angular_dimensions),
    )
    return result


def parity_status(
    joint: dict, endpose: dict, *, runtime_error: str | None = None
) -> str:
    if runtime_error:
        return "RUNTIME_FAILURE"
    if joint["passed"] and endpose["passed"]:
        return "EXACT_REPLAY"
    return "REPLAY_MISMATCH"
