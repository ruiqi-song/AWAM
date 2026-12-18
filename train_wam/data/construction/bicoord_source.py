"""BiCoord native stage and motion evidence for current annotated data construction."""

import json

import numpy as np
from pathlib import Path
from train_wam.data.native_observation import open_native_hdf5
from train_wam.data.artifacts import sha256


def native(source):
    source = Path(source)
    stages_path = source.parent.parent / "stages" / f"{source.stem}.json"
    stages = json.loads(stages_path.read_text())
    with open_native_hdf5(str(source)) as handle:
        joints, poses = handle["joint_action/vector"][:], handle["endpose"][:]
        calibration = (
            handle["observation/head_camera/intrinsic_cv"][0],
            handle["observation/head_camera/extrinsic_cv"][0],
        )
    observations = observe(joints, poses)
    bounds, proof = phase_boundaries(stages, observations, len(joints))
    return {
        "stages": stages,
        "stages_path": str(stages_path.resolve()),
        "stages_sha256": sha256(stages_path),
        "joints": joints,
        "poses": poses,
        "calibration": calibration,
        "observations": observations,
        "bounds": bounds,
        "boundary_proofs": proof,
    }


POLICY = {
    "gripper_delta": 0.001,
    "tcp_motion_m": 0.0005,
    "joint_motion_rad": 0.002,
    "stable_frames": 3,
    "hold_min_frames": 20,
    "semantic_search_radius": 32,
    "status": "REVIEW_CANDIDATE_NOT_CALIBRATED",
}


def runs(mask):
    mask = np.asarray(mask, dtype=bool)
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def observe(joints, poses):
    if joints.shape != poses.shape or joints.ndim != 2 or joints.shape[1] != 14:
        raise ValueError("NATIVE_POSE_ACTION_SHAPE_MISMATCH")
    if not np.isfinite(joints).all() or not np.isfinite(poses).all():
        raise ValueError("NONFINITE_NATIVE_EVIDENCE")
    result = {}
    for arm, offset in [("left", 0), ("right", 7)]:
        grip = poses[:, offset + 6]
        delta = np.diff(grip, prepend=grip[0])
        events = []
        for kind, sign in [("close", -1), ("open", 1)]:
            for a, b in runs(delta * sign > POLICY["gripper_delta"]):
                events.append(
                    {
                        "kind": kind,
                        "start": a,
                        "end": b,
                        "before": float(grip[max(0, a - 1)]),
                        "after": float(grip[b]),
                    }
                )
        events.sort(key=lambda e: e["start"])
        tcp = np.linalg.norm(
            np.diff(
                poses[:, offset : offset + 3],
                axis=0,
                prepend=poses[:1, offset : offset + 3],
            ),
            axis=1,
        )
        dq = np.max(
            np.abs(
                np.diff(
                    joints[:, offset : offset + 6],
                    axis=0,
                    prepend=joints[:1, offset : offset + 6],
                )
            ),
            axis=1,
        )
        pauses = runs(
            (tcp < POLICY["tcp_motion_m"]) & (dq < POLICY["joint_motion_rad"])
        )
        displacement = np.diff(
            poses[:, offset : offset + 3],
            axis=0,
            prepend=poses[:1, offset : offset + 3],
        )
        translation_runs = [
            {"axis": axis, "direction": sign, "interval": [a, b]}
            for axis in range(3)
            for sign in (-1, 1)
            for a, b in runs(displacement[:, axis] * sign > POLICY["tcp_motion_m"])
            if b - a + 1 >= POLICY["stable_frames"]
        ]
        result[arm] = {
            "gripper": events,
            "pauses": [
                [a, b] for a, b in pauses if b - a + 1 >= POLICY["stable_frames"]
            ],
            "translation_runs": translation_runs,
            "tcp_delta_m": tcp.tolist(),
            "joint_delta_rad": dq.tolist(),
        }
    return result


def phase_boundaries(stages, observations, frames):
    """Locate semantic search regions on measured changes, recording ambiguity.

    Native stage endpoints are search hints. No endpoint is accepted without a
    measured gripper completion or joint/TCP pause, and no physical PASS is inferred.
    """
    boundaries, proofs = [0], []
    for index, stage in enumerate(stages[:-1]):
        seed = int(stage[1])
        candidates = []
        text = " ".join(stage[2:]).lower()
        kinds = []
        if any(w in text for w in ("pick", "grab", "grasp")):
            kinds.append("close")
        if any(w in text for w in ("place", "put ", "release", "open the hand")):
            kinds.append("open")
        semantic_events = []
        for arm, evidence in observations.items():
            for event in evidence["gripper"]:
                frame = event["end"] + 1
                if event["kind"] in kinds and boundaries[-1] < frame < frames:
                    semantic_events.append({"frame": frame, "arm": arm, "event": event})
                # A distant close must not truncate a genuine clearance/motion
                # phase merely because its semantic text says "pick up".
                radius = 16 if kinds == ["close"] else POLICY["semantic_search_radius"]
                if event["kind"] in kinds and abs(frame - seed) <= radius:
                    candidates.append({"frame": frame, "arm": arm, "event": event})
        candidates = [
            candidate
            for candidate in candidates
            if boundaries[-1] < candidate["frame"] < frames
        ]
        if candidates:
            # A dual-result phase waits for both stated results, including an
            # advance acquisition that finishes after the placed object releases.
            selected = max(candidates, key=lambda c: c["frame"])
        elif semantic_events:
            # Some BiCoord stage files contain a run of stale, nearly equal
            # frame hints.  Preserve semantic order by taking the next
            # measured matching gripper completion; never reuse a prior event
            # or accept the stale hint itself as evidence.
            candidates = semantic_events
            selected = min(candidates, key=lambda c: c["frame"])
        else:
            for arm, evidence in observations.items():
                for a, b in evidence["pauses"]:
                    for point in (a, b + 1):
                        if abs(point - seed) <= POLICY["semantic_search_radius"]:
                            candidates.append(
                                {"frame": point, "arm": arm, "pause": [a, b]}
                            )
                for motion in evidence["translation_runs"]:
                    point = motion["interval"][1] + 1
                    if abs(point - seed) <= POLICY["semantic_search_radius"]:
                        candidates.append(
                            {"frame": point, "arm": arm, "translation_run": motion}
                        )
            candidates = [
                candidate
                for candidate in candidates
                if boundaries[-1] < candidate["frame"] < frames
            ]
            if "shake" in text:
                # The last oscillation can turn into transport without a long
                # pause. Its upward stroke endpoint is an independently
                # measured alternative to the later pouring-position stop.
                endings = [
                    c
                    for c in candidates
                    if c.get("translation_run", {}).get("axis") == 2
                    and c["translation_run"]["direction"] == 1
                    and abs(c["frame"] - seed) <= 8
                ]
                if endings:
                    candidates = endings
            if not candidates:
                raise ValueError(f"NATIVE_STAGE_WITHOUT_MEASURED_BOUNDARY: {index}")
            selected = min(
                candidates, key=lambda c: (abs(c["frame"] - seed), c["frame"])
            )
        frame = selected["frame"]
        if not boundaries[-1] < frame < frames:
            raise ValueError(f"NATIVE_SEMANTIC_REGION_ORDER_CONFLICT: {index}")
        boundaries.append(frame)
        proofs.append(
            {
                "stage": index,
                "native_hint": seed,
                "selected": selected,
                "alternatives": candidates,
                "physical_completion": "UNKNOWN",
            }
        )
    return boundaries + [frames], proofs
