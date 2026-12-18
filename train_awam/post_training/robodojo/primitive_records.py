"""Real AWAM-prefix Primitive contexts, following the certified reconstruction design.

The backend owns a FRESH native world, exact source query/render scheduling and
physical/contact capture. This module never writes exported state into physics.
Source prefix/reference actions are reconstruction evidence, never RL samples.
"""

import json
from functools import lru_cache
from pathlib import Path
import numpy as np

from awam.contracts.common import file_sha256
from train_awam.post_training.run_artifacts import write_json

METHOD = "native_awam_prefix/v1"
ORIGIN = "real AWAM executed commands; not expert trajectories"
CAMERAS = ("head_camera", "left_camera", "right_camera")
RGB_GATING_METRICS = ("mae", "p99", "tile_mae")


@lru_cache(maxsize=None)
def declared_task_attributes(task_type):
    """Capture task-owned queues/counters as well as shared reward state.

    Interactive official tasks keep opponent trajectories and progress outside
    the reward manager. Discover their authored fields rather than maintaining
    an allowlist which silently omits new task state. Unserializable values
    are rejected by the native capture boundary instead of dropped.
    """
    import ast
    import inspect
    import textwrap

    names = set()
    for base in task_type.__mro__:
        if ".tasks." not in base.__module__:
            continue
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(base)))):
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for field in ast.walk(target):
                    if (
                        isinstance(field, ast.Attribute)
                        and isinstance(field.value, ast.Name)
                        and field.value.id == "self"
                    ):
                        names.add(field.attr)
    return tuple(sorted(names - {"reward_manager", "step_lim"}))


def _identity(identity):
    required = (
        "task",
        "scene_seed",
        "split",
        "source_lineage_id",
        "wam_checkpoint_sha256",
        "normalization_sha256",
        "memory_manifest_sha256",
        "simulator_identity_sha256",
        "action_origin",
    )
    if (
        any(k not in identity for k in required)
        or identity["action_origin"] != ORIGIN
        or identity["split"] not in ("train", "development")
        or not identity["source_lineage_id"]
        or type(identity["scene_seed"]) is not int
    ):
        raise ValueError(
            "Real AWAM origin, source lineage, split and scene seed required"
        )
    for key in required:
        if key.endswith("_sha256") and (
            not isinstance(identity[key], str)
            or len(identity[key]) != 64
            or any(c not in "0123456789abcdef" for c in identity[key])
        ):
            raise ValueError("Invalid source identity hash: " + key)


def _commands(value):
    array = np.asarray(value)
    if (
        array.ndim != 2
        or array.shape[1] != 14
        or array.dtype not in (np.float32, np.float64)
        or not np.isfinite(array).all()
    ):
        raise ValueError("Finite original float32/float64[N,14] commands required")
    return array


def _primitive_group(composition):
    from awam.contracts.robodojo import REQUIRED

    if (
        not isinstance(composition, dict)
        or not composition
        or set(composition) - {"left", "right", "dual_arm"}
        or ("dual_arm" in composition and len(composition) != 1)
    ):
        raise ValueError("Actual recorded Primitive composition required")
    operations = set()
    for lane in composition.values():
        if lane is None:
            continue
        if not isinstance(lane, dict):
            raise ValueError("Invalid recorded arm lane")
        name = lane.get("primitive")
        if name in ("Reset", "Recover", "Observe", "inactive"):
            continue
        name = "Place" if name == "place_precise" else name
        if name not in REQUIRED:
            raise ValueError("Unknown source Primitive")
        operations.add(name)
    if not operations:
        raise ValueError("Controller-only boundaries are not actor-training contexts")
    return tuple(sorted(operations))


def _events(events, rows):
    """Preserve repeated reads/checks and reject gaps or post-hoc schedules."""
    cursor = 0
    for event in events:
        kind = event.get("type")
        if kind == "command":
            if type(event.get("index")) is not int or event["index"] != cursor:
                raise ValueError("Noncontiguous AWAM prefix")
            cursor += 1
        elif kind == "rebind":
            if not isinstance(event.get("binding"), dict) or not event["binding"]:
                raise ValueError("Explicit source operation binding required")
        elif kind not in ("observe", "check", "state"):
            raise ValueError("Unknown native reconstruction event")
        if type(event.get("after")) is not int or event["after"] != cursor:
            raise ValueError("Source observation/check schedule differs from commands")
    if cursor != rows:
        raise ValueError("Unrecorded physical commands in prefix")


def _validate_state(state, rows):
    if state.get("unverified_fields"):
        raise ValueError(
            "Unverified native state: " + ", ".join(state["unverified_fields"])
        )
    required = (
        "body_poses",
        "body_velocities",
        "joints",
        "robot_velocity",
        "contacts",
        "task_state",
    )
    if any(key not in state for key in required):
        raise ValueError("Incomplete physical/contact/task boundary state")
    if type(state.get("action_rows")) is not int or state["action_rows"] != rows:
        raise ValueError("Boundary native counter differs from prefix")
    poses, velocities = state["body_poses"], state["body_velocities"]
    # A missing positive sensor witness is not missing rigid-body dynamics.
    # Retain its explicit quality flag and raw readbacks for reconstruction;
    # collision/interaction labels still require their independent GT evidence.
    if (
        not isinstance(poses, dict)
        or not poses
        or set(poses) != set(velocities)
        or type(state.get("contact_observable")) is not bool
    ):
        raise ValueError(
            "Complete body dynamics and an explicit contact observability flag required"
        )
    for name in poses:
        for value, shape in (
            (poses[name], (7,)),
            (velocities[name], (6,)),
            (state["joints"], (14,)),
        ):
            array = np.asarray(value)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError("Invalid measured body/joint state")


def _save_observation(values, prefix, observation):
    state = np.asarray(observation["joint_action"]["vector"])
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Invalid boundary proprioception")
    values[prefix + "proprio"] = state.copy()
    for key in CAMERAS:
        image = np.asarray(observation["observation"][key]["rgb"])
        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[-1] != 3
            or min(image.shape[:2]) < 1
        ):
            raise ValueError("Synchronized native uint8 RGB required")
        values[prefix + key] = image.copy()


def write_record(
    directory,
    *,
    identity,
    instruction,
    composition,
    prefix_commands,
    prefix_events,
    boundary_state,
    boundary_observation,
    reference_commands,
    reference_events,
    reference_state,
    reference_observation,
    max_prefix_rows,
):
    """Materialize one immutable actual boundary and one actual continuation."""
    _identity(identity)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Complete Primitive instruction required")
    _primitive_group(composition)
    prefix, reference = _commands(prefix_commands), _commands(reference_commands)
    if (
        type(max_prefix_rows) is not int
        or max_prefix_rows < 0
        or len(prefix) > max_prefix_rows
        or not 1 <= len(reference) <= 28
    ):
        raise ValueError("Explicit bounded prefix and actual continuation required")
    _events(prefix_events, len(prefix))
    _events(reference_events, len(reference))
    _validate_state(boundary_state, len(prefix))
    _validate_state(reference_state, len(prefix) + len(reference))
    values = dict(prefix_commands=prefix.copy(), reference_commands=reference.copy())
    _save_observation(values, "boundary_", boundary_observation)
    _save_observation(values, "reference_", reference_observation)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    arrays = directory / "arrays.npz"
    np.savez_compressed(arrays, **values)
    record = dict(
        schema="robodojo-primitive-prefix-record/v1",
        method=METHOD,
        identity=identity,
        instruction=instruction,
        composition=composition,
        max_prefix_rows=max_prefix_rows,
        prefix_rows=len(prefix),
        prefix_events=prefix_events,
        reference_events=reference_events,
        boundary_state=boundary_state,
        reference_state=reference_state,
        arrays_sha256=file_sha256(arrays),
        training_eligible=False,
    )
    write_json(directory / "record.json", record)
    return directory / "record.json"


def load_record(path, *, split="train"):
    path = Path(path)
    record = json.loads(path.read_text())
    _identity(record.get("identity", {}))
    _primitive_group(record.get("composition"))
    if (
        record.get("schema") != "robodojo-primitive-prefix-record/v1"
        or record.get("method") != METHOD
        or record["identity"]["split"] != split
        or split not in ("train", "development")
        or record["identity"]["action_origin"] != ORIGIN
    ):
        raise ValueError("Prefix record method/origin/split mismatch")
    arrays_path = path.parent / "arrays.npz"
    if file_sha256(arrays_path) != record["arrays_sha256"]:
        raise ValueError("Prefix arrays hash mismatch")
    with np.load(arrays_path, allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    if file_sha256(arrays_path) != record["arrays_sha256"]:
        raise ValueError("Prefix arrays changed while loading")
    prefix, reference = _commands(arrays["prefix_commands"]), _commands(
        arrays["reference_commands"]
    )
    if (
        type(record.get("max_prefix_rows")) is not int
        or record["max_prefix_rows"] < 0
        or len(prefix) != record["prefix_rows"]
        or len(prefix) > record["max_prefix_rows"]
        or not 1 <= len(reference) <= 28
    ):
        raise ValueError("Prefix exceeds its recorded bound")
    _events(record["prefix_events"], len(prefix))
    _events(record["reference_events"], len(reference))
    _validate_state(record["boundary_state"], len(prefix))
    _validate_state(record["reference_state"], len(prefix) + len(reference))
    return record, arrays


def _compare(expected, actual, tolerance, path="state"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise ValueError("Boundary schema mismatch: " + path)
        for key in expected:
            _compare(expected[key], actual[key], tolerance, path + "/" + key)
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple, np.ndarray)) or len(expected) != len(
            actual
        ):
            raise ValueError("Boundary sequence mismatch: " + path)
        for index, (a, b) in enumerate(zip(expected, actual)):
            _compare(a, b, tolerance, path + f"/{index}")
    elif isinstance(expected, (str, bool)) or expected is None:
        if type(expected) is not type(actual) or expected != actual:
            raise ValueError("Boundary identity mismatch: " + path)
    elif isinstance(expected, (int, np.integer)):
        if (
            isinstance(actual, (bool, np.bool_))
            or not isinstance(actual, (int, np.integer))
            or expected != actual
        ):
            raise ValueError("Native integer counter/flag mismatch: " + path)
    else:
        a, b = np.asarray(expected), np.asarray(actual)
        if (
            a.shape != b.shape
            or not np.issubdtype(a.dtype, np.number)
            or not np.issubdtype(b.dtype, np.number)
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or not np.allclose(a, b, atol=tolerance, rtol=0)
        ):
            raise ValueError("Physical/contact boundary mismatch: " + path)


def rgb_distance(first, second):
    """Fixed sensor metrics; thresholds come only from independent static frames."""
    first, second = np.asarray(first), np.asarray(second)
    if (
        first.dtype != np.uint8
        or second.dtype != np.uint8
        or first.shape != second.shape
    ):
        raise ValueError("Native camera format/shape changed")
    delta = np.abs(first.astype(np.float32) - second.astype(np.float32))
    if delta.ndim != 3 or delta.shape[-1] != 3 or not delta.size:
        raise ValueError("Native RGB image required")
    tiles = [
        float(delta[y : y + 32, x : x + 32].mean())
        for y in range(0, delta.shape[0], 32)
        for x in range(0, delta.shape[1], 32)
    ]
    return dict(
        mae=float(delta.mean()),
        p99=float(np.quantile(delta, 0.99)),
        maximum=float(delta.max()),
        tile_mae=max(tiles),
    )


def write_rgb_calibration(
    path, frames, *, factory, static_state, collection_protocol=None
):
    """Twelve or more held-physics observations, collected before Record checks."""
    if len(frames) < 12 or "camera_geometry" not in static_state:
        raise ValueError(
            "Independent static native frames and camera geometry required"
        )
    limits = {}
    arrays = {}
    for camera in CAMERAS:
        arrays[camera] = np.stack([f["observation"][camera]["rgb"] for f in frames])
        pairs = [
            rgb_distance(arrays[camera][i], arrays[camera][j])
            for i in range(len(frames))
            for j in range(i)
        ]
        limits[camera] = {key: max(p[key] for p in pairs) for key in pairs[0]}
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    archive = path.with_suffix(".npz")
    if archive.exists():
        raise FileExistsError(archive)
    np.savez_compressed(archive, **arrays)
    result = dict(
        schema="robodojo-static-rgb-noise/v1",
        frames=len(frames),
        simulator_identity_sha256=factory.simulator_identity_sha256,
        source_hashes=factory.source_hashes,
        render_profile=factory.render_profile,
        static_state=static_state,
        arrays_sha256=file_sha256(archive),
        limits=limits,
        gating_metrics=list(RGB_GATING_METRICS),
        native_process=True,
        optimizer_steps=0,
    )
    if collection_protocol is not None:
        result["collection_protocol"] = collection_protocol
    write_json(path, result)
    return result


@lru_cache(maxsize=16)
def _calibration_limits(archive, archive_sha256):
    """Recompute once per immutable archive; every caller still hashes its bytes."""
    result = {}
    with np.load(archive, allow_pickle=False) as data:
        for camera in CAMERAS:
            frames = data[camera]
            if len(frames) < 12:
                raise ValueError("Insufficient calibration frames")
            pairs = [
                rgb_distance(frames[i], frames[j])
                for i in range(len(frames))
                for j in range(i)
            ]
            result[camera] = (
                len(frames),
                {key: max(p[key] for p in pairs) for key in pairs[0]},
            )
    if file_sha256(archive) != archive_sha256:
        raise ValueError("Calibration archive changed during verification")
    return result


def load_rgb_calibration(path, factory):
    path = Path(path)
    result = json.loads(path.read_text())
    if (
        result.get("schema") != "robodojo-static-rgb-noise/v1"
        or result.get("simulator_identity_sha256") != factory.simulator_identity_sha256
        or result.get("source_hashes") != factory.source_hashes
        or result.get("render_profile") != factory.render_profile
        or result.get("gating_metrics") != list(RGB_GATING_METRICS)
        or result.get("native_process") is not True
        or result.get("optimizer_steps") != 0
        or "camera_geometry" not in result.get("static_state", {})
        or file_sha256(path.with_suffix(".npz")) != result.get("arrays_sha256")
    ):
        raise ValueError("Independent native RGB calibration identity/hash mismatch")
    limits = _calibration_limits(
        str(path.with_suffix(".npz").resolve()), result["arrays_sha256"]
    )
    for camera, (count, expected) in limits.items():
        if count != result["frames"]:
            raise ValueError("Calibration frame count changed")
        if expected != result["limits"][camera]:
            raise ValueError("RGB calibration limits were changed")
    return result


def _observe_equal(arrays, prefix, observation, tolerance, rgb_noise=None):
    _compare(
        arrays[prefix + "proprio"],
        observation["joint_action"]["vector"],
        tolerance,
        "proprio",
    )
    for camera in CAMERAS:
        actual = observation["observation"][camera]["rgb"]
        if rgb_noise is None:
            if not np.array_equal(arrays[prefix + camera], actual):
                raise ValueError("Live boundary RGB mismatch: " + camera)
        else:
            metrics = rgb_distance(arrays[prefix + camera], actual)
            # Finite-sample pixel maxima are diagnostics, not a bound on a
            # stochastic renderer. Use robust/global AND spatial noise gates.
            if any(
                metrics[key] > rgb_noise["limits"][camera][key]
                for key in RGB_GATING_METRICS
            ):
                raise ValueError(
                    "Live RGB exceeds independent noise range: "
                    + camera
                    + " "
                    + str(metrics)
                )


def replay_events(backend, commands, events, *, start_rows):
    # Native get_obs advances rendering. Return actual journal reads so parity
    # does not append unrecorded captures and change the camera's temporal state.
    captured = {}
    for event in events:
        if event["type"] == "command":
            backend.execute(commands[event["index"]].copy())
            captured.clear()
        elif event["type"] == "observe":
            captured["observation"] = backend.observe()
        elif event["type"] == "state":
            captured["state"] = backend.capture_state()
        elif event["type"] == "rebind":
            backend.rebind(event["binding"])
            captured.clear()
        else:
            backend.check()
            captured.pop("state", None)
        if backend.action_rows != start_rows + event["after"]:
            raise ValueError("Replay introduced missing/extra native physics commands")
    return captured


def _replayed_boundary(backend, captured):
    """Reuse live captured values; old command-only records need explicit reads."""
    state = captured["state"] if "state" in captured else backend.capture_state()
    observation = (
        captured["observation"] if "observation" in captured else backend.observe()
    )
    return state, observation


def reconstruct(
    path,
    backend_factory,
    *,
    split="train",
    tolerance=1e-6,
    check_reference=False,
    rgb_noise=None,
    reference_rgb_noise=None,
    check_rgb=True,
):
    """Diagnostic live reconstruction; returns an owned live backend on success.

    A pass establishes boundary/reference parity only. It never grants RL
    eligibility; RoboDojo needs its own native certification before integration.
    The caller closes a successful backend. Every failed world closes here.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Explicit finite nonnegative tolerance required")
    record, arrays = load_record(path, split=split)
    backend = backend_factory(record["identity"])
    try:
        if backend.fresh_world is not True or backend.action_rows != 0:
            raise ValueError(
                "Native prefix requires a fresh world, not exported-state restore"
            )
        source_identity = record["identity"]["simulator_identity_sha256"]
        runtime_identity = getattr(
            backend_factory, "simulator_identity_sha256", source_identity
        )
        if backend.simulator_identity_sha256 != runtime_identity or (
            runtime_identity != source_identity
            and getattr(backend_factory, "source_simulator_identity_sha256", None)
            != source_identity
        ):
            raise ValueError("Native simulator/config identity changed")
        captured = replay_events(
            backend, arrays["prefix_commands"], record["prefix_events"], start_rows=0
        )
        state, observation = _replayed_boundary(backend, captured)
        _validate_state(state, record["prefix_rows"])
        _compare(record["boundary_state"], state, tolerance)
        if check_rgb:
            _observe_equal(arrays, "boundary_", observation, tolerance, rgb_noise)
        else:
            _compare(
                arrays["boundary_proprio"],
                observation["joint_action"]["vector"],
                tolerance,
                "proprio",
            )
            for camera in CAMERAS:
                image = np.asarray(observation["observation"][camera]["rgb"])
                if (
                    image.shape != arrays["boundary_" + camera].shape
                    or not np.isfinite(image).all()
                ):
                    raise ValueError("Invalid live RGB observation: " + camera)
        if check_reference:
            captured = replay_events(
                backend,
                arrays["reference_commands"],
                record["reference_events"],
                start_rows=record["prefix_rows"],
            )
            state, observation = _replayed_boundary(backend, captured)
            _validate_state(
                state, record["prefix_rows"] + len(arrays["reference_commands"])
            )
            _compare(record["reference_state"], state, tolerance)
            if check_rgb:
                _observe_equal(
                    arrays, "reference_", observation, tolerance, reference_rgb_noise
                )
        return (
            backend,
            observation,
            dict(
                status="DIAGNOSTIC_PARITY_PASS",
                method=METHOD,
                boundary_parity=True,
                reference_parity=bool(check_reference),
                training_eligible=False,
                rgb_parity_checked=bool(check_rgb),
                record_sha256=file_sha256(Path(path)),
                saved_rgb_used_as_input=False,
            ),
        )
    except BaseException:
        backend.close()
        raise


def certify_record(
    path,
    factory,
    *,
    tolerance=1e-6,
    rgb_calibration=None,
    reference_rgb_calibration=None,
):
    """Native-only boundary AND same-action endpoint control, bound to source/config."""
    from train_awam.post_training.robodojo.prefix_environment import NativePrefixFactory

    if type(factory) is not NativePrefixFactory:
        raise ValueError(
            "RoboDojo certification requires the owned fresh native process backend"
        )
    noise = load_rgb_calibration(rgb_calibration, factory) if rgb_calibration else None
    reference_noise = (
        load_rgb_calibration(reference_rgb_calibration, factory)
        if reference_rgb_calibration
        else None
    )
    record, _ = load_record(path)
    for calibration, state_key in (
        (noise, "boundary_state"),
        (reference_noise, "reference_state"),
    ):
        if calibration is not None:
            _compare(record[state_key], calibration["static_state"], tolerance)
    backend, _, result = reconstruct(
        path,
        factory,
        check_reference=True,
        tolerance=tolerance,
        rgb_noise=noise,
        reference_rgb_noise=reference_noise,
    )
    try:
        certificate = dict(
            schema="robodojo-native-prefix-certificate/v3",
            method=METHOD,
            record_sha256=file_sha256(Path(path)),
            passed=True,
            split="train",
            simulator_identity_sha256=factory.simulator_identity_sha256,
            source_simulator_identity_sha256=record["identity"][
                "simulator_identity_sha256"
            ],
            tolerance=tolerance,
            initial_parity_passed=result["boundary_parity"],
            same_action_final_parity_passed=result["reference_parity"],
            source_hashes=factory.source_hashes,
            source_binding=factory.binding,
            observer_bindings=list(getattr(factory, "observer_bindings", ())),
            render_profile=factory.render_profile,
            physics_device=factory.physics_device,
            rgb_calibration=(
                str(Path(rgb_calibration).resolve()) if rgb_calibration else None
            ),
            rgb_calibration_sha256=(
                file_sha256(rgb_calibration) if rgb_calibration else None
            ),
            reference_rgb_calibration=(
                str(Path(reference_rgb_calibration).resolve())
                if reference_rgb_calibration
                else None
            ),
            reference_rgb_calibration_sha256=(
                file_sha256(reference_rgb_calibration)
                if reference_rgb_calibration
                else None
            ),
            native_process_pid=backend.process.pid,
            native_output=str(backend.directory),
        )
    finally:
        backend.close()
    target = certificate_path(path, factory.simulator_identity_sha256)
    if target.exists():
        raise FileExistsError(target)
    write_json(target, certificate)
    # Keep discovery convenient for a new Record, preserving existing historical
    # certificates byte-for-byte when an older Record is recertified.
    default = Path(path).parent / "certificate.json"
    if not default.exists():
        write_json(default, certificate)
    return certificate


def certificate_path(path, runtime_identity):
    return Path(path).parent / "certificates" / (runtime_identity + ".json")


def verify_certificate(path, factory):
    record, _ = load_record(path, split="train")
    target = certificate_path(path, factory.simulator_identity_sha256)
    if not target.exists():
        target = Path(path).parent / "certificate.json"
    certificate = json.loads(target.read_text())
    source_identity = record["identity"]["simulator_identity_sha256"]
    if certificate.get("schema") == "robodojo-native-prefix-certificate/v3":
        if certificate.get("source_simulator_identity_sha256") != source_identity or (
            source_identity != factory.simulator_identity_sha256
            and factory.source_simulator_identity_sha256 != source_identity
        ):
            raise ValueError(
                "Recertified source identity differs from immutable Record"
            )
    elif source_identity != factory.simulator_identity_sha256:
        raise ValueError("Legacy certificate cannot authorize a different runtime")
    for key, state_key in (
        ("rgb_calibration", "boundary_state"),
        ("reference_rgb_calibration", "reference_state"),
    ):
        noise_path = certificate.get(key)
        if noise_path:
            if file_sha256(noise_path) != certificate.get(key + "_sha256"):
                raise ValueError("RGB calibration certificate hash mismatch")
            noise = load_rgb_calibration(noise_path, factory)
            _compare(record[state_key], noise["static_state"], certificate["tolerance"])
    if (
        certificate.get("schema")
        not in (
            "robodojo-native-prefix-certificate/v2",
            "robodojo-native-prefix-certificate/v3",
        )
        or certificate.get("method") != METHOD
        or certificate.get("passed") is not True
        or certificate.get("record_sha256") != file_sha256(Path(path))
        or certificate.get("split") != "train"
        or certificate.get("initial_parity_passed") is not True
        or certificate.get("same_action_final_parity_passed") is not True
        or certificate.get("source_hashes") != factory.source_hashes
        or certificate.get("source_binding") != factory.binding
        or certificate.get("observer_bindings", [])
        != list(getattr(factory, "observer_bindings", ()))
        or certificate.get("physics_device") != factory.physics_device
        or certificate.get("simulator_identity_sha256")
        != factory.simulator_identity_sha256
    ):
        raise ValueError("Native prefix certificate/source/config mismatch")
    return certificate


def calibrate_record_rgb(
    path,
    factory,
    output,
    *,
    phase="boundary",
    worlds=3,
    frames_per_world=12,
    capture_interval=1.0,
    stop_event=None,
):
    """Measure held-physics render noise independently of Record image errors."""
    import time

    if (
        phase not in {"boundary", "reference"}
        or type(worlds) is not int
        or worlds < 3
        or type(frames_per_world) is not int
        or frames_per_world < 12
        or not np.isfinite(capture_interval)
        or capture_interval < 0
    ):
        raise ValueError(
            "Three independent worlds, twelve frames and a fixed capture interval required"
        )
    record, arrays = load_record(path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (output / f".{phase}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = output / f"{phase}_rgb_noise.json"
        if cached.exists():
            calibration = load_rgb_calibration(cached, factory)
            _compare(record[phase + "_state"], calibration["static_state"], 1e-6)
            return cached
        frames = []
        state = None
        for world in range(worlds):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Certification cancelled")
            backend = factory(record["identity"])
            try:
                captured = replay_events(
                    backend,
                    arrays["prefix_commands"],
                    record["prefix_events"],
                    start_rows=0,
                )
                current, first_observation = _replayed_boundary(backend, captured)
                _compare(record["boundary_state"], current, 1e-6)
                if phase == "reference":
                    captured = replay_events(
                        backend,
                        arrays["reference_commands"],
                        record["reference_events"],
                        start_rows=record["prefix_rows"],
                    )
                    current, first_observation = _replayed_boundary(backend, captured)
                _compare(record[phase + "_state"], current, 1e-6)
                if state is None:
                    state = current
                else:
                    _compare(state, current, 1e-6)
                for index in range(frames_per_world):
                    if stop_event is not None and stop_event.is_set():
                        raise InterruptedError("Certification cancelled")
                    if index and capture_interval:
                        time.sleep(capture_interval)
                    _compare(state, backend.capture_state(), 1e-6)
                    frames.append(
                        first_observation if index == 0 else backend.observe()
                    )
                    _compare(state, backend.capture_state(), 1e-6)
                write_json(
                    output / "progress.json",
                    dict(
                        status="CALIBRATING",
                        phase=phase,
                        worlds_completed=world + 1,
                        frames=len(frames),
                        capture_interval_s=capture_interval,
                        optimizer_steps=0,
                    ),
                )
            finally:
                backend.close()
        noise = output / f"{phase}_rgb_noise.json"
        protocol = dict(
            independent_worlds=worlds,
            frames_per_world=frames_per_world,
            phase=phase,
            capture_interval_s=capture_interval,
            physical_tolerance=1e-6,
            max_sensor_attempts=3,
            thresholds_from_record_differences=False,
        )
        write_rgb_calibration(
            noise,
            frames,
            factory=factory,
            static_state=state,
            collection_protocol=protocol,
        )
        return noise


def certify_source_record(
    path,
    factory,
    output,
    *,
    worlds=3,
    frames_per_world=12,
    capture_interval=1.0,
    stop_event=None,
):
    """Independent fixed-physics noise, then at most three identical admission trials."""
    if (
        type(worlds) is not int
        or worlds < 3
        or type(frames_per_world) is not int
        or frames_per_world < 12
        or not np.isfinite(capture_interval)
        or capture_interval < 0
    ):
        raise ValueError(
            "Three independent worlds, twelve frames and a fixed capture interval required"
        )
    if certificate_path(path, factory.simulator_identity_sha256).is_file():
        return verify_certificate(path, factory)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    calibrations = {}
    for phase in ("boundary", "reference"):
        calibrations[phase] = calibrate_record_rgb(
            path,
            factory,
            output,
            phase=phase,
            worlds=worlds,
            frames_per_world=frames_per_world,
            capture_interval=capture_interval,
            stop_event=stop_event,
        )
    for attempt in range(3):
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Certification cancelled")
        try:
            certificate = certify_record(
                path,
                factory,
                rgb_calibration=calibrations["boundary"],
                reference_rgb_calibration=calibrations["reference"],
            )
            verify_certificate(path, factory)
            return certificate
        except ValueError as error:
            if not str(error).startswith("Live RGB exceeds independent noise range:"):
                raise
            write_json(
                output / f"sensor_rejection_{attempt+1}.json",
                dict(
                    error=str(error),
                    attempt=attempt + 1,
                    max_attempts=3,
                    calibration_sha256={
                        phase: file_sha256(path) for phase, path in calibrations.items()
                    },
                    optimizer_steps=0,
                ),
            )
    return None
