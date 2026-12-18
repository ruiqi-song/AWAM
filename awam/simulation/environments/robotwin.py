"""RoboTwin environment construction and AWAM observation adaptation."""

from __future__ import annotations

import copy
import ast
from contextlib import contextmanager
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import random
import sys
import textwrap
from typing import Any

import yaml

# Loose task contents may legitimately rotate while settling. RoboTwin's global
# reset gate treats any >3 degree rotation as scene instability, which makes
# dump_bin_bigbin impossible to instantiate although its manipulated bin is stable.
RESET_STABILITY_EXCLUDED_ACTOR_NAMES = {
    "dump_bin_bigbin": frozenset({"garbage"}),
}


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = PROJECT_ROOT / "third_party/RoboTwin"
WAM_ROOT = Path(
    os.environ.get("AWAM_WAM_SOURCE_ROOT", PROJECT_ROOT / "train_wam/model")
).resolve()
WAM_ROBOTWIN_ROOT = WAM_ROOT / "third_party/RoboTwin"


def configure_sapien_egl() -> Path:
    """Bind SAPIEN to its packaged NVIDIA ICD before importing simulator modules."""
    configured = os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES")
    if configured:
        manifest = Path(configured).expanduser().resolve()
    else:
        # In a system-site-packages venv SAPIEN belongs to the base environment.
        # Resolve its package without importing it before EGL is configured.
        spec = importlib.util.find_spec("sapien")
        if spec is None or spec.origin is None:
            raise FileNotFoundError("SAPIEN package is missing")
        manifest = (
            Path(spec.origin).parent / "vulkan_library/10_nvidia.json"
        ).resolve()
        if manifest.is_file():
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(manifest)
    if not manifest.is_file():
        raise FileNotFoundError(
            f"SAPIEN NVIDIA EGL vendor manifest is missing: {manifest}"
        )
    return manifest


def resolve_robotwin_assets_root(value: str | Path | None = None) -> Path:
    """Resolve the one canonical asset directory without creating links or copies."""
    if value is None:
        value = os.environ.get("EVOENV_ROBOTWIN_ASSETS")
        data_root = os.environ.get("EVOENV_DATA_ROOT")
        if value is None and data_root is not None:
            value = Path(data_root) / "assets"
    if value is None:
        value = PROJECT_ROOT / "data/datasets/assets"
    assets = Path(value).expanduser().resolve()
    missing = [
        name for name in ("embodiments", "objects") if not (assets / name).is_dir()
    ]
    if missing:
        raise FileNotFoundError(
            f"RoboTwin assets are incomplete at {assets}; missing: {', '.join(missing)}"
        )
    return assets


def _purge_robotwin_env_modules():
    """Drop modules whose globals point at a disposable runtime overlay."""
    for name in tuple(sys.modules):
        if name == "envs" or name.startswith("envs."):
            del sys.modules[name]


@contextmanager
def robotwin_render_setup(mode: str | None):
    """Select raster/RT for evaluation without modifying vendored RoboTwin code."""
    if mode in (None, "rt"):
        yield
        return
    if mode != "raster":
        raise ValueError(f"unsupported RoboTwin render mode: {mode!r}")
    import sapien

    render = sapien.render
    names = (
        "set_camera_shader_dir",
        "set_ray_tracing_samples_per_pixel",
        "set_ray_tracing_path_depth",
        "set_ray_tracing_denoiser",
    )
    originals = {name: getattr(render, name) for name in names}
    render.set_camera_shader_dir = lambda _value: originals["set_camera_shader_dir"](
        "default"
    )
    render.set_ray_tracing_samples_per_pixel = lambda _value: None
    render.set_ray_tracing_path_depth = lambda _value: None
    render.set_ray_tracing_denoiser = lambda _value: None
    try:
        yield
    finally:
        for name, value in originals.items():
            setattr(render, name, value)


def _require_qpos_execution_planners(env) -> None:
    """Fail closed unless RoboTwin's native qpos/TOPP execution path is ready."""
    robot = getattr(env, "robot", None)
    missing = []
    for side in ("left", "right"):
        planner = getattr(robot, f"{side}_mplib_planner", None)
        if not callable(getattr(planner, "TOPP", None)):
            missing.append(f"{side}_mplib_planner.TOPP")
    if missing:
        raise RuntimeError(
            "RoboTwin qpos execution is unavailable after setup_demo; missing "
            + ", ".join(missing)
            + ". WAM infer requires Robot.set_planner and native TOPP."
        )


def _legacy_episode_instruction_info(env) -> dict[str, str]:
    """Recover RoboTwin-1.x's public instruction placeholders without play_once.

    Old RoboTwin writes this mapping only at the end of expert ``play_once``.
    We evaluate only literals/f-strings over reset-created ``self`` attributes;
    action calls, local expert variables and arbitrary Python are never run.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(type(env).play_once)))

    def value(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Attribute):
            return getattr(value(node.value), node.attr)
        if isinstance(node, ast.Name) and node.id == "self":
            return env
        if isinstance(node, ast.Subscript):
            return value(node.value)[value(node.slice)]
        if isinstance(node, ast.JoinedStr):
            return "".join(
                (
                    str(value(part.value))
                    if isinstance(part, ast.FormattedValue)
                    else str(part.value)
                )
                for part in node.values
            )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "str"
            and len(node.args) == 1
        ):
            return str(value(node.args[0]))
        raise ValueError(f"unsupported instruction-info expression: {ast.dump(node)}")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        if not any(
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == "info"
            for target in node.targets
        ):
            continue
        result = {}
        for key_node, value_node in zip(node.value.keys, node.value.values):
            try:
                key, item = str(value(key_node)), str(value(value_node))
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                continue
            if key.startswith("{") and key.endswith("}"):
                result[key] = item
        if result:
            return result
    # Some fixed-object tasks have no placeholders at all.  Their generator
    # legitimately consumes an empty info mapping; failing here incorrectly
    # rejects those tasks before the official instruction is generated.
    return {}


class RoboTwinEnvironment:
    def __init__(
        self,
        env,
        *,
        runtime_owner=None,
        batched_actions=True,
        instruction_provenance=None,
    ):
        self.env = env
        self._runtime_owner = runtime_owner
        self._batched_actions = batched_actions
        self.instruction_provenance = instruction_provenance or {}

    def get_obs(self):
        return self.env.get_obs()

    def take_joint_action(self, action):
        import numpy as np

        row = np.asarray(action)
        if row.shape != (14,):
            raise ValueError(f"joint action must have shape [14], got {row.shape}")
        payload = row[None, :] if self._batched_actions else row
        return self.env.take_action(payload, action_type="qpos")

    def close(self):
        try:
            self.env.close_env()
        finally:
            if self._runtime_owner is not None:
                self._runtime_owner.cleanup()
                self._runtime_owner = None


def build_robotwin_environment(
    task: str,
    seed: int,
    *,
    runtime_root: str | Path = DEFAULT_ROOT,
    task_config: str = "demo_clean",
    runtime_owner=None,
    batched_actions=True,
    render_mode: str | None = None,
    assets_root: str | Path | None = None,
    episode_index: int = 0,
    reset_is_test: bool = True,
    reset_eval_mode: bool = True,
    task_overrides: dict[str, Any] | None = None,
) -> RoboTwinEnvironment:
    """Initialize RoboTwin code against the canonical external data directory."""
    configure_sapien_egl()
    root = Path(runtime_root).resolve()
    assets = resolve_robotwin_assets_root(assets_root)
    if not (root / "envs" / "_base_task.py").is_file():
        raise FileNotFoundError(f"RoboTwin source runtime is incomplete: {root}")
    _purge_robotwin_env_modules()
    # A worker may alternate BiCoord and RoboTwin; the current runtime must win.
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    previous_directory = Path.cwd()
    previous_assets = os.environ.get("EVOENV_ROBOTWIN_ASSETS")
    os.environ["EVOENV_ROBOTWIN_ASSETS"] = str(assets)
    try:
        # Legacy RoboTwin files still use relative ``assets/...`` references.
        # Running from the canonical data root resolves them without a link/copy.
        os.chdir(assets.parent)
        from envs import CONFIGS_PATH

        config_root = Path(CONFIGS_PATH)
        args = yaml.safe_load((config_root / f"{task_config}.yml").read_text())

        def merge(base, override):
            for key, value in override.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    merge(base[key], value)
                else:
                    base[key] = copy.deepcopy(value)

        merge(args, task_overrides or {})
        embodiment = yaml.safe_load(
            (config_root / "_embodiment_config.yml").read_text()
        )
        cameras = yaml.safe_load((config_root / "_camera_config.yml").read_text())
        args.update(
            task_name=task,
            task_config=task_config,
            policy_name="awam",
            ckpt_setting="none",
            eval_mode=reset_eval_mode,
            eval_video_log=False,
            collect_data=False,
            render_freq=0,
        )
        camera = cameras[args["camera"]["head_camera_type"]]
        args["head_camera_h"], args["head_camera_w"] = camera["h"], camera["w"]
        embodiment_names = args["embodiment"]
        if len(embodiment_names) != 1:
            raise ValueError(
                "AWAM live probe currently requires one symmetric dual-arm embodiment"
            )
        robot_path = Path(embodiment[embodiment_names[0]]["file_path"])
        if not robot_path.is_absolute():
            robot_path = (assets.parent / robot_path).resolve()
        robot_config = yaml.safe_load((robot_path / "config.yml").read_text())
        args.update(
            left_robot_file=robot_path,
            right_robot_file=robot_path,
            dual_arm_embodied=True,
            left_embodiment_config=robot_config,
            right_embodiment_config=robot_config,
        )
        module = importlib.import_module(f"envs.{task}")
        env = getattr(module, task)()
        exclusions = RESET_STABILITY_EXCLUDED_ACTOR_NAMES.get(task, ())
        if exclusions:
            native_check_stable = env.check_stable

            def check_stable_with_task_contents():
                stable, unstable = native_check_stable()
                relevant = [name for name in unstable if name not in exclusions]
                return not relevant, relevant

            env.check_stable = check_stable_with_task_contents
        try:
            with robotwin_render_setup(render_mode):
                env.setup_demo(
                    now_ep_num=int(episode_index),
                    seed=int(seed),
                    is_test=reset_is_test,
                    **args,
                )
            _require_qpos_execution_planners(env)
            generator = importlib.import_module(
                "description.utils.generate_episode_instructions"
            )
            episode_info = (
                env.get_info()
                if callable(getattr(env, "get_info", None))
                else _legacy_episode_instruction_info(env)
            )
            generate = generator.generate_episode_descriptions
            if "seed" in inspect.signature(generate).parameters:
                generated = generate(task, [episode_info], 1, seed=int(seed))
            else:
                # RoboTwin-1.x uses module-global ``random``. Preserve caller
                # state while making the public instruction reproducible.
                random_state = random.getstate()
                try:
                    random.seed(int(seed))
                    generated = generate(task, [episode_info], 1)
                finally:
                    random.setstate(random_state)
            instruction_type = str(args.get("instruction_type", "seen"))
            choices = generated[0].get(instruction_type, []) if generated else []
            if not choices and generated:
                choices = generated[0].get("seen", [])
                instruction_type = "seen"
            if not choices:
                raise RuntimeError(
                    f"RoboTwin generated no {instruction_type!r} instruction for "
                    f"task={task} seed={seed}"
                )
            instruction = str(choices[0])
            env.set_instruction(instruction=instruction)
            if env.get_instruction() != instruction:
                raise RuntimeError(
                    "RoboTwin did not retain the reset-local instruction"
                )

            placeholder_expressions: dict[str, str] = {}
            description_root = (
                Path(generator.parent_directory) / "../objects_description"
            )
            for raw_key, raw_value in episode_info.items():
                key, value = str(raw_key).strip("{}"), str(raw_value)
                if len(key) == 1 and key.islower():
                    phrase = f"the {value} arm"
                    if phrase in instruction:
                        placeholder_expressions[key] = phrase
                    continue
                description_path = (description_root / f"{value}.json").resolve()
                candidates: list[str]
                if description_path.is_file():
                    import json

                    descriptions = json.loads(description_path.read_text())
                    candidates = [
                        f"the {item}" for item in descriptions.get(instruction_type, [])
                    ]
                    if instruction_type != "seen":
                        candidates.extend(
                            f"the {item}" for item in descriptions.get("seen", [])
                        )
                else:
                    candidates = [value]
                matches = [phrase for phrase in candidates if phrase in instruction]
                if len(matches) == 1:
                    placeholder_expressions[key] = matches[0]
            instruction_provenance = {
                "provider": "robotwin_generate_episode_descriptions_v1",
                "task": task,
                "seed": int(seed),
                "instruction_type": instruction_type,
                "instruction": instruction,
                "episode_info": dict(episode_info),
                "placeholder_expressions": placeholder_expressions,
            }
            if task == "open_laptop":
                rotation = env.laptop.get_pose().to_transformation_matrix()[:3, :3]
                env.arm_tag = "left" if float(rotation[0, 0]) > 0 else "right"
        except Exception:
            try:
                env.close_env()
            finally:
                raise
    finally:
        os.chdir(previous_directory)
        if previous_assets is None:
            os.environ.pop("EVOENV_ROBOTWIN_ASSETS", None)
        else:
            os.environ["EVOENV_ROBOTWIN_ASSETS"] = previous_assets
    return RoboTwinEnvironment(
        env,
        runtime_owner=runtime_owner,
        batched_actions=batched_actions,
        instruction_provenance=instruction_provenance,
    )


def build_wam_environment(
    task: str,
    seed: int,
    *,
    task_config: str = "demo_clean",
    source_root: str | Path = WAM_ROBOTWIN_ROOT,
    assets_root: str | Path | None = None,
    render_mode: str = "rt",
    episode_index: int = 0,
    reset_is_test: bool = True,
    reset_eval_mode: bool = True,
    task_overrides: dict[str, Any] | None = None,
):
    """Use Faster-WAM's pinned code with the canonical project data root."""
    return build_robotwin_environment(
        task,
        seed,
        runtime_root=source_root,
        task_config=task_config,
        batched_actions=False,
        render_mode=render_mode,
        assets_root=assets_root,
        episode_index=episode_index,
        reset_is_test=reset_is_test,
        reset_eval_mode=reset_eval_mode,
        task_overrides=task_overrides,
    )
