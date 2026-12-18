"""Native environment factory shared by BiCoord execution and benchmark replay."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

import yaml


def _robot_config(path: Path) -> dict:
    return yaml.safe_load((path / "config.yml").read_text(encoding="utf-8"))


def build_env_factory(runtime: Path, *, task_config: str = "demo_clean",
                      is_test: bool = True, eval_mode: bool = True,
                      diagnostic_stability_actors: tuple[str, ...] = ()):
    runtime = Path(runtime).resolve()
    config_root = runtime / "task_config"
    if not config_root.is_dir():
        config_root = runtime / "env_cfg" / "task_config"
    if not config_root.is_dir():
        raise FileNotFoundError(
            f"runtime has neither task_config nor env_cfg/task_config: {runtime}")
    # BiCoord upstream resolves assets relative to the process working directory.
    # Collection runs in a dedicated process, so make that implicit contract explicit.
    os.chdir(runtime)
    for path in (runtime, runtime / "envs", config_root):
        # Resident training workers switch between benchmark runtimes. Rebind
        # these generic package roots deterministically instead of retaining a
        # stale lower-priority entry from the preceding task.
        while str(path) in sys.path:
            sys.path.remove(str(path))
        sys.path.insert(0, str(path))
    frozen = yaml.safe_load((config_root / f"{task_config}.yml").read_text())
    embodiment_map = yaml.safe_load(
        (config_root / "_embodiment_config.yml").read_text())
    camera_map = yaml.safe_load((config_root / "_camera_config.yml").read_text())
    embodiment = frozen["embodiment"]
    if len(embodiment) != 1:
        raise ValueError("BiCoord Pilot requires one shared dual-arm embodiment")
    robot_path = (runtime / embodiment_map[embodiment[0]]["file_path"]).resolve()
    if not (robot_path / "config.yml").exists():
        assets = os.environ.get("EVOENV_ROBOTWIN_ASSETS")
        marker = "/assets/"
        if assets and marker in str(robot_path):
            relative = str(robot_path).split(marker, 1)[1]
            candidate = (Path(assets) / relative).resolve()
            if (candidate / "config.yml").exists():
                robot_path = candidate
    robot_config = _robot_config(robot_path)

    def factory(task: str, seed: int):
        module = importlib.import_module(f"envs.{task}")
        env = getattr(module, task)()
        if diagnostic_stability_actors:
            native_check = env.check_stable

            def check_with_diagnostics():
                stable, unstable = native_check()
                env.initial_stability_diagnostic = {
                    "native_stable": bool(stable), "unstable_actors": list(unstable),
                    "diagnostic_only_actors": list(diagnostic_stability_actors),
                }
                remaining = [name for name in unstable if name not in diagnostic_stability_actors]
                return (not remaining if unstable else stable), remaining

            env.check_stable = check_with_diagnostics
        args = dict(frozen)
        args.update({"task_name": task, "task_config": task_config,
                     "left_robot_file": str(robot_path), "right_robot_file": str(robot_path),
                     "left_embodiment_config": robot_config,
                     "right_embodiment_config": robot_config,
                     "dual_arm_embodied": True, "eval_mode": bool(eval_mode),
                     "save_data": False, "eval_video_log": False,
                     "eval_video_save_dir": None, "now_ep_num": 0, "seed": int(seed),
                     "is_test": bool(is_test)})
        head = camera_map[args["camera"]["head_camera_type"]]
        args.update({"head_camera_h": head["h"], "head_camera_w": head["w"]})
        env.setup_demo(**args)
        return env
    return factory


def source_episode_seeds(source: Path, task: str, task_config: str = "demo_clean") -> list[int]:
    path = Path(source) / task / task_config / "seed.txt"
    values = [int(value) for value in path.read_text().split()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"invalid source seed registry: {path}")
    return values
