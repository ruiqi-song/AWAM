"""Native RoboDojo EvalEnv behind the existing RPent RPC contract.

The Isaac interpreter owns this object. WAM stays in its existing interpreter.
No RLinf environment, collect_client, runtime package or policy socket is used.
"""

from pathlib import Path
import os
import sys
import tempfile
import threading
from contextlib import contextmanager

import numpy as np

from awam.execution.robodojo_codec import (
    native_to_wam,
    wam_to_native_action,
    rpent_to_wam_action,
)


@contextmanager
def scene_query_configuration(base_class, enabled):
    """Set query support before SimulationContext creation, scoped to this agent.

    RoboDojo's setup copies selected SimulationCfg fields only. Avoid changing
    upstream assets or toggling live collision schemas to enable diagnostics.
    """
    if not enabled:
        yield
        return
    original = base_class.setup_sim_cfg

    def setup(instance, config):
        original(instance, config)
        instance.sim_cfg.sim.enable_scene_query_support = True

    base_class.setup_sim_cfg = setup
    try:
        yield
    finally:
        base_class.setup_sim_cfg = original


def configure_contact_reports(stage):
    """Author diagnostics before the simulator creates any tensor views."""
    from pxr import UsdPhysics, PhysxSchema

    count = 0
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False:
            continue
        api_type = PhysxSchema.PhysxContactReportAPI
        api = api_type(prim) if prim.HasAPI(api_type) else api_type.Apply(prim)
        attribute = api.GetThresholdAttr()
        if not attribute or attribute.Get() != 0.0:
            api.CreateThresholdAttr().Set(0.0)
        count += 1
    return count


@contextmanager
def contact_report_configuration(
    task_class, enabled, configure=configure_contact_reports
):
    if not enabled:
        yield
        return
    original = task_class._post_setup_scene

    def setup(instance, sim):
        original(instance, sim)
        instance._awam_contact_report_bodies = configure(instance.stage)

    task_class._post_setup_scene = setup
    try:
        yield
    finally:
        task_class._post_setup_scene = original


def source_root():
    return Path(__file__).resolve().parents[3] / "third_party/RoboDojo"


class ExternalPolicy:
    """EvalEnv reset hook; inference is owned by the external AWAM executor."""

    def call(self, *, func_name, **kwargs):
        if func_name != "reset":
            raise RuntimeError(
                "AWAM inference must use the existing external policy executor"
            )
        return None


def render_profile_overrides(profile):
    if profile == "default":
        return {}
    if profile == "FXAA":
        return {"antialiasing_mode": "FXAA"}
    raise ValueError("Unknown native render profile")


def native_config(
    task, env_cfg_type, device, layout, render_profile="default", physics_device=None
):
    import importlib
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    root = source_root()
    directory = root / "env_cfg"
    evaluation = load_yaml(str(directory / (env_cfg_type + ".yml")))
    evaluation.update(
        task_name=task,
        num_envs=1,
        device_id=device,
        policy_name="AWAM",
        additional_info="online",
        seed=0,
        eval_batch=False,
        physx_monitor_enabled=False,
    )
    registry = importlib.import_module("task.RoboDojo.task_registry")
    payload = {
        name: load_yaml(str(directory / name / (evaluation["config"][name] + ".yml")))
        for name in ("sim", "scene", "camera", "robot")
    }
    payload.update(
        task_env=load_yaml(
            registry.task_config_path(str(root / "task/RoboDojo/config"), task)
        ),
        eval_cfg=evaluation,
        deploy_cfg=dict(policy_name="AWAM", port=1, host="localhost"),
    )
    cfg = OmegaConf.create(payload)
    cfg.sim.scene.num_envs = 1
    if physics_device not in (None, "cpu", "cuda"):
        raise ValueError("physics_device must be cpu, cuda or automatic")
    cfg.sim.device = f"cuda:{device}" if physics_device == "cuda" else "cpu"
    if cfg.sim.device == "cpu":
        cfg.sim.use_fabric = False
    cfg.sim.seed = [layout]
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, task_name=task)
    cfg.camera.default_frequency = evaluation["observation"].get("collect_freq", 0)
    for key, value in render_profile_overrides(render_profile).items():
        OmegaConf.update(cfg, "sim.render." + key, value, force_add=True)
    return cfg


class NativeRoboDojoAgent:
    def __init__(self, cfg, *, meta, video_dir=""):
        self.meta = dict(meta)
        self.eval_fair = meta.get("mode", "dev") == "eval-fair"
        if self.eval_fair:
            raise ValueError(
                "This online native adapter serves dev RPC; eval-fair is not certified"
            )
        self._closed = False
        output = Path(cfg.task_config.save_dir).resolve()
        output_root = Path(__file__).resolve().parents[3] / "outputs"
        if (
            output_root.is_symlink()
            or not output.is_relative_to(output_root)
            or output == output_root
        ):
            raise ValueError(
                "Simulator save-dir must be beneath the real project-local outputs/"
            )
        output.mkdir(parents=True, exist_ok=True)
        self.temp_dir = tempfile.mkdtemp(prefix="isaac_tmp_", dir=output)
        os.environ["TMPDIR"] = self.temp_dir
        tempfile.tempdir = self.temp_dir
        root = Path(cfg.task_config.get("source_root") or source_root()).resolve()
        if root != source_root().resolve():
            raise ValueError(
                "Native AWAM adapter requires the project-local RoboDojo source"
            )
        # The source and XPolicyLab both define top-level utils. RoboDojo's
        # own utils must win (its metadata loader is required by saved layouts).
        for path in (root / "XPolicyLab", root):
            sys.path.insert(0, str(path))
        from isaaclab.app import AppLauncher
        from types import SimpleNamespace
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

        launch = SimpleNamespace(kit_args=cfg.task_config.get("kit_args", ""))
        add_zero_delay_kit_args(launch)
        self.app = AppLauncher(
            dict(
                headless=cfg.task_config.get("headless", True),
                enable_cameras=True,
                device=f"cuda:{self.meta['device_id']}",
                kit_args=launch.kit_args,
            )
        ).app
        self.env = None
        try:
            from src.eval_client.eval_env import create_eval_env
            from robots.robodojo.agent_support import _VideoRecorder, _SafetyMonitor

            config = native_config(
                self.meta["task"],
                self.meta["env_cfg_type"],
                self.meta["device_id"],
                self.meta["layout"],
                render_profile=cfg.task_config.get("render_profile", "default"),
                physics_device=cfg.task_config.get("physics_device"),
            )
            self.scene_queries_requested = bool(
                cfg.task_config.get("scene_queries", False)
            )
            self.env = create_eval_env(
                config,
                self.app,
                resume_state={"save_dir": str(cfg.task_config.save_dir)},
                policy_client=ExternalPolicy(),
            )
            requested = self.meta.get("max_episode_steps")
            if requested is not None:
                if type(requested) is not int or requested < 1:
                    raise ValueError("Positive optional native step cap required")
                self.env.step_lim = min(int(self.env.step_lim), requested)
            self.meta["max_episode_steps"] = self.env.step_lim
            self.recorder = _VideoRecorder(video_dir)
            self.bottle_mon = _SafetyMonitor(self.meta["task"])
        except BaseException:
            import traceback

            traceback.print_exc()
            self.app.close()
            raise

    def reset_episode(self):
        from robots.robodojo.agent_support import _SafetyMonitor

        layout = int(self.meta["layout"])
        if hasattr(self, "_loaded_layout"):
            if layout != self._loaded_layout:
                raise ValueError(
                    "Start a new native server to select a different saved layout"
                )
            # GPU rigid bodies already exist. For this fixed saved layout,
            # reuse their native records/poses instead of generating new names
            # for bodies that the GPU reload path deliberately does not spawn.
            self.env.scene_manager.setup_scene = True
        queries = getattr(self, "scene_queries_requested", False)
        base_class = None
        if queries:
            from env.environment.base_env import BaseEnv

            base_class = BaseEnv
        # EvalEnv creates SimulationContext lazily during the first reset.
        with scene_query_configuration(
            base_class, queries
        ), contact_report_configuration(type(self.env), queries):
            self.env.reset(seed=[layout])
        if queries and not self.env.sim.sim.cfg.enable_scene_query_support:
            raise RuntimeError(
                "Native scene query diagnostic requested but not enabled"
            )
        # Native run_eval registers task predicates before invoking its policy.
        # External inference must do the same, or an empty check list is success.
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        self._loaded_layout = layout
        self.bottle_mon = _SafetyMonitor(self.meta["task"])
        return self.get_obs()

    def get_native_obs(self):
        from robots.robodojo.agent_support import _obs_dict

        return _obs_dict(self.env, self.recorder)

    def get_obs(self):
        return self.get_native_obs()

    def get_env_meta(self):
        return dict(self.meta)

    def get_task_language(self):
        from robots.robodojo.tasks import resolve_instruction

        return resolve_instruction(self.env)

    def get_status(self):
        from robots.robodojo.agent_support import _status

        status = _status(self.env, self.bottle_mon)
        status["terminated"] = bool(self.env.end_flag[0] or self.is_success())
        status["truncated"] = bool(
            self.env.take_action_cnt[0] >= self.env.step_lim and not self.is_success()
        )
        return status

    def get_reward_details(self):
        from robots.robodojo.agent_support import _reward_details

        return _reward_details(self.env, self.bottle_mon)

    def get_safety_status(self):
        return self.bottle_mon.status()

    def is_success(self):
        return bool(self.env.is_success(env_idx=0))

    def get_camera_meta(self, camera_name, height=None, width=None):
        row = self.env.get_obs()["vision"][camera_name]
        return dict(
            camera_name=camera_name,
            height=int(row["color"].shape[0]),
            width=int(row["color"].shape[1]),
            intrinsic_matrix=row.get("intrinsic_matrix"),
            extrinsic_matrix=row.get("extrinsic_matrix"),
        )

    def render_camera(self, camera_name, height=None, width=None, depth=False):
        row = self.env.get_obs()["vision"][camera_name]
        return (
            (row["color"], row.get("distance_to_image_plane", row.get("depth")))
            if depth
            else row["color"]
        )

    def step_native(self, flat_action):
        if (
            self.env.end_flag[0]
            or self.env.take_action_cnt[0] >= self.env.step_lim
            or self.is_success()
        ):
            raise RuntimeError("Native episode is terminated")
        action = (
            flat_action
            if isinstance(flat_action, dict)
            else wam_to_native_action(rpent_to_wam_action(flat_action))
        )
        self.env.take_action(action)
        alarms = self.bottle_mon.check(self.env)
        reward = self.get_reward_details()
        return (
            self.get_obs(),
            float(reward.get("reward", 0.0) or 0.0),
            bool(self.env.end_flag[0] or self.is_success()),
            dict(
                status=self.get_status(),
                step_limit=int(self.env.step_lim),
                safety=alarms,
            ),
        )

    def get_capabilities(self):
        return dict(
            passive_observe=True,
            reference_schedule=bool(getattr(self.env, "interact", False)),
            observe_policy_targets=True,
            reset_clearance_ik="vertical_fixed_orientation/v1",
            physics_device=str(getattr(self.env, "device", "unknown")),
        )

    def observe_passive(self, steps=28, sample_interval=7, *, policy_targets=None):
        from awam.execution.robodojo_codec import wam_to_rpent_action

        if (
            type(steps) is not int
            or not 1 <= steps <= 28
            or type(sample_interval) is not int
            or not 1 <= sample_interval <= steps
        ):
            raise ValueError("Invalid passive observation budget")
        current = wam_to_rpent_action(native_to_wam(self.env.get_obs()))
        target = (
            current
            if policy_targets is None
            else np.asarray(policy_targets, dtype=float)
        )
        rpent_to_wam_action(target)
        start = int(self.env.take_action_cnt[0])
        samples = []

        def capture():
            samples.append(
                dict(
                    step=int(self.env.take_action_cnt[0]),
                    head=self.get_obs()["vision"]["cam_head"]["color"],
                )
            )

        capture()
        for i in range(steps):
            if (
                self.env.end_flag[0]
                or self.env.take_action_cnt[0] >= self.env.step_lim
                or self.is_success()
            ):
                break
            self.step_native(current + (target - current) * ((i + 1) / steps))
            callback = getattr(self, "passive_step_observer", None)
            if callback is not None:
                callback()
            if (i + 1) % sample_interval == 0:
                capture()
        if samples[-1]["step"] != int(self.env.take_action_cnt[0]):
            capture()
        return dict(
            observed_steps=int(self.env.take_action_cnt[0]) - start,
            samples=samples,
            observation=self.get_obs(),
            status=self.get_status(),
            terminated=self.is_success(),
            truncated=bool(
                self.env.end_flag[0] or self.env.take_action_cnt[0] >= self.env.step_lim
            ),
        )

    def solve_ik_position(self, arm, xyz):
        """Preserve orientation for vertical clearance; allow high retreat rotation."""
        from robots.robodojo.agent_support import _find_robot

        robot = _find_robot(self.env, arm)
        target = np.asarray(xyz, dtype=float)
        if robot is None or target.shape != (3,) or not np.isfinite(target).all():
            return {"status": "Fail", "error": "invalid arm or Cartesian target"}
        pose = np.asarray(
            self.env.get_obs(env_idx=0)["state"][f"{arm}_ee_pose"], dtype=float
        )
        if pose.shape != (7,) or not np.isfinite(pose).all():
            return {"status": "Fail", "error": "current TCP orientation unavailable"}
        if np.linalg.norm(target[:2] - pose[:2]) > 1e-5:
            from robots.robodojo.agent_support import _solve_ik_position

            return _solve_ik_position(self.env, arm, xyz)
        result = self.env.robot_manager.solve_ik(
            target_pose=[*target.tolist(), *pose[3:].tolist()], env_idx=0, robot=robot
        )
        return result

    def close(self, clear_cache=True):
        if self._closed:
            return
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown requires main thread")
        self._closed = True
        try:
            self.recorder.close()
            if self.env is not None:
                self.env.close()
        finally:
            self.app.close()
