"""Owned fresh Isaac processes for actual AWAM-prefix reconstruction."""

import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import numpy as np

from awam.contracts.common import file_sha256
from awam.simulation.environments.robodojo import native_observation_to_wam


class NativePrefixFactory:
    def __init__(
        self,
        root,
        output,
        *,
        task,
        layout,
        binding,
        device=0,
        timeout=1200,
        render_profile="default",
        physics_device="cpu",
        source_simulator_identity_sha256=None,
        observer_bindings=(),
    ):
        self.root = Path(root).resolve()
        self.output = Path(output).resolve()
        if (
            Path(task).name != task
            or not (
                self.root / f"third_party/RoboDojo/task/RoboDojo/tasks/{task}.py"
            ).is_file()
        ):
            raise ValueError("Unknown native task: " + str(task))
        self.output.relative_to(self.root / "outputs")
        self.output.mkdir(parents=True, exist_ok=True)
        self.task, self.layout, self.binding, self.device, self.timeout = (
            task,
            layout,
            binding,
            device,
            timeout,
        )
        if physics_device not in ("cpu", "cuda") or render_profile not in (
            "default",
            "FXAA",
        ):
            raise ValueError("Unsupported native physics/render configuration")
        self.physics_device = physics_device
        self.render_profile = render_profile
        if source_simulator_identity_sha256 is not None and (
            not isinstance(source_simulator_identity_sha256, str)
            or len(source_simulator_identity_sha256) != 64
            or any(
                c not in "0123456789abcdef" for c in source_simulator_identity_sha256
            )
        ):
            raise ValueError("Explicit source simulator SHA256 required")
        # A different capture revision may be independently recertified. Its
        # immutable source identity is not the identity of this runtime.
        self.source_simulator_identity_sha256 = source_simulator_identity_sha256
        observers = json.loads(json.dumps(list(observer_bindings), sort_keys=True))
        self._observer_bindings_json = json.dumps(
            sorted(observers, key=lambda value: json.dumps(value, sort_keys=True)),
            sort_keys=True,
        )
        paths = [
            self.root / "train_awam/cli/robodojo/serve_primitive_environment.py",
            Path(__file__),
            self.root / "awam/simulation/environments/robodojo_native.py",
            self.root / "train_awam/configs/robodojo/native_bindings.yaml",
        ]
        paths += [
            self.root / "awam/execution/primitive_budget.py",
            self.root / "awam/adapters/robodojo/catalog.py",
            self.root / "awam/execution/robodojo_codec.py",
        ]
        paths += sorted((self.root / "awam/adapters/robodojo").glob("*.py"))
        paths += sorted((self.root / "third_party/RPent/robots/robodojo").glob("*.py"))
        paths += sorted((self.root / "train_awam/post_training/robodojo").glob("*.py"))
        paths += sorted(
            (self.root / "awam/simulation/environments").glob("robodojo*.py")
        )
        paths += sorted((self.root / "third_party/RoboDojo/env_cfg").rglob("*.yml"))
        paths += sorted((self.root / "third_party/RoboDojo/env").rglob("*.py"))
        paths += sorted(
            (self.root / "third_party/RoboDojo/task/RoboDojo/tasks").glob("*.py")
        )
        self.source_hashes = {
            str(p.relative_to(self.root)): file_sha256(p) for p in paths
        }
        self.simulator_identity_sha256 = hashlib.sha256(
            json.dumps(
                dict(
                    task=task,
                    layout=layout,
                    device=device,
                    physics_device=physics_device,
                    render_profile=render_profile,
                    observer_bindings=self.observer_bindings,
                    source=self.source_hashes,
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self.counter = 0

    @property
    def observer_bindings(self):
        return tuple(json.loads(self._observer_bindings_json))

    def __call__(self, identity):
        if (
            identity["task"] != self.task
            or identity["scene_seed"] != self.layout
            or identity["simulator_identity_sha256"]
            != (self.source_simulator_identity_sha256 or self.simulator_identity_sha256)
        ):
            raise ValueError("Prefix source/native environment identity mismatch")
        if any(
            file_sha256(self.root / p) != sha for p, sha in self.source_hashes.items()
        ):
            raise ValueError("Native prefix source changed")
        directory = self.output / f"world_{self.counter:04d}"
        self.counter += 1
        directory.mkdir(exist_ok=False)
        return NativePrefixEnvironment(self, directory)


class NativePrefixEnvironment:
    fresh_world = True

    def __init__(self, factory, directory):
        self.factory, self.directory = factory, directory
        self.simulator_identity_sha256 = factory.simulator_identity_sha256
        self.action_rows = 0
        self.closed = False
        self.last_receipt = None
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        python = Path(sys.executable).parents[2] / "RoboDojo/bin/python"
        if not python.is_file():
            raise ValueError(
                "RoboDojo interpreter not available beside training environment"
            )
        command = [
            str(python),
            "-m",
            "train_awam.cli.robodojo.serve_primitive_environment",
            "--task",
            factory.task,
            "--layout",
            str(factory.layout),
            "--cuda-device",
            "0",
            "--num-envs",
            "1",
            "--save-dir",
            str(directory.relative_to(factory.root)),
            "--port",
            str(port),
            "--headless",
            "--enable_cameras",
            "--parent-watch",
            "--strict-contact-policy",
            "--render-profile",
            factory.render_profile,
            "--physics-device",
            factory.physics_device,
        ]
        environment = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(factory.device),
            OMNI_KIT_ACCEPT_EULA="YES",
            ACCEPT_EULA="Y",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
        )
        self.log = (directory / "server.log").open("w")
        self.process = subprocess.Popen(
            command,
            cwd=factory.root,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        sys.path.insert(0, str(factory.root / "third_party/RPent"))
        from rpent.utils.rpc.http_rpc import HttpRpcClient

        self.rpc = HttpRpcClient(f"http://127.0.0.1:{port}")
        try:
            deadline = time.monotonic() + factory.timeout
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        "Native prefix server exited; see "
                        + str(directory / "server.log")
                    )
                try:
                    meta = self.rpc.call("env.get_env_meta", timeout_s=2)
                    break
                except Exception as error:
                    if (
                        "HTTP request failed" not in str(error)
                        or time.monotonic() > deadline
                    ):
                        raise
                    time.sleep(0.5)
            if meta["task"] != factory.task or meta["layout"] != factory.layout:
                raise ValueError("Wrong fresh native scene")
            actual = self.rpc.call("env.get_capabilities", timeout_s=10).get(
                "physics_device", ""
            )
            if str(actual).split(":", 1)[0] != factory.physics_device:
                raise ValueError(
                    "Actual native physics backend differs from the certified configuration"
                )
            self.begin = self.rpc.call(
                "primitive.begin",
                kwargs=dict(factory.binding, native_reset=True),
                timeout_s=factory.timeout,
            )
            if self.begin["reset_anchor_policy"] != "native_task_reset":
                raise ValueError("Exported-state reset is not authorized")
            if factory.observer_bindings:
                self.rpc.call(
                    "primitive.observe_bindings",
                    kwargs=dict(bindings=list(factory.observer_bindings)),
                    timeout_s=factory.timeout,
                )
            self.entry_conditions = self.begin["entry_conditions"]
        except BaseException:
            self.close()
            raise

    def execute(self, row):
        row = np.asarray(row)
        if row.shape != (14,) or not np.isfinite(row).all():
            raise ValueError("Finite original 14D command required")
        self.last_receipt = self.rpc.call(
            "primitive.execute",
            kwargs=dict(commands=[row.tolist()], replay_prefix=True),
            timeout_s=300,
        )
        if self.last_receipt["executed_rows"] != 1:
            raise ValueError("Prefix command was not executed")
        self.action_rows += 1

    def observe(self):
        return native_observation_to_wam(self.rpc.call("env.get_obs", timeout_s=300))

    def check(self):
        return self.rpc.call("env.is_success", timeout_s=300)

    def capture_state(self):
        return self.rpc.call("primitive.record_state", timeout_s=300)

    def rebind(self, binding):
        self.begin = self.rpc.call(
            "primitive.begin", kwargs=dict(binding, continue_world=True), timeout_s=300
        )
        self.entry_conditions = self.begin["entry_conditions"]
        return self.begin

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                try:
                    self.rpc.call("env.close", timeout_s=5)
                except Exception:
                    pass
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=10)
        finally:
            if self.process.stdin is not None:
                self.process.stdin.close()
            self.log.close()
