"""Persistent GPU collectors with a versioned, synchronous learner boundary."""

from pathlib import Path
import json
import os
import queue
import subprocess
import time
from uuid import uuid4

import torch

from awam.contracts.common import file_sha256
from awam.execution.physical_head import INPUT_CONTRACT, validate_training_mask
from train_awam.post_training.run_artifacts import write_json


class CollectionRejected(RuntimeError):
    """Measured data failed admission; no trajectory may enter the learner."""


class IntentNotApplicable(CollectionRejected):
    """Skip this intent before execution without discarding peer trajectories."""


def save_sampler_snapshot(policy, head, critic, directory, *, version, identity):
    """Sampler weights only; this is explicitly not a resumable RL checkpoint."""
    directory = Path(directory)
    mask = validate_training_mask(head.training_mask)
    directory.mkdir(parents=True, exist_ok=False)
    policy.save_action_checkpoint(directory / "action.pt", {"policy_version": version})
    torch.save(
        {k: v.detach().cpu() for k, v in head.state_dict().items()},
        directory / "head.pt",
    )
    torch.save(
        {k: v.detach().cpu() for k, v in critic.state_dict().items()},
        directory / "critic.pt",
    )
    manifest = dict(
        schema="awam-frozen-sampler/v1",
        policy_version=version,
        identity=identity,
        base_identity=policy.base_identity,
        frozen_revision=policy.frozen_revision,
        head_mask=list(mask),
        head_input_contract=INPUT_CONTRACT,
        files_sha256={
            name: file_sha256(directory / name)
            for name in ("action.pt", "head.pt", "critic.pt")
        },
    )
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_sampler_snapshot(policy, head, critic, directory, *, version, identity):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest.get("head_input_contract") != INPUT_CONTRACT
        or manifest.get("schema") != "awam-frozen-sampler/v1"
        or manifest.get("policy_version") != version
        or manifest.get("identity") != identity
        or manifest.get("base_identity") != policy.base_identity
        or manifest.get("frozen_revision") != policy.frozen_revision
        or set(manifest.get("files_sha256", {}))
        != {"action.pt", "head.pt", "critic.pt"}
    ):
        raise ValueError("Frozen collector snapshot/version/base mismatch")
    for name, sha in manifest["files_sha256"].items():
        if file_sha256(directory / name) != sha:
            raise ValueError("Collector snapshot hash mismatch")
    mask = validate_training_mask(manifest.get("head_mask"))
    states = []
    for module, name in ((head, "head.pt"), (critic, "critic.pt")):
        state = torch.load(
            directory / name, map_location="cpu", weights_only=True, mmap=True
        )
        expected = module.state_dict()
        if set(state) != set(expected) or any(
            state[k].shape != expected[k].shape or not torch.isfinite(state[k]).all()
            for k in expected
        ):
            raise ValueError("Collector model state mismatch")
        states.append((module, state))
    policy.load_action_checkpoint(directory / "action.pt")
    for module, state in states:
        module.load_state_dict(state, strict=True)
    head.training_mask = mask
    head.sampler_snapshot_path = directory / "head.pt"


def serve_collector(
    directory,
    *,
    contexts,
    collect,
    load_snapshot,
    identity,
    memory_identity,
    configure=None,
):
    """One resident model, one request at a time; no optimizer steps here."""
    import signal

    def stop_requested(signum, frame):
        raise KeyboardInterrupt("Collector shutdown")

    signal.signal(signal.SIGTERM, stop_requested)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    owner = json.loads((directory / "owner.json").read_text())["pid"]
    if os.getppid() != owner:
        return
    requests = directory / "requests"
    requests.mkdir(exist_ok=True)
    by_id = {c["context_id"]: c for c in contexts}
    loaded = None
    write_json(directory / "ready.json", dict(pid=os.getpid(), optimizer_steps=0))
    while not (directory / "stop").exists():
        if os.getppid() != owner:
            break
        pending = [
            p
            for p in sorted(requests.glob("*.json"))
            if not p.with_suffix(".response").exists()
        ]
        if not pending:
            time.sleep(0.1)
            continue
        path = pending[0]
        request = json.loads(path.read_text())
        try:
            started = time.monotonic()
            revision = (
                request["version"],
                request["identity"],
                request["snapshot_sha256"],
            )
            if file_sha256(Path(request["snapshot"]) / "manifest.json") != revision[2]:
                raise ValueError("Collector snapshot manifest changed")
            if loaded != revision:
                load_snapshot(
                    request["snapshot"], request["version"], request["identity"]
                )
                loaded = revision
            if (
                identity() != request["identity"]
                or memory_identity() != request["memory"]
            ):
                raise ValueError(
                    "Collector parameters or Memory differ from frozen batch"
                )
            context = by_id[request["context_id"]]
            if configure is not None:
                configure(request.get("configuration", {}))
            batch = collect(context, request["version"], Path(request["output"]))
            if (
                identity() != request["identity"]
                or memory_identity() != request["memory"]
            ):
                raise ValueError("Collector mutated frozen parameters or Memory")
            artifact = path.with_suffix(".pt")
            torch.save(batch, artifact)
            response = dict(
                status="COLLECTED",
                identity=request["identity"],
                version=request["version"],
                artifact=str(artifact),
                sha256=file_sha256(artifact),
                optimizer_steps=0,
                collector_pid=os.getpid(),
                elapsed_s=time.monotonic() - started,
            )
        except CollectionRejected as error:
            response = dict(status="REJECTED", error=str(error), optimizer_steps=0)
        except Exception as error:
            response = dict(status="ERROR", error=f"{type(error).__name__}: {error}")
        write_json(path.with_suffix(".response"), response)


class CollectorPool:
    """Lease independent resident collectors, never a shared mutable WAM cache."""

    def __init__(self, commands, output, *, timeout=1800):
        self.timeout = timeout
        self.available = queue.Queue()
        self.workers = []
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        try:
            for index, build in enumerate(commands):
                directory = self.output / f"worker_{index:02d}"
                directory.mkdir()
                write_json(directory / "owner.json", dict(pid=os.getpid()))
                log = (directory / "process.log").open("w")
                process = subprocess.Popen(
                    build(directory),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1"
                    ),
                    start_new_session=True,
                )
                worker = (directory, process, log)
                self.workers.append(worker)
                self.available.put(worker)
        except BaseException:
            self.close()
            raise

    def collect(
        self,
        context,
        version,
        directory,
        *,
        snapshot,
        identity,
        memory,
        configuration=None,
    ):
        worker = self.available.get(timeout=self.timeout)
        root, process, _ = worker
        try:
            deadline = time.monotonic() + self.timeout
            while not (root / "ready.json").exists():
                self._check(process, deadline)
                time.sleep(0.1)
            requests = root / "requests"
            request = requests / (uuid4().hex + ".json")
            write_json(
                request,
                dict(
                    context_id=context["context_id"],
                    version=version,
                    output=str(directory),
                    snapshot=str(snapshot),
                    identity=identity,
                    memory=memory,
                    configuration=configuration or {},
                    snapshot_sha256=file_sha256(Path(snapshot) / "manifest.json"),
                ),
            )
            response = request.with_suffix(".response")
            while not response.exists():
                self._check(process, deadline)
                time.sleep(0.1)
            result = json.loads(response.read_text())
            if result.get("status") == "REJECTED":
                raise CollectionRejected(result["error"])
            if result.get("status") != "COLLECTED":
                raise RuntimeError(result.get("error", "Collector failed"))
            artifact = Path(result["artifact"])
            if (
                result.get("identity") != identity
                or result.get("version") != version
                or artifact != request.with_suffix(".pt")
                or file_sha256(artifact) != result.get("sha256")
                or result.get("optimizer_steps") != 0
            ):
                raise ValueError("Collector result identity/version/hash mismatch")
            # Our own hash-bound artifacts contain native NumPy observations.
            return torch.load(artifact, map_location="cpu", weights_only=False)
        finally:
            self.available.put(worker)

    @staticmethod
    def _check(process, deadline):
        if process.poll() is not None:
            raise RuntimeError("Collector exited; inspect process.log")
        if time.monotonic() > deadline:
            raise TimeoutError("Collector request timed out")

    def close(self):
        for directory, _, _ in self.workers:
            (directory / "stop").touch()
        for _, process, log in self.workers:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            finally:
                log.close()
