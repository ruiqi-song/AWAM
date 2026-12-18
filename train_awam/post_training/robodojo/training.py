"""RoboDojo Stage2 lifecycle: frozen sampling, verified updates and paired publication."""

import hashlib
import json
from pathlib import Path
import sys
import threading

import torch
from train_awam.post_training.policy import WORLD_CONDITION_CONTRACT

from awam.contracts.common import file_sha256
from train_awam.post_training.robodojo.collection import RecordCollector
from train_awam.post_training.collectors import (
    load_sampler_snapshot,
    save_sampler_snapshot,
)
from train_awam.post_training.fpo_plus_plus import (
    prepare_gae_targets,
    _physical_inputs,
    train_synchronous,
    update_fpo_plus_plus,
    save_fpo_plus_plus_checkpoint,
    load_fpo_plus_plus_checkpoint,
)
from train_awam.post_training.run_artifacts import tensor_digest as digest, write_json
from train_awam.post_training.robodojo.contexts import (
    context_intents,
    resolve_collection_contexts,
    inventory_collection,
)


class RoboDojoTraining:
    def __init__(self, args):
        self.args = args
        self.root = Path(__file__).resolve().parents[3]
        self.out = args.output.resolve()
        self.pool = None
        self.collector_devices = (
            args.collector_devices.split(",") if args.collector_devices else []
        )

    def run(self):
        import signal

        previous_signal_handler = signal.getsignal(signal.SIGTERM)
        self.out.mkdir(parents=True, exist_ok=False)

        self.status = {
            "status": "INITIALIZING",
            "optimizer_steps": 0,
            "synthetic_data": False,
        }

        write_json(self.out / "status.json", self.status)

        torch.manual_seed(930000)

        try:
            signal.signal(signal.SIGTERM, self.terminate)
            if not self.initialize():
                return

            if self.args.collector_service:
                self._serve_collector()
                return

            if self.collector_devices:
                from train_awam.post_training.collectors import (
                    CollectorPool,
                )

                self.pool = CollectorPool(
                    [
                        lambda directory, d=device: self.command(d, directory)
                        for device in self.collector_devices
                    ],
                    self.out / "collectors",
                    timeout=max(1800.0, self.args.environment_timeout * 2),
                )
                self.snapshots = {}
                self.snapshot_lock = threading.Lock()
                self.simulation_locks = {
                    context["sim_device"]: threading.Lock() for context in self.contexts
                }

            self.frozen_before = {
                n: digest(p)
                for n, p in self.native.model.named_parameters()
                if not p.requires_grad
            }

            if self.args.replay_iteration:
                self._recover_generation()
                return

            if self.args.collect_only:
                self._validate_collection()
            else:
                self._train_generations()
            if any(
                file_sha256(self.root / name) != value
                for name, value in self.source_hashes.items()
            ):
                raise ValueError("Training source changed during execution")
            write_json(self.out / "status.json", self.status)
        except BaseException as error:
            progress = (
                self.out / self.status["progress"]
                if self.status.get("progress")
                else None
            )
            if progress and progress.is_file():
                current = json.loads(progress.read_text())
                steps = current.get("optimizer_steps")
                for name in (
                    "policy_version",
                    "iterations_completed",
                    "contexts_collected",
                    "contexts_rejected",
                ):
                    if name in current:
                        self.status[name] = current[name]
                self.status["optimizer_steps"] = (
                    None
                    if steps is None
                    else self.status.get("completed_phase_optimizer_steps", 0) + steps
                )
                if current.get("unpublished_parameters_may_have_changed"):
                    self.status["unpublished_parameters_may_have_changed"] = True
            self.status.update(status="ERROR", error=f"{type(error).__name__}: {error}")
            write_json(self.out / "status.json", self.status)
            raise
        finally:
            try:
                if self.pool is not None:
                    self.pool.close()
            finally:
                signal.signal(signal.SIGTERM, previous_signal_handler)

    def terminate(self, signum, frame):
        if self.pool is not None:
            self.pool.close()
        raise KeyboardInterrupt("Training termination requested")

    def memory_hashes(self):
        return {
            str(p.relative_to(self.memory.root)): file_sha256(p)
            for p in self.memory.root.rglob("*")
            if p.is_file()
        }

    def old_identity(self):
        with self.model_lock:
            return hashlib.sha256(
                "".join(
                    digest(p)
                    for p in [
                        *self.policy.trainable_parameters(),
                        *self.head.parameters(),
                        *self.critic.parameters(),
                    ]
                ).encode()
            ).hexdigest()

    def training_scope(self):
        def describe(module):
            parameters = (
                list(module.parameters()) if isinstance(module, torch.nn.Module) else []
            )
            return dict(
                parameters=sum(p.numel() for p in parameters),
                trainable=sum(p.numel() for p in parameters if p.requires_grad),
                with_gradient=sum(p.numel() for p in parameters if p.grad is not None),
                cuda_weight_bytes=sum(
                    p.numel() * p.element_size() for p in parameters if p.is_cuda
                ),
            )

        return {
            **{
                name: describe(getattr(self.native.model, name, None))
                for name in ("action_expert", "video_expert", "text_encoder", "vae")
            },
            "physical_head": describe(self.head),
            "critic": describe(self.critic),
        }

    def collect_context(self, context, version, directory):
        owned = []
        try:
            batch = RecordCollector(self, context, version, directory, owned).collect()
            write_json(
                directory / "feedback_evidence.json",
                dict(
                    policy_version=version,
                    actual_rollouts=len(batch),
                    requested_intents=self.args.intents,
                    effective_intents=context_intents(context, self.args.intents),
                    predicted_chunks=sum(
                        "physical_prediction" in chunk
                        for episode in batch
                        for chunk in episode["chunks"]
                    ),
                    observed_memory_updates=sum(
                        bool(episode.get("memory_feedback")) for episode in batch
                    ),
                    memory_errors=[
                        episode["memory_update_error"]
                        for episode in batch
                        if episode.get("memory_update_error")
                    ],
                    scope="Independent restored branches; predicted outcomes are not observed facts; formal Memory is read-only",
                ),
            )
            return batch
        finally:
            for environment in reversed(owned):
                environment.close()

    def update(self, batch, version, directory):
        try:
            result = update_fpo_plus_plus(
                self.policy,
                self.actor,
                self.head,
                self.optimizer,
                batch,
                critic=self.critic,
                critic_optimizer=self.value_optimizer,
                version=version,
                output=directory,
                epochs=self.args.epochs,
                minibatch_chunks=self.args.minibatch_chunks,
                behavior_identity=(
                    self.snapshots[version][1] if self.args.stream_updates else None
                ),
            )
            self.policy.assert_trainable_scope()
            write_json(
                self.out / "training_scope_after_update.json", self.training_scope()
            )
            return result
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.value_optimizer.zero_grad(set_to_none=True)

    def publish(self, version, directory):
        if any(
            file_sha256(self.root / name) != value
            for name, value in self.source_hashes.items()
        ):
            raise ValueError("Training source changed during execution")
        if self.memory_before != self.memory_hashes():
            raise ValueError("Persistent Memory changed")
        if any(
            digest(p) != self.frozen_before[n]
            for n, p in self.native.model.named_parameters()
            if n in self.frozen_before
        ):
            raise ValueError("Frozen video/model parameters changed")
        save_fpo_plus_plus_checkpoint(
            self.policy,
            self.head,
            self.optimizer,
            directory,
            policy_version=version,
            critic=self.critic,
            critic_optimizer=self.value_optimizer,
        )
        restored = load_fpo_plus_plus_checkpoint(
            self.policy,
            self.head,
            self.optimizer,
            critic=self.critic,
            critic_optimizer=self.value_optimizer,
            checkpoint=directory,
        )
        if restored != version:
            raise ValueError("Published checkpoint version mismatch")

    def collector_identity(self):
        if any(
            file_sha256(self.root / name) != value
            for name, value in self.source_hashes.items()
        ):
            raise ValueError("Collector source changed during execution")
        return self.old_identity()

    def configure_collection(self, config):
        if set(config) != {"rounds", "intents", "horizon"} or any(
            type(v) is not int or v < 1 for v in config.values()
        ):
            raise ValueError("Explicit positive collector J/K/H required")
        self.args.rounds, self.args.intents, self.args.horizon = (
            config[k] for k in ("rounds", "intents", "horizon")
        )

    def sync_sampler(self, path, version, identity):
        load_sampler_snapshot(
            self.policy,
            self.head,
            self.critic,
            path,
            version=version,
            identity=identity,
        )
        self.status.update(
            status="SERVING_COLLECTION",
            policy_version=version,
            optimizer_steps=0,
        )
        write_json(self.out / "status.json", self.status)

    def command(self, device, directory):
        result = [
            sys.executable,
            "-m",
            "train_awam.cli.robodojo.train_fpo_plus_plus",
            "--collector-service",
            str(directory),
            "--device",
            device,
            "--sim-device",
            str(self.args.sim_device),
            "--output",
            str(directory / "runtime"),
            "--rounds",
            str(self.args.rounds),
            "--intents",
            str(self.args.intents),
            "--horizon",
            str(self.args.horizon),
            "--probes",
            str(self.args.probes),
            "--planner-config",
            str(self.args.planner_config.resolve()),
            "--checkpoint",
            str(self.checkpoint),
            "--deployment-config",
            str(self.args.deployment_config.resolve()),
            "--environment-timeout",
            str(self.args.environment_timeout),
            "--workers",
            "1",
        ]
        if self.args.contexts:
            result.extend(["--contexts", str(self.args.contexts.resolve())])
        result.extend(["--reward-mode", self.args.reward_mode])
        if self.args.stream_updates:
            result.append("--stream-updates")
        if getattr(self.args, "validation_matrix", False):
            result.append("--validation-matrix")
        if self.args.sim_physics_device:
            result.extend(["--sim-physics-device", self.args.sim_physics_device])
        return result

    def collect_dispatch(self, context, version, directory):
        if self.pool is None:
            return self.collect_context(context, version, directory)
        with self.snapshot_lock:
            if version not in self.snapshots:
                with self.model_lock:
                    identity = self.old_identity()
                    path = self.out / "sampler_snapshots" / f"version_{version:06d}"
                    save_sampler_snapshot(
                        self.policy,
                        self.head,
                        self.critic,
                        path,
                        version=version,
                        identity=identity,
                    )
                self.snapshots[version] = (path, identity)
            path, identity = self.snapshots[version]
        # One native world per simulation GPU. Acquire before reserving a
        # model worker so waiting worlds do not consume idle samplers.
        with self.simulation_locks[context["sim_device"]]:
            batch = self.pool.collect(
                context,
                version,
                directory,
                snapshot=path,
                identity=identity,
                memory=self.memory_before,
                configuration=dict(
                    rounds=self.args.rounds,
                    intents=self.args.intents,
                    horizon=self.args.horizon,
                ),
            )
        if any(
            file_sha256(self.root / name) != value
            for name, value in self.source_hashes.items()
        ):
            raise ValueError("Training source changed during multi-GPU collection")
        return batch

    def _recover_generation(self):
        source = self.args.replay_iteration.resolve()
        update_logs = [
            source / "updates.jsonl",
            source / "stream_updates.jsonl",
            *source.glob("stream_*/updates.jsonl"),
        ]
        if (source / "checkpoint").exists() or any(
            path.is_file() and path.stat().st_size for path in update_logs
        ):
            raise ValueError(
                "Only an unupdated, unpublished generation may be recovered"
            )
        snapshot = (
            source.parent.parent
            / "sampler_snapshots"
            / f"version_{self.initial_version:06d}"
        )
        manifest = json.loads((snapshot / "manifest.json").read_text())
        identity = self.old_identity()
        if (
            manifest["policy_version"] != self.initial_version
            or manifest["identity"] != identity
        ):
            raise ValueError(
                "Recovery checkpoint does not match the frozen collection policy"
            )
        for name, sha in manifest["files_sha256"].items():
            if file_sha256(snapshot / name) != sha:
                raise ValueError("Changed frozen collection snapshot")
        episodes = [
            torch.load(path, map_location="cpu", weights_only=False)
            for path in sorted(source.glob("*/candidate_*/rollout.pt"))
        ]
        for episode in episodes:
            for chunk in episode["chunks"]:
                if not chunk.get("behavior_evidence"):
                    raise ValueError(
                        "Saved rollout lacks its original frozen behavior proof; "
                        "recertify legacy data with the matching frozen sampler"
                    )
        expected = {context["context_id"] for context in self.contexts}
        if not episodes or {episode["context_id"] for episode in episodes} != expected:
            raise ValueError("Recovery data does not cover the declared contexts")
        self.status.update(
            status="RECOVERING_COLLECTED_GENERATION",
            trajectories=len(episodes),
            source=str(source),
            policy_version=self.initial_version,
        )
        write_json(self.out / "status.json", self.status)
        torch.cuda.reset_peak_memory_stats(self.args.device)
        result = update_fpo_plus_plus(
            self.policy,
            self.actor,
            self.head,
            self.optimizer,
            episodes,
            critic=self.critic,
            critic_optimizer=self.value_optimizer,
            version=self.initial_version,
            output=self.out,
            epochs=self.args.epochs,
            minibatch_chunks=self.args.minibatch_chunks,
            behavior_identity=identity,
        )
        self.policy.assert_trainable_scope()
        write_json(self.out / "training_scope_after_update.json", self.training_scope())
        self.optimizer.zero_grad(set_to_none=True)
        self.value_optimizer.zero_grad(set_to_none=True)
        self.publish(self.initial_version + 1, self.out / "checkpoint")
        self.status.update(
            result,
            status="COMPLETED",
            policy_version=self.initial_version + 1,
            recovered_trajectories=len(episodes),
            checkpoint_reload=True,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(self.args.device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(self.args.device),
        )
        write_json(self.out / "status.json", self.status)
        return

    def _validate_collection(self):
        from concurrent.futures import ThreadPoolExecutor

        self.status.update(status="COLLECTING")
        write_json(self.out / "status.json", self.status)
        identity = self.old_identity()
        with ThreadPoolExecutor(max_workers=self.args.workers) as executor:
            futures = [
                executor.submit(
                    self.collect_dispatch,
                    c,
                    self.initial_version,
                    self.out / c["context_id"],
                )
                for c in self.contexts
            ]
            batches = [f.result() for f in futures]
        if (
            self.old_identity() != identity
            or self.memory_before != self.memory_hashes()
        ):
            raise ValueError(
                "Parameters or Memory changed during collection validation"
            )
        for batch in batches:
            prepare_gae_targets(batch)
            for e in batch:
                for c in e["chunks"]:
                    with torch.no_grad():
                        loss, _ = _physical_inputs(c, self.head)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite physical validation")
        episodes = [e for batch in batches for e in batch]
        torch.save(episodes, self.out / "rollouts.pt")
        write_json(
            self.out / "collection_acceptance.json",
            dict(
                schema="awam-native-collection-acceptance/v1",
                checkpoint_sha256=self.base,
                memory_manifest_sha256=file_sha256(
                    self.memory.root / "release_manifest.json"
                ),
                cfm_condition=WORLD_CONDITION_CONTRACT,
                optimizer_steps=0,
                episodes=[
                    dict(
                        task=e["task"],
                        layout=e["layout"],
                        condition_id=e["condition_id"],
                        policy_version=e["policy_version"],
                        executed_rows=sum(c["executed_rows"] for c in e["chunks"]),
                        physical_evidence=[c["physical_evidence"] for c in e["chunks"]],
                        supervised_labels=[
                            any(bool(c["physical_mask"][i]) for c in e["chunks"])
                            for i in range(5)
                        ],
                        positive_labels=[
                            sum(
                                int(c["physical_target"][i])
                                for c in e["chunks"]
                                if c["physical_mask"][i]
                            )
                            for i in range(5)
                        ],
                    )
                    for e in episodes
                ],
            ),
        )
        self.status.update(
            status="PASS_DECLARED_NATIVE_COLLECTION",
            episodes=len(episodes),
            contexts=len(self.contexts),
            scope="declared native-bound operations; not all-task/Primitive acceptance",
        )

    def _train_generations(self):
        self.status.update(status="TRAINING", progress="training/status.json")
        write_json(self.out / "status.json", self.status)
        phases = (
            [("smoke", 1, 1, 1), ("multi_intent", 1, 2, 2), ("feedback", 2, 2, 1)]
            if self.args.validation_matrix
            else [
                ("training", self.args.rounds, self.args.intents, self.args.iterations)
            ]
        )
        write_json(
            self.out / "schedule.json",
            [
                dict(
                    name=n,
                    J=j,
                    K=k,
                    iterations=i,
                    context_K={
                        c["context_id"]: context_intents(c, k) for c in self.contexts
                    },
                )
                for n, j, k, i in phases
            ],
        )
        results = []
        version = self.initial_version
        for name, j, k, iterations in phases:
            self.status.update(
                phase=name,
                progress=f"{name}/status.json",
                policy_version=version,
                completed_phase_optimizer_steps=sum(
                    r["optimizer_steps"] for r in results
                ),
                optimizer_steps=sum(r["optimizer_steps"] for r in results),
            )
            write_json(self.out / "status.json", self.status)
            self.args.rounds, self.args.intents = j, k
            before = [
                hashlib.sha256(
                    "".join(digest(p) for p in parameters).encode()
                ).hexdigest()
                for parameters in (
                    self.policy.trainable_parameters(),
                    list(self.head.parameters()),
                    list(self.critic.parameters()),
                )
            ]
            label_before = [digest(self.head.network[-1].weight[i]) for i in range(5)]
            result = train_synchronous(
                contexts=self.contexts,
                collect_context=self.collect_dispatch,
                update=self.update,
                publish=self.publish,
                policy_identity=self.old_identity,
                memory_identity=self.memory_hashes,
                output=self.out / name,
                iterations=iterations,
                contexts_per_batch=self.args.contexts_per_batch
                or min(len(self.contexts), self.args.workers),
                workers=self.args.workers,
                initial_version=version,
                max_rejected_contexts=self.args.max_rejected_contexts,
                stream_updates=self.args.stream_updates,
                require_group_coverage=self.args.reward_mode == "fine",
            )
            after = [
                hashlib.sha256(
                    "".join(digest(p) for p in parameters).encode()
                ).hexdigest()
                for parameters in (
                    self.policy.trainable_parameters(),
                    list(self.head.parameters()),
                    list(self.critic.parameters()),
                )
            ]
            if self.args.reward_mode == "fine" and not all(
                a != b for a, b in zip(before, after)
            ):
                raise ValueError("Actor/head/critic update was not observed")
            labels_updated = [
                a != digest(self.head.network[-1].weight[i])
                for i, a in enumerate(label_before)
            ]
            if self.args.reward_mode == "fine" and not all(labels_updated):
                raise ValueError("A Physical Head output row was not updated")
            if self.args.reward_mode == "fine" and (
                not all(
                    result.get(name) is True
                    for name in (
                        "actor_gradient_observed",
                        "physical_head_gradient_observed",
                        "critic_gradient_observed",
                    )
                )
                or not all(result.get("physical_label_gradients_observed", [False] * 5))
            ):
                raise ValueError(
                    "Joint validation requires actual actor/critic and all five Head gradient signals"
                )
            version = result["policy_version"]
            result.update(
                phase=name,
                J=j,
                K=k,
                all_models_updated=all(a != b for a, b in zip(before, after)),
                physical_label_rows_updated=labels_updated,
            )
            results.append(result)
            write_json(self.out / "phases.json", results)
        result = dict(
            result,
            optimizer_steps=sum(r["optimizer_steps"] for r in results),
            iterations_completed=sum(r["iterations_completed"] for r in results),
            validation_matrix=bool(self.args.validation_matrix),
            phases_completed=len(results),
        )
        self.status.update(
            result,
            checkpoint_reload=True,
            native_execution=True,
            fixture=False,
            scope="declared native-bound operations; not all-task/Primitive acceptance",
        )

    def _serve_collector(self):
        from train_awam.post_training.collectors import (
            serve_collector,
        )

        write_json(
            self.out / "collector_binding.json",
            dict(
                device=self.args.device,
                sim_device=self.args.sim_device,
                role="frozen sampler; no optimizer updates",
                base=self.base,
            ),
        )

        self.status.update(status="WAITING_FOR_SAMPLER_SNAPSHOT", optimizer_steps=0)
        write_json(self.out / "status.json", self.status)
        serve_collector(
            self.args.collector_service,
            contexts=self.contexts,
            collect=self.collect_context,
            load_snapshot=self.sync_sampler,
            identity=self.collector_identity,
            memory_identity=self.memory_hashes,
            configure=self.configure_collection,
        )
        self.status.update(status="COLLECTOR_STOPPED")
        write_json(self.out / "status.json", self.status)
        return

    def initialize(self):
        sources = [
            Path(__file__).resolve(),
            self.root / "train_awam/cli/robodojo/train_fpo_plus_plus.py",
            self.root / "train_awam/post_training/robodojo/contexts.py",
            self.root / "train_awam/post_training/fpo_plus_plus.py",
            self.root / "train_awam/post_training/policy.py",
            self.root / "train_awam/post_training/critic.py",
            self.root / "train_awam/post_training/run_artifacts.py",
            self.root / "train_awam/cli/robodojo/serve_primitive_environment.py",
            self.root / "awam/adapters/robodojo/native_body_registry.py",
            self.root / "train_wam/model/src/wam/models/wan22/jointwam.py",
        ]
        sources.extend(
            self.root / name
            for name in (
                "train_awam/post_training/fpo_objective.py",
                "awam/adapters/robodojo/physical_evidence.py",
                "train_awam/post_training/robodojo/primitive_environment.py",
                "train_awam/configs/robodojo/native_bindings.yaml",
                "train_awam/configs/robodojo/deployment.json",
                "train_wam/configs/data/normalization_robodojo.json",
                "awam/adapters/robodojo/native_goals.py",
                "awam/adapters/robodojo/native_bindings.py",
                "awam/adapters/robodojo/physical_observer.py",
                "awam/adapters/robodojo/primitive_outcomes.py",
                "awam/execution/primitive_budget.py",
                "awam/adapters/robodojo/collision_contact_audit.py",
                "awam/execution/physical_head.py",
                "awam/execution/physical_review.py",
                "awam/execution/executor.py",
                "awam/execution/robodojo_codec.py",
                "awam/simulation/environments/robodojo_native.py",
                "awam/simulation/environments/robodojo_reset.py",
                "train_wam/model/src/wam/models/wan22/fastwam.py",
                "train_wam/model/src/wam/models/wan22/mot.py",
                "train_wam/model/src/wam/models/wan22/schedulers/scheduler_continuous.py",
                "train_awam/post_training/robodojo/primitive_records.py",
                "train_awam/post_training/robodojo/collection.py",
                "train_awam/post_training/robodojo/prefix_environment.py",
            )
        )
        sources.append(self.root / "train_awam/post_training/collectors.py")
        self.source_hashes = {
            str(p.relative_to(self.root)): file_sha256(p) for p in sources
        }
        write_json(self.out / "source_hashes.json", self.source_hashes)
        if self.args.inventory_only:
            report = inventory_collection(
                self.root, self.out, (self.root / self.args.checkpoint).resolve()
            )
            self.status.update(
                status=report["status"],
                tasks_total=report["tasks_total"],
                conditions_total=report["conditions_total"],
                native_tasks_verified=0,
            )
            write_json(self.out / "status.json", self.status)
            return False
        sys.path.insert(0, str(self.root / "third_party/RPent"))
        from awam.memory.layered import LayeredPlannerMemory
        from awam.execution.executor import PrimitiveWAMDeployment, load_native_policy
        from awam.execution.physical_review import load_physical_head
        from train_awam.post_training.policy import (
            FPOActionPolicy,
            NativeFPO,
            WORLD_CONDITION_CONTRACT,
        )
        from train_awam.post_training.critic import (
            StateValueCritic,
        )
        from train_awam.post_training.fpo_plus_plus import (
            load_fpo_plus_plus_checkpoint,
        )

        self.memory = LayeredPlannerMemory(
            self.root / "train_awam/data/prior_memory_robodojo", benchmark="robodojo"
        )
        self.memory.verify_integrity()

        self.memory_before = self.memory_hashes()
        self.contexts = resolve_collection_contexts(self.root, self.memory, self.args)
        batch_contexts = self.args.contexts_per_batch or min(
            len(self.contexts), self.args.workers
        )
        if self.args.max_rejected_contexts > batch_contexts - int(
            self.args.reward_mode == "fine"
        ):
            raise ValueError(
                "Rejection budget must leave at least one accepted context"
            )
        if self.args.validation_matrix and (
            self.args.collect_only
            or not all(c.get("prefix_record") for c in self.contexts)
        ):
            raise ValueError(
                "Validation matrix requires certified Primitive Records and parameter updates"
            )
        from awam.planner.models.api import ApiPlannerConfig

        self.planner_config = ApiPlannerConfig.from_yaml(self.args.planner_config)
        self.planner_config.install_credentials()
        self.checkpoint = (self.root / self.args.checkpoint).resolve()
        self.base = file_sha256(self.checkpoint)
        for context in self.contexts:
            identity = context.get("prefix_identity")
            if identity and (
                identity["wam_checkpoint_sha256"] != self.base
                or identity["normalization_sha256"]
                != file_sha256(
                    self.root / "train_wam/configs/data/normalization_robodojo.json"
                )
                or identity["memory_manifest_sha256"]
                != file_sha256(self.memory.root / "release_manifest.json")
            ):
                raise ValueError(
                    "Primitive Record model/normalization/Memory identity mismatch"
                )
        deployment = PrimitiveWAMDeployment(
            checkpoint=self.checkpoint,
            dataset_stats=self.root
            / "train_wam/configs/data/normalization_robodojo.json",
            model_base=self.root / "ckpts",
            deployment_config=(self.root / self.args.deployment_config).resolve(),
            device=self.args.device,
            inference_steps=10,
            seed=42,
        )
        write_json(
            self.out / "identity.json",
            {
                "deployment": deployment.identity(),
                "contexts": [
                    {k: v for k, v in c.items() if k != "released"}
                    for c in self.contexts
                ],
                "reward_mode": self.args.reward_mode,
                "J": self.args.rounds,
                "K": self.args.intents,
                "H": self.args.horizon,
                "N": self.args.probes,
                "U": self.args.epochs,
                "critic": "independent 23D public RGB means/proprioception MLP",
                "cfm_condition": WORLD_CONDITION_CONTRACT,
                "precision": "BF16 autocast, FP32 action master",
                "training_scope": "declared independent native-bound operations; not all-Primitive acceptance",
                "planner_model": self.planner_config.model,
                "iterations": self.args.iterations,
                "workers": self.args.workers,
                "collector_devices": self.collector_devices,
                "learner_device": self.args.device,
                "sim_device": self.args.sim_device,
                "sim_physics_device": self.args.sim_physics_device,
                "max_rejected_contexts": self.args.max_rejected_contexts,
            },
        )
        self.status.update(status="LOADING_MODELS")
        write_json(self.out / "status.json", self.status)
        self.native = load_native_policy(deployment)
        self.policy = FPOActionPolicy(
            self.native, base_identity=deployment.identity()
        )
        self.actor = NativeFPO(self.policy, self.args.probes)
        self.head, _ = load_physical_head(
            self.checkpoint, expected_sha256=self.base, device=self.args.device
        )
        self.head.requires_grad_(True)
        self.critic = StateValueCritic().to(self.args.device).eval()
        self.optimizer = torch.optim.AdamW(
            [*self.policy.trainable_parameters(), *self.head.parameters()], lr=1e-5
        )
        self.value_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=1e-4)
        import threading

        self.model_lock = threading.RLock()

        self.initial_version = 0
        if self.args.resume:
            self.initial_version = load_fpo_plus_plus_checkpoint(
                self.policy,
                self.head,
                self.optimizer,
                critic=self.critic,
                critic_optimizer=self.value_optimizer,
                checkpoint=self.args.resume,
            )

        if self.collector_devices or self.args.replay_iteration:
            self.policy.prepare_learner(
                {
                    instruction
                    for context in self.contexts
                    for instruction in context["released"]
                }
            )

        write_json(self.out / "training_scope.json", self.training_scope())

        return True
