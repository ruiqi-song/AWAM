"""RPent task collection with an exact, replayable native command journal.

The ordinary Agent/Toolkit and Primitive session own decisions and controllers.
Private bindings annotate records; they never select the next task operation.
"""

import hashlib
import json
import torch
from pathlib import Path

import numpy as np

from awam.adapters.robodojo.policy import RoboDojoPrimitiveSession
from awam.contracts.common import file_sha256
from awam.simulation.environments.robodojo import (
    native_observation_to_wam,
    planner_snapshot,
)
from awam.adapters.robodojo.native_bindings import (
    resolve_native_binding,
    measurement_binding,
)
from train_awam.post_training.robodojo.primitive_records import write_record
from train_awam.post_training.run_artifacts import ROOT, project_path, write_json

from awam.planner.models.api import NativeAuditedApiModel
from train_awam.post_training.collectors import CollectionRejected, IntentNotApplicable
from train_awam.post_training.fpo_plus_plus import collect_multi_intent
from train_awam.post_training.critic import observation_features
from train_awam.post_training.robodojo.contexts import context_intents
from train_awam.post_training.robodojo.prefix_environment import NativePrefixFactory
from train_awam.post_training.robodojo.primitive_records import reconstruct
from train_awam.post_training.run_artifacts import tensor_digest as digest
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from awam.memory.layered import LayeredPlannerMemory
from awam.adapters.robodojo.catalog import load_memory_conditions
from train_awam.post_training.robodojo.contexts import (
    task_collection_plan,
    resolve_source_plan,
)
from train_awam.post_training.robodojo.primitive_records import (
    ORIGIN,
    certify_source_record,
    certificate_path,
)


class RecordedEnvironment:
    """Journal only actual reads and commands, including controller motion."""

    def __init__(self, backend, max_rows):
        self.backend = backend
        self.commands = []
        self.events = []
        metadata = backend.rpc.call("env.get_env_meta")
        self.max_steps = min(max_rows, int(metadata["max_episode_steps"]))
        self.task_instruction = backend.rpc.call("env.get_task_language")

    @property
    def action_steps(self):
        return len(self.commands)

    def event(self, kind, **fields):
        self.events.append(dict(type=kind, after=self.action_steps, **fields))

    def native_observation(self):
        value = self.backend.rpc.call("env.get_obs", timeout_s=300)
        self.event("observe")
        return value

    def get_obs(self):
        return native_observation_to_wam(self.native_observation())

    def snapshot(self):
        return planner_snapshot(
            self.native_observation(), action_step=self.action_steps
        )

    def capture_state(self):
        value = self.backend.capture_state()
        self.event("state")
        return value

    def solved(self):
        value = self.backend.check()
        self.event("check")
        return bool(value)

    def stopped(self):
        receipt = self.backend.last_receipt or {}
        return bool(
            self.action_steps >= self.max_steps
            or receipt.get("termination_reason")
            in {"native_termination", "simulator_budget", "measurement_error"}
        )

    def take_action(self, row, *, action_type):
        if action_type != "qpos":
            raise ValueError("Native absolute joint commands required")
        self.backend.execute(row)
        self.commands.append(np.asarray(row, np.float32).copy())
        self.event("command", index=self.action_steps - 1)

    def gripper_diagnostics(self):
        return {}

    def observe(self, *, steps, policy_targets):
        # Session.observe already computed the ordinary home/open target.
        import io
        from PIL import Image

        executed, samples = 0, []

        def sample():
            stream = io.BytesIO()
            Image.fromarray(self.get_obs()["observation"]["head_camera"]["rgb"]).save(
                stream, format="PNG"
            )
            samples.append(dict(step=self.action_steps, png=stream.getvalue()))

        sample()
        for _ in range(steps):
            if self.stopped() or self.solved():
                break
            self.take_action(policy_targets, action_type="qpos")
            executed += 1
            if executed % 7 == 0:
                sample()
        if executed and executed % 7:
            sample()
        return dict(
            observed_steps=executed,
            executed_rows=0,
            samples=samples,
            observation_frames=[s["step"] for s in samples],
        )


def collect_online_records(
    policy,
    factory,
    *,
    identity,
    model,
    memory,
    steps,
    task_spec,
    output,
    max_rows=448,
    max_turns=128,
    max_records=4,
):
    """Run full RPent and retain every executed manipulation, even on failure.

    Missing private bindings do not block policy execution. Such records retain
    their reconstruction provenance, but receive no invented physical labels.
    Certification and on-policy resampling are separate admission boundaries.
    """
    from awam.evaluation.episode import evaluate_episode
    from awam.planner.primitives import source_primitive_action

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records, decisions = [], []
    error = None
    backend = factory(identity)
    try:
        environment = RecordedEnvironment(backend, max_rows)
        session = RoboDojoPrimitiveSession(
            environment, policy, output / "actions", record_transitions=True
        )
    except BaseException:
        backend.close()
        raise

    def execute(planned, **controllers):
        composition = source_primitive_action(planned.step.left, planned.step.right)
        binding_error = None
        try:
            binding = resolve_native_binding(
                composition, task_spec, condition=planned, catalog=steps
            )
        except ValueError as error:
            binding_error = str(error)
        else:
            # Generic source capture has no operation targets or reward labels.
            # Reward binding is deferred until a reconstructed RL branch runs.
            if factory.binding.get("measurement_only"):
                binding_error = "Private labels deferred to reconstructed branch"
        if binding_error is None:
            backend.rebind(binding)
            environment.event("rebind", binding=binding)
        before = environment.capture_state()
        observation = environment.get_obs()
        start = environment.action_steps
        prefix_events = list(environment.events)
        cursor = len(environment.events)
        result = session.execute(planned, **controllers)
        after = environment.capture_state()
        next_observation = environment.get_obs()
        continuation = []
        for event in environment.events[cursor:]:
            event = dict(event, after=event["after"] - start)
            if event["type"] == "command":
                event["index"] -= start
            continuation.append(event)
        path = None
        record_error = None
        if environment.action_steps > start:
            try:
                path = write_record(
                    output / f"record_{start:04d}",
                    identity=identity,
                    instruction=planned.condition,
                    composition=composition,
                    prefix_commands=np.asarray(
                        environment.commands[:start], np.float32
                    ).reshape(-1, 14),
                    prefix_events=prefix_events,
                    boundary_state=before,
                    boundary_observation=observation,
                    reference_commands=np.asarray(
                        environment.commands[start:], np.float32
                    ),
                    reference_events=continuation,
                    reference_state=after,
                    reference_observation=next_observation,
                    max_prefix_rows=max_rows,
                )
            except ValueError as error:
                record_error = str(error)
                write_json(
                    output / f"unverified_{start:04d}.json",
                    dict(
                        instruction=planned.condition,
                        composition=composition,
                        reason=record_error,
                        boundary_state=before,
                        reference_state=after,
                        prefix_events=prefix_events,
                        reference_events=continuation,
                    ),
                )
            else:
                records.append(project_path(path))
        decisions.append(
            dict(
                instruction=planned.condition,
                condition_id=planned.released_step_id,
                record=project_path(path) if path else None,
                binding_error=binding_error,
                record_error=record_error,
                executed_rows=environment.action_steps - start,
                private_outcome=backend.last_receipt if binding_error is None else None,
                controller_lanes=controllers,
            )
        )
        # Session returns robot motion facts, never privileged outcomes.
        return result

    try:
        from awam.adapters.robodojo.catalog import bind_task_conditions

        steps, capabilities = bind_task_conditions(
            steps, memory.resolve_task(identity["task"]), environment.task_instruction
        )
        result = evaluate_episode(
            model=model,
            steps=steps,
            execute_primitive=execute,
            task_success=environment.solved,
            evaluation_stopped=lambda: session.stopped()
            or session.calls >= max_records,
            recover_arms=session.recover,
            reset_arms=session.reset,
            observe_scene=session.observe,
            capture_state=environment.snapshot,
            task_instruction=environment.task_instruction,
            task=identity["task"],
            benchmark="robodojo",
            output_dir=output / "loop",
            layered_memory=memory,
            memory_enabled=True,
            max_turns=max_turns,
            execution_steps=28,
            seed=identity["scene_seed"],
            checkpoint_identity=identity["wam_checkpoint_sha256"],
            runtime_capabilities=capabilities,
        )
        error = result.error
    except BaseException as exception:
        error = f"{type(exception).__name__}: {exception}"
        if not isinstance(exception, Exception):
            raise
    finally:
        np.savez_compressed(
            output / "commands.npz",
            commands=np.asarray(environment.commands, np.float32).reshape(-1, 14),
        )
        write_json(output / "events.json", environment.events)
        source = dict(
            schema="awam-native-primitive-source/v1",
            status=(
                ("SOURCE_PARTIAL" if error else "SOURCE_COLLECTED")
                if records
                else "NO_RECORDS"
            ),
            identity=identity,
            records=records,
            decisions=decisions,
            executed_rows=environment.action_steps,
            executed_wam_blocks=session.calls,
            raw_commands="commands.npz",
            raw_events="events.json",
            raw_transitions="actions/transitions.jsonl",
            source_binding=factory.binding,
            source_hashes=factory.source_hashes,
            physics_device=factory.physics_device,
            sim_device=factory.device,
            render_profile=factory.render_profile,
            planner_error=error,
        )
        try:
            write_json(output / "source.json", source)
        finally:
            backend.close()
    if any(
        file_sha256(ROOT / path) != sha for path, sha in factory.source_hashes.items()
    ):
        raise ValueError("Native source changed during online collection")
    return source


def propose_record_intents(
    *,
    model,
    memory,
    steps,
    task,
    task_instruction,
    observation,
    feedback,
    count,
    output,
):
    """Use native RPent tools to choose branches without claiming execution.

    Each tool invocation is deferred to the independent snapshot rollout. No
    fabricated motion, reward or completion is returned to the Agent.
    """
    import io
    import json
    from PIL import Image
    from awam.evaluation.episode import evaluate_episode
    from train_awam.post_training.run_artifacts import serializable

    snapshot = {}
    for camera, key in (
        ("head_camera", "_image_bytes"),
        ("left_camera", "_image_cam_bytes"),
        ("right_camera", "_image_wrist_bytes"),
    ):
        stream = io.BytesIO()
        Image.fromarray(observation["observation"][camera]["rgb"]).save(
            stream, format="PNG"
        )
        snapshot[key] = stream.getvalue()
    intents = []

    def defer(planned, **controllers):
        if controllers.get("reset_arm") is not None:
            return dict(
                executed_rows=0,
                error="Branch sampling requires an unchanged complete manipulation invocation",
            )
        if planned.condition not in intents:
            intents.append(planned.condition)
        return dict(
            executed_rows=0,
            branch_deferred=True,
            message="Intent retained for independent same-state rollout; no motion performed. Choose a distinct supported intent if more are requested.",
        )

    result = evaluate_episode(
        model=model,
        steps=steps,
        execute_primitive=defer,
        task_success=lambda: False,
        evaluation_stopped=lambda: len(intents) >= count,
        capture_state=lambda: snapshot,
        task_instruction=task_instruction,
        task=task,
        benchmark="robodojo",
        output_dir=output,
        layered_memory=memory,
        memory_enabled=True,
        max_turns=128,
        runtime_capabilities=f"Record branch collection requests {count} distinct supported invocations. "
        "All branches start from the displayed state. Commands are deferred, not executed here. "
        "Previous public branch feedback: " + json.dumps(serializable(feedback)),
    )
    if len(intents) != count:
        raise ValueError(
            f"RPent supplied {len(intents)}/{count} branch intents: {result.error}"
        )
    return intents


class RecordCollector:
    """One reconstructed Record, independent worlds for J rounds and K intents."""

    def __init__(self, training, context, version, directory, owned):
        self.training = training
        self.context = context
        self.version = version
        self.directory = directory
        self.owned = owned

    def collect(self):
        torch.cuda.set_device(self.training.args.device)
        self.task = self.context["task"]
        self.released = self.context["released"]
        self.directory.mkdir(parents=True, exist_ok=False)
        from train_awam.post_training.robodojo.primitive_records import (
            verify_certificate,
            load_rgb_calibration,
            calibrate_record_rgb,
        )

        observers = [
            {k: v for k, v in binding.items() if k != "coarse_reward"}
            for binding in self.context["bindings"].values()
            if binding["operations"]
        ]
        self.factory = self.make_factory(observers, "native_worlds")
        if self.training.args.reward_mode == "fine":
            verify_certificate(self.context["prefix_record"], self.factory)
        calibration = self.context.get("rgb_calibration")
        if not calibration:
            calibration = calibrate_record_rgb(
                self.context["prefix_record"], self.factory,
                Path(self.context["prefix_record"]).parent / "_rgb_calibration"
                / self.factory.simulator_identity_sha256,
            )
        self.rgb_noise = load_rgb_calibration(calibration, self.factory)

        self.backend, self.live, _ = self.rebuild()
        self.owned.append(self.backend)
        self.rpc = self.backend.rpc
        self.initial = dict(observation=self.live, state=self.backend.capture_state())
        self.task_language = self.rpc.call("env.get_task_language")
        environment = self.rpc.call("env.get_env_meta")
        if (
            environment["task"] != self.task
            or environment["layout"] != self.context["layout"]
        ):
            if self.backend:
                self.backend.close()
            raise ValueError(
                "Native environment task/layout does not match collection context"
            )
        write_json(self.directory / "environment.json", environment)
        self.snapshot = self.initial["state"]
        write_json(self.directory / "initial_snapshot.json", self.snapshot)
        self.snapshot_id = hashlib.sha256(
            json.dumps(self.snapshot, sort_keys=True).encode()
        ).hexdigest()

        self.source_instruction = json.loads(
            Path(self.context["prefix_record"]).read_text()
        )["instruction"]
        self.proposal_count = 0
        self.behavior_parameters_sha256 = self.training.old_identity()
        with self.training.model_lock:
            head_snapshot = getattr(self.training.head, "sampler_snapshot_path", None)
            if head_snapshot is None:
                head_snapshot = (
                    self.training.out
                    / "head_snapshots"
                    / f"version_{self.version:06d}.pt"
                )
                if not head_snapshot.exists():
                    head_snapshot.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            name: value.detach().cpu()
                            for name, value in self.training.head.state_dict().items()
                        },
                        head_snapshot,
                    )
            self.head_snapshot_sha256 = file_sha256(head_snapshot)

        try:
            episodes = collect_multi_intent(
                propose=self.propose,
                restore=self.restore,
                rollout=self.rollout,
                feedback=lambda batch: [
                    {
                        "instruction": e["instruction"],
                        "observed_memory": e.get("memory_feedback"),
                        "physical_prediction": e["chunks"][-1]["physical_prediction"],
                        "executed_rows": sum(c["executed_rows"] for c in e["chunks"]),
                        "observed_proprio": e["chunks"][-1]["next_observation"][
                            "joint_action"
                        ]["vector"],
                    }
                    for e in batch
                ],
                snapshot=self.snapshot,
                snapshot_id=self.snapshot_id,
                memory_identity=self.training.memory_hashes,
                policy_identity=self.training.old_identity,
                policy_version=self.version,
                rounds=self.training.args.rounds,
                intents=context_intents(self.context, self.training.args.intents),
            )
            if not episodes:
                raise CollectionRejected(
                    "No applicable intent at this reconstructed Record"
                )
            return episodes
        finally:
            if self.backend:
                self.backend.close()

    def make_factory(self, observers, name):
        return NativePrefixFactory(
            self.training.root,
            self.directory / name,
            task=self.task,
            layout=self.context["layout"],
            binding=self.context["prefix_binding"],
            device=self.context.get("sim_device", self.training.args.sim_device),
            physics_device=self.context["physics_device"],
            timeout=self.training.args.environment_timeout,
            render_profile=self.context["render_profile"],
            source_simulator_identity_sha256=self.context["prefix_identity"][
                "simulator_identity_sha256"
            ],
            observer_bindings=observers,
        )

    def rebuild(self):

        # Optional fine-label observers cannot block coarse training.
        # Every new world must still restore the actual physical state.
        for attempt in range(3):
            try:
                return reconstruct(
                    self.context["prefix_record"],
                    self.factory,
                    tolerance=self.context["prefix_tolerance"],
                    rgb_noise=self.rgb_noise,
                    check_rgb=True,
                )
            except (ValueError, RuntimeError) as error:
                if self.training.args.reward_mode == "auto":
                    if self.factory.observer_bindings and attempt == 0:
                        write_json(
                            self.directory / "observer_fallback.json",
                            dict(
                                error=str(error),
                                action="restore_without_optional_fine_observers",
                            ),
                        )
                        self.factory = self.make_factory([], "native_worlds_fallback")
                        continue
                    raise CollectionRejected(
                        "Record reconstruction failed: " + str(error)
                    ) from error
                if not str(error).startswith(
                    "Live RGB exceeds independent noise range:"
                ):
                    raise
                write_json(
                    self.directory
                    / f"sensor_rejection_{self.factory.counter:04d}.json",
                    dict(
                        error=str(error),
                        attempt=attempt + 1,
                        max_attempts=3,
                        optimizer_steps_in_attempt=0,
                    ),
                )
                if attempt == 2:
                    raise CollectionRejected(str(error)) from error

    def propose(self, feedback, k):

        # The default uses the actual task Agent's saved invocation.
        # Reuse its state, never an old trajectory as fresh RL data.
        if (
            self.training.args.rounds == 1
            and k == 1
            and (self.source_instruction in self.released or len(self.released) == 1)
        ):
            result = [
                (
                    self.source_instruction
                    if self.source_instruction in self.released
                    else next(iter(self.released))
                )
            ]
            proposal_source = (
                "record_invocation"
                if self.source_instruction in self.released
                else "explicit_record_counterfactual"
            )
        else:
            result = propose_record_intents(
                model=NativeAuditedApiModel.from_config(
                    self.training.planner_config, benchmark="robodojo"
                ),
                memory=self.training.memory,
                steps=list(self.released.values()),
                task=self.task,
                task_instruction=self.task_language,
                observation=self.initial["observation"],
                feedback=feedback,
                count=k,
                output=self.directory / f"planner_{self.proposal_count}",
            )
            proposal_source = "RPent"
        write_json(
            self.directory / f"proposals_{self.proposal_count}.json",
            {
                "intents": result,
                "feedback": feedback,
                "source": proposal_source,
            },
        )
        self.proposal_count += 1
        return result

    def restore(self, _):

        if self.backend is None:
            self.backend, self.live, _ = self.rebuild()
            self.owned.append(self.backend)
        self.rpc = self.backend.rpc
        return self.snapshot_id

    def rollout(self, instruction, j, k, version):

        binding = self.context["bindings"][instruction]
        try:
            begin = self.backend.rebind(binding)
        except (ValueError, RuntimeError) as error:
            if self.training.args.reward_mode != "auto":
                raise
            write_json(
                self.directory / f"binding_fallback_{j}_{k}.json",
                dict(error=str(error), instruction=instruction),
            )
            begin = self.backend.rebind(measurement_binding(coarse_reward=True))
        if begin.get("applicable") is False:
            write_json(
                self.directory / f"not_applicable_{j}_{k}.json",
                dict(
                    instruction=instruction,
                    reason="optional reference absent in native layout",
                    inapplicable_sides=begin.get("inapplicable_sides", []),
                    executed_rows=0,
                    optimizer_steps=0,
                ),
            )
            raise IntentNotApplicable(
                "Condition not applicable to this reconstructed layout"
            )
        if self.training.args.reward_mode == "fine" and (
            not begin.get("entry_conditions")
            or not all(value is True for value in begin["entry_conditions"].values())
        ):
            raise CollectionRejected(
                "Released intent prerequisites are not established at this certified start"
            )
        from train_awam.post_training.robodojo.primitive_records import _compare

        try:
            _compare(
                self.snapshot,
                self.backend.capture_state(),
                self.context["prefix_tolerance"],
            )
        except ValueError as error:
            if self.training.args.reward_mode == "auto":
                raise CollectionRejected(
                    "Binding changed reconstructed state: " + str(error)
                ) from error
            raise
        # Each restored branch consumes that world's synchronized RGB
        # and proprio, never another branch's cached sensor readings.
        observation = begin.get("observation", self.live)
        restored_world = dict(
            native_process_pid=self.backend.process.pid,
            directory=str(self.backend.directory),
            observation_source="fresh_native_reconstruction",
        )
        chunks = []
        reward_sum = 0.0
        candidate = self.directory / f"candidate_{j}_{k}"
        candidate.mkdir()
        try:
            for index in range((self.training.args.horizon + 27) // 28):
                chunk, receipt = self._sample_chunk(
                    observation,
                    instruction,
                    version=version,
                    j=j,
                    k=k,
                    index=index,
                    remaining_rows=self.training.args.horizon
                    - sum(c["executed_rows"] for c in chunks),
                    candidate=candidate,
                )
                chunks.append(chunk)
                reward_sum += sum(receipt["rewards"])
                observation = receipt["observation"]
                if receipt["terminal"]:
                    break
            finish = self.rpc.call("primitive.finish", timeout_s=300)
        except BaseException:
            try:
                self.rpc.call("primitive.abort")
            except Exception as cleanup_error:
                write_json(
                    candidate / "abort_error.json",
                    dict(error=f"{type(cleanup_error).__name__}: {cleanup_error}"),
                )
            raise
        self._write_physical_evidence(chunks, candidate, begin, finish)
        with self.training.model_lock, torch.no_grad():
            bootstrap = float(
                self.training.critic(
                    observation_features(observation).to(self.training.args.device)
                )
            )
        episode = {
            "context_id": self.context["context_id"],
            "task": self.task,
            "layout": self.context["layout"],
            "condition_id": self.released[instruction].released_step_id,
            "instruction": instruction,
            "policy_version": version,
            "start_identity": self.snapshot_id,
            "restored_world": restored_world,
            "complete": True,
            "reward_verified": True,
            "return_value": reward_sum,
            "bootstrap_value": bootstrap,
            "chunks": chunks,
            "action_mode": "original",
        }
        self._record_memory(episode, observation, j, k, candidate)
        try:
            if self.training.args.stream_updates:
                from train_awam.post_training.fpo_plus_plus import (
                    certify_behavior_batch,
                )

                with self.training.model_lock:
                    certify_behavior_batch(
                        self.training.policy,
                        self.training.actor,
                        self.training.critic,
                        [episode],
                        identity=self.behavior_parameters_sha256,
                        output=candidate,
                    )
        finally:
            # Persist the proof together with its rollout. If certification
            # fails, retain the raw data without admitting it to training.
            torch.save(episode, candidate / "rollout.pt")
        write_json(candidate / "outcome.json", finish)
        if self.backend:
            self.backend.close()
            self.backend = None
        return episode

    def _sample_chunk(
        self,
        observation,
        instruction,
        *,
        version,
        j,
        k,
        index,
        remaining_rows,
        candidate,
    ):
        with self.training.model_lock:
            condition = self.training.policy.build_condition(observation, instruction)
            seed = (
                930000
                + version * 1000000
                + self.context["seed_offset"]
                + j * 10000
                + k * 100
                + index
            )
            action, trace = self.training.actor.sample(condition, seed=seed)
            from awam.execution.physical_review import (
                physical_probabilities,
            )

            with torch.no_grad():
                parameter = next(self.training.head.parameters())
                probabilities = physical_probabilities(
                    self.training.head(
                        trace["world_feature"].to(parameter),
                        trace["action"].to(parameter).reshape(1, 32, 14),
                    ),
                    self.training.head.training_mask,
                )
            prediction = dict(
                source="imagined_physical_head",
                policy_version=version,
                parameters_sha256=self.behavior_parameters_sha256,
                head_checkpoint_sha256=self.head_snapshot_sha256,
                world_feature_sha256=digest(trace["world_feature"]),
                action_sha256=digest(trace["action"]),
                probabilities=probabilities,
            )
            if index == 0 and self.training.args.reward_mode == "fine":
                write_json(
                    candidate / "cfm_native_forward.json",
                    self.training.actor.validate_native_cfm(condition, trace),
                )
        rows = min(28, remaining_rows)
        commands = self.training.policy.denormalize(action)[:rows]
        receipt = self.rpc.call(
            "primitive.execute",
            kwargs={"commands": commands.tolist()},
            timeout_s=1200,
        )
        n = receipt["executed_rows"]
        features = torch.tensor(receipt["critic_features"], dtype=torch.float32)
        with self.training.model_lock, torch.no_grad():
            values = self.training.critic(features.to(self.training.args.device)).cpu()
        trace["valid_rows"] = torch.arange(32) < n
        with self.training.model_lock, torch.no_grad():
            trace["old_terms"] = self.training.actor.recompute(condition, trace).cpu()
        physical = receipt["outcome"]
        if (
            physical.get("schema") != "robodojo-primitive-outcome/v1"
            or not physical["reward_verified"]
        ):
            raise CollectionRejected(
                "Unverified native Primitive outcome cannot train actor/critic"
            )
        if any(value is None for value in receipt["rewards"]):
            raise CollectionRejected(
                "Unverified native temporal rewards cannot train the critic"
            )
        target = torch.tensor(physical["target"])
        from awam.execution.physical_head import executed_prefix_mask

        chunk = {
            "observation": observation,
            "next_observation": receipt["observation"],
            "condition_identity": condition.identity,
            "trace": trace,
            "world_feature": trace["world_feature"],
            "world_feature_source": "native_one_pass_cache",
            "executed_rows": n,
            "physical_target": target,
            "physical_mask": torch.tensor(
                executed_prefix_mask(physical["mask"], n, target=physical["target"])
            ),
            "label_scope": physical.get("label_scope", "collision_free_primitive"),
            "critic_features": features,
            "old_values": values,
            "rewards": receipt["rewards"],
            "terminated": receipt["terminated"],
            "physical_evidence": {},
            "physical_prediction": prediction,
            "reward_source": physical.get("reward_source", "native_primitive"),
        }
        chunk["native_interval"] = {
            k: receipt[k]
            for k in (
                "physics_step_begin",
                "physics_step_end",
                "forbidden_step_begin",
                "forbidden_step_end",
            )
        }

        return chunk, receipt

    def _write_physical_evidence(self, chunks, candidate, begin, finish):
        if not finish["verified"]:
            raise ValueError("Native outcome lacks complete physical monitoring")
        safety = finish["safety"]
        for index, c in enumerate(chunks):
            ref = candidate / f"physical_{index}.json"
            write_json(
                ref,
                {
                    "verification": "VERIFIED",
                    "condition_identity": c["condition_identity"],
                    "target": c["physical_target"].tolist(),
                    "mask": c["physical_mask"].tolist(),
                    "label_scope": c["label_scope"],
                    "world_feature_sha256": digest(c["world_feature"]),
                    "action_sha256": digest(c["trace"]["action"]),
                    "executed_rows": c["executed_rows"],
                    "collision_policy_id": (
                        "native_robot_scene_contact_coverage/v1"
                        if c["physical_mask"].any()
                        else "no_physical_labels"
                    ),
                    "safety": safety,
                    "native_audit_directory": begin["native_audit_directory"],
                    "native_interval": c["native_interval"],
                    "scope": "Available measured Primitive labels; task progress rewards do not label Primitive success",
                },
            )
            c["physical_evidence"] = {
                "verification": "VERIFIED",
                "source": "executed_outcome",
                "ref": str(ref),
                "sha256": file_sha256(ref),
            }

    def _record_memory(self, episode, observation, j, k, candidate):
        chunks = episode["chunks"]
        instruction = episode["instruction"]
        from types import SimpleNamespace
        from awam.execution.physical_review import PhysicalPrediction
        from awam.memory.physical_feedback import PhysicalExperienceMemory

        # Restored branches own separate instance Memory. Observations
        # from one world cannot become current progress in another.
        try:
            experience = PhysicalExperienceMemory(
                candidate / "instance_memory.jsonl",
                task=self.task,
                evidence_root=candidate,
            )
            forecast = chunks[-1]["physical_prediction"]
            prediction = PhysicalPrediction(
                invocation_id=hashlib.sha256(
                    (
                        forecast["world_feature_sha256"]
                        + forecast["action_sha256"]
                        + instruction
                    ).encode()
                ).hexdigest(),
                checkpoint_sha256=self.head_snapshot_sha256,
                **forecast["probabilities"],
            )
            observed = experience.record_observation(
                observation,
                executed_rows=sum(c["executed_rows"] for c in chunks),
            )
            memory_feedback = experience(
                SimpleNamespace(condition=instruction),
                prediction,
                dict(
                    executed_rows=sum(c["executed_rows"] for c in chunks),
                    observed_evidence=observed,
                ),
            )
            episode["memory_feedback"] = dict(
                memory_feedback,
                scope="independent_same_start_branch",
                start_identity=self.snapshot_id,
                round=j,
                intent=k,
            )
        except Exception as error:
            episode["memory_update_error"] = f"{type(error).__name__}: {error}"


class RecordPreparation:
    """Collect RPent sources sequentially and certify independent worlds in parallel."""

    def __init__(self, args):
        self.args = args
        self.root = Path(__file__).resolve().parents[3]
        self.out = args.output.resolve()
        self.stop = threading.Event()

    def run(self):
        import signal

        previous_signal_handler = signal.getsignal(signal.SIGTERM)
        self.out.mkdir(parents=True, exist_ok=False)

        self.status = dict(
            status="PREFLIGHT", optimizer_steps=0, sources={}, contexts=[]
        )

        write_json(self.out / "status.json", self.status)

        self.lock = threading.Lock()

        try:
            signal.signal(signal.SIGTERM, self.terminate)
            self.initialize()
            self.status["status"] = "PREPARING_RECORDS"
            write_json(self.out / "status.json", self.status)

            source_contexts = []
            with ThreadPoolExecutor(
                max_workers=self.args.certification_workers
            ) as executor:
                futures = []
                for row in self.plan:
                    identifier = row["source_id"]
                    self.update(identifier, dict(status="COLLECTING_WAM_SOURCE"))
                    try:
                        source = self.collect_source(row)
                        self.update(
                            identifier,
                            dict(
                                source_status=source["status"],
                                planner_error=source.get("planner_error"),
                            ),
                        )
                        if self.args.split == "train":
                            for relative in source["records"]:
                                path = self.root / relative
                                source_contexts.append(
                                    dict(
                                        context_id=f"{identifier}_{path.parent.name}_{file_sha256(path)[:12]}",
                                        task=row["task"],
                                        layout=row["layout"],
                                        prefix_record=relative,
                                        source_binding=source["source_binding"],
                                        physics_device=row["physics_device"],
                                        render_profile=source.get(
                                            "render_profile", "default"
                                        ),
                                        sim_device=self.args.sim_device,
                                    )
                                )
                            write_json(
                                self.out / "source_contexts.json", source_contexts
                            )
                        if self.args.collect_only:
                            self.update(
                                identifier,
                                dict(
                                    status=source["status"],
                                    executed_rows=source["executed_rows"],
                                    planner_error=source.get("planner_error"),
                                ),
                            )
                        else:
                            futures.append(
                                (
                                    identifier,
                                    executor.submit(self.certify_source, row, source),
                                )
                            )
                    except Exception as error:
                        self.update(
                            identifier,
                            dict(
                                status="ERROR",
                                error=f"{type(error).__name__}: {error}",
                                retained_source=self.out
                                / "sources"
                                / identifier
                                / "source.json",
                            ),
                        )
                        # Other tasks and already collected Records remain usable.
                        continue
                for identifier, future in futures:
                    try:
                        future.result()
                    except Exception as error:
                        self.update(
                            identifier,
                            dict(
                                status="ERROR", error=f"{type(error).__name__}: {error}"
                            ),
                        )
            if (
                file_sha256(self.memory.root / "release_manifest.json")
                != self.memory_sha
                or file_sha256(Path(__file__)) != self.producer_sha
            ):
                raise ValueError("Memory or producer changed during preparation")
            required = "SOURCE_COLLECTED" if self.args.collect_only else "CERTIFIED"
            passed = all(
                row["status"] == required for row in self.status["sources"].values()
            )
            self.status.update(
                status=(
                    (
                        "PASS_SOURCE_COLLECTION"
                        if self.args.collect_only
                        else "PASS_RECORD_PREPARATION"
                    )
                    if passed
                    else "INCOMPLETE"
                ),
                policy_version=self.version,
            )
            write_json(self.out / "status.json", self.status)
            if not passed:
                raise SystemExit(1)
        except BaseException as error:
            if not isinstance(error, SystemExit):
                self.status.update(
                    status="ERROR", error=f"{type(error).__name__}: {error}"
                )
                write_json(self.out / "status.json", self.status)
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_signal_handler)

    def terminate(self, signum, frame):
        self.stop.set()
        raise KeyboardInterrupt("Record preparation terminated")

    def update(self, identifier, row, contexts=None):
        with self.lock:
            self.status["sources"].setdefault(identifier, {}).update(row)
            if contexts:
                self.status["contexts"].extend(contexts)
            write_json(self.out / "contexts.json", self.status["contexts"])
            write_json(self.out / "status.json", self.status)

    def certify_source(self, row, source):
        if self.stop.is_set():
            raise InterruptedError("Record preparation cancelled")
        identifier = row["source_id"]
        if (
            source["status"] not in {"SOURCE_COLLECTED", "SOURCE_PARTIAL"}
            or not source["records"]
        ):
            self.update(
                identifier,
                dict(
                    status="NO_ADMISSIBLE_RECORDS",
                    executed_rows=source["executed_rows"],
                ),
            )
            return
        records = source["records"]
        order = list(dict.fromkeys(records[:1] + records[-1:] + records[1:-1]))
        accepted = []
        rejected = []
        quota = self.args.records_per_source
        for relative in order:
            path = (self.root / relative).resolve()
            directory = self.out / "certification" / identifier / Path(path).parent.name
            metadata = json.loads(path.read_text())
            catalog = load_memory_conditions(
                self.memory.root, self.memory.resolve_task(row["task"])
            )
            matches = [c for c in catalog if c.condition == metadata["instruction"]]
            try:
                if len(matches) != 1:
                    raise ValueError(
                        "Actual invocation requires its episode-grounded catalog"
                    )
                observer = resolve_native_binding(
                    metadata["composition"],
                    self.bindings.get(self.memory.resolve_task(row["task"]), {}),
                    condition=matches[0],
                    catalog=catalog,
                )
            except ValueError as error:
                write_json(
                    directory / "training_gap.json",
                    dict(record=path, reason=str(error)),
                )
                rejected.append(path)
                continue
            factory = NativePrefixFactory(
                self.root,
                directory / "native",
                task=row["task"],
                layout=row["layout"],
                binding=source["source_binding"],
                device=self.args.sim_device,
                physics_device=row["physics_device"],
                source_simulator_identity_sha256=metadata["identity"][
                    "simulator_identity_sha256"
                ],
                observer_bindings=[observer],
            )
            if factory.source_hashes != source["source_hashes"]:
                raise ValueError("Source revision changed")
            self.update(
                identifier,
                dict(
                    status="CERTIFYING",
                    record=path,
                    accepted=len(accepted),
                    quota=quota,
                ),
            )
            certificate = certify_source_record(
                path,
                factory,
                directory / "calibration",
                capture_interval=self.args.capture_interval,
                stop_event=self.stop,
            )
            if certificate is None:
                rejected.append(path)
                continue
            accepted.append(
                dict(
                    context_id=identifier + "_" + Path(path).parent.name,
                    task=row["task"],
                    layout=row["layout"],
                    prefix_record=str(Path(path).relative_to(self.root)),
                    certificate=str(
                        certificate_path(
                            path, factory.simulator_identity_sha256
                        ).relative_to(self.root)
                    ),
                    sim_device=self.args.sim_device,
                    condition_ids=[matches[0].released_step_id],
                )
            )
            if len(accepted) >= quota:
                break
        self.update(
            identifier,
            dict(
                status=(
                    "CERTIFIED"
                    if len(accepted) >= quota
                    else "INSUFFICIENT_CERTIFIED_RECORDS"
                ),
                records=len(records),
                accepted=len(accepted),
                rejected=rejected,
                quota=quota,
            ),
            accepted,
        )

    def initialize(self):
        import yaml
        from awam.execution.executor import (
            PrimitiveWAMDeployment,
            load_native_policy,
        )
        from awam.execution.physical_review import load_stage2_physical_head

        self.memory = LayeredPlannerMemory(
            self.root / "train_awam/data/prior_memory_robodojo",
            benchmark="robodojo",
        )
        self.memory.verify_integrity()
        self.memory_sha = file_sha256(self.memory.root / "release_manifest.json")
        self.bindings = yaml.safe_load(
            (self.root / "train_awam/configs/robodojo/native_bindings.yaml").read_text()
        )["tasks"]
        requested = (
            task_collection_plan(self.root)
            if self.args.all_tasks
            else json.loads(self.args.plan.read_text())
        )
        requested = requested[self.args.shard_index :: self.args.shard_count]
        write_json(self.out / "requested_tasks.json", requested)
        if not isinstance(requested, list) or not requested:
            raise ValueError("Nonempty source plan required")
        identifiers = [
            row.get("source_id") for row in requested if isinstance(row, dict)
        ]
        if len(identifiers) != len(requested) or len(set(identifiers)) != len(
            identifiers
        ):
            raise ValueError("Unique source IDs required across the entire plan")
        self.plan = []
        for row in requested:
            try:
                self.plan.extend(resolve_source_plan([row], self.memory))
            except (ValueError, FileNotFoundError) as error:
                self.update(
                    row["source_id"],
                    dict(
                        status="UNSUPPORTED",
                        error=f"{type(error).__name__}: {error}",
                    ),
                )
        if not self.plan:
            self.status.update(status="INCOMPLETE")
            write_json(self.out / "status.json", self.status)
            raise SystemExit(1)
        self.planner_config = None
        sys.path.insert(0, str(self.root / "third_party/RPent"))
        from awam.planner.models.api import ApiPlannerConfig

        self.planner_config = ApiPlannerConfig.from_yaml(self.args.planner_config)
        self.planner_config.install_credentials()
        config = PrimitiveWAMDeployment(
            checkpoint=self.args.checkpoint.resolve(),
            dataset_stats=self.root
            / "train_wam/configs/data/normalization_robodojo.json",
            model_base=self.root / "ckpts",
            deployment_config=self.args.deployment_config.resolve(),
            device=self.args.device,
            seed=42,
            action_checkpoint=(
                self.args.policy_checkpoint / "action.pt"
                if self.args.policy_checkpoint
                else None
            ),
        )
        self.identity = config.identity()
        self.version = 0
        if self.identity["inference_mode"] != "one_pass_future_cache":
            raise ValueError("Source world features require the official one-pass path")
        if self.args.policy_checkpoint:
            _, _, manifest = load_stage2_physical_head(
                self.args.policy_checkpoint,
                base_wam_sha256=self.identity["checkpoint_sha256"],
            )
            self.version = manifest["policy_version"]
        self.producer_sha = file_sha256(Path(__file__))
        write_json(
            self.out / "plan.json",
            dict(
                sources=self.plan,
                deployment=self.identity,
                policy_version=self.version,
                memory_manifest_sha256=self.memory_sha,
                producer_sha256=self.producer_sha,
                split=self.args.split,
                capture_interval_s=self.args.capture_interval,
                max_source_rows_per_stage=self.args.max_rows,
                max_prefix_rows=self.args.max_prefix_rows,
                independent_worlds=3,
                calibration_states=["boundary", "reference"],
                frames_per_world=12,
                max_sensor_attempts=3,
            ),
        )
        self.status["status"] = "LOADING_SOURCE_WAM"
        write_json(self.out / "status.json", self.status)
        self.policy = load_native_policy(config)
        self.policy.model.eval().requires_grad_(False)

    def collect_source(self, row):
        identifier = row["source_id"]
        initial_binding = row["binding"]
        factory = NativePrefixFactory(
            self.root,
            self.out / "native_sources" / identifier,
            task=row["task"],
            layout=row["layout"],
            binding=initial_binding,
            device=self.args.sim_device,
            physics_device=row["physics_device"],
        )
        source_identity = dict(
            task=row["task"],
            scene_seed=row["layout"],
            split=self.args.split,
            source_lineage_id=f"native_wam/{identifier}/layout{row['layout']}",
            action_origin=ORIGIN,
            wam_checkpoint_sha256=self.identity["checkpoint_sha256"],
            normalization_sha256=self.identity["dataset_stats_sha256"],
            action_checkpoint_sha256=self.identity["action_checkpoint_sha256"],
            policy_version=self.version,
            source_kind="full RPent online Agent/Toolkit/Memory",
            memory_manifest_sha256=self.memory_sha,
            producer_sha256=self.producer_sha,
            simulator_identity_sha256=factory.simulator_identity_sha256,
        )
        from awam.planner.models.api import NativeAuditedApiModel
        from train_awam.post_training.robodojo.collection import (
            collect_online_records,
        )

        source = collect_online_records(
            self.policy,
            factory,
            identity=source_identity,
            model=NativeAuditedApiModel.from_config(
                self.planner_config, benchmark="robodojo"
            ),
            memory=self.memory,
            steps=load_memory_conditions(self.memory.root, row["task"]),
            task_spec=self.bindings.get(self.memory.resolve_task(row["task"]), {}),
            output=self.out / "sources" / identifier,
            max_rows=self.args.max_prefix_rows + self.args.max_rows,
            max_turns=self.args.max_turns,
            max_records=self.args.max_records,
        )

        return source
