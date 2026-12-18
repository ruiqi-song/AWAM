"""Report Algorithm 1: frozen multi-intent collection, temporal GAE and joint updates."""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import torch

from awam.contracts.common import file_sha256
from awam.execution.physical_head import (
    INPUT_CONTRACT,
    LABELS,
    executed_prefix_mask,
    masked_physical_head_loss,
    validate_training_mask,
)
from train_awam.post_training.fpo_objective import (
    fpo_clip_loss,
    validate_old_policy_replay,
    validate_optimizer_scope,
)
from train_awam.post_training.run_artifacts import append_jsonl, tensor_digest


def train_synchronous(
    *,
    contexts,
    collect_context,
    update,
    publish,
    policy_identity,
    memory_identity,
    output,
    iterations,
    contexts_per_batch,
    workers=1,
    initial_version=0,
    max_rejected_contexts=0,
    stream_updates=False,
    require_group_coverage=True,
):
    """Collect one frozen generation, with optional updates on completed shards.

    collect_context(context, version, directory) owns J×K same-snapshot
    collection for ONE context. It must not mutate shared model parameters.
    A shared GPU sampler must serialize its mutable caches inside that callback.
    Streaming requires independent frozen samplers. Returned shards can update
    the learner while other shards finish; errors drain all submitted contexts.
    publish(version, directory) persists the paired actor/head/critic checkpoint.
    The next generation starts only after the current publication barrier.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import time
    from train_awam.post_training.collectors import CollectionRejected
    from train_awam.post_training.run_artifacts import write_json

    contexts = list(contexts)
    if (
        not contexts
        or any(
            type(n) is not int or n < 1
            for n in (iterations, contexts_per_batch, workers)
        )
        or type(initial_version) is not int
        or initial_version < 0
    ):
        raise ValueError(
            "Explicit nonempty contexts and positive synchronous training budget required"
        )
    ids = [c["context_id"] for c in contexts]
    if type(
        max_rejected_contexts
    ) is not int or not 0 <= max_rejected_contexts <= contexts_per_batch - int(
        require_group_coverage
    ):
        raise ValueError("Rejection budget must leave at least one accepted context")
    if any(
        not isinstance(i, str) or not i or Path(i).name != i or i in (".", "..")
        for i in ids
    ) or len(set(ids)) != len(ids):
        raise ValueError("Collection contexts require unique nonempty identities")
    if contexts_per_batch > len(contexts):
        raise ValueError("A context may occur only once in a collection batch")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    memory_before = memory_identity()
    status = dict(
        status="INITIALIZING",
        policy_version=initial_version,
        optimizer_steps=0,
        iterations_completed=0,
        contexts_total=len(contexts),
        contexts_collected=[],
        parallel_workers=workers,
        contexts_per_batch=contexts_per_batch,
        max_rejected_contexts=max_rejected_contexts,
        contexts_rejected=[],
        execution=(
            "frozen_generation_streaming_updates"
            if stream_updates
            else "parallel_collection_then_synchronous_update"
        ),
    )
    write_json(output / "status.json", status)
    cursor = initial_version * contexts_per_batch
    try:
        for iteration in range(iterations):
            version = initial_version + iteration
            selected = [
                contexts[(cursor + i) % len(contexts)]
                for i in range(contexts_per_batch)
            ]
            cursor += contexts_per_batch
            directory = output / f"iteration_{version:06d}"
            directory.mkdir()
            old_identity = policy_identity()
            if memory_identity() != memory_before:
                raise ValueError("Persistent Memory changed between batches")
            status.update(
                status="COLLECTING",
                policy_version=version,
                active_contexts=[c["context_id"] for c in selected],
            )
            write_json(output / "status.json", status)
            # Exiting the executor drains every worker, including after failures.
            # Reusing one environment in two contexts concurrently is forbidden.
            leases = [c["environment_id"] for c in selected]
            if len(set(leases)) != len(leases):
                raise ValueError("Concurrent contexts share a simulator environment")
            collection_started = time.monotonic()
            streamed_results = []
            with ThreadPoolExecutor(
                max_workers=min(workers, len(selected))
            ) as executor:
                futures = [
                    executor.submit(
                        collect_context, c, version, directory / c["context_id"]
                    )
                    for c in selected
                ]
                batches = []
                errors = []
                error_stages = {}
                rejections = []
                accepted = []
                pending = dict(zip(futures, selected))
                ordered = as_completed(futures) if stream_updates else futures
                for future in ordered:
                    context = pending[future]
                    stage = "collection"
                    try:
                        batch = future.result()
                        if not batch:
                            raise ValueError("Empty context batch")
                        for episode in batch:
                            if (
                                episode.get("policy_version") != version
                                or episode.get("complete") is not True
                                or episode.get("context_id") != context["context_id"]
                            ):
                                raise ValueError(
                                    "Stale, incomplete or cross-context rollout"
                                )
                        batches.extend(batch)
                        accepted.append(context)
                        if stream_updates and not errors:
                            stage = "learner_update"
                            if (
                                not streamed_results
                                and policy_identity() != old_identity
                            ):
                                raise ValueError(
                                    "Learner changed before first streamed update"
                                )
                            if memory_identity() != memory_before:
                                raise ValueError(
                                    "Memory changed during streaming collection"
                                )
                            shard = directory / f"stream_{len(streamed_results):04d}"
                            shard.mkdir()
                            torch.save(batch, shard / "rollouts.pt")
                            started = time.monotonic()
                            active = sum(not f.done() for f in futures)
                            status["unpublished_parameters_may_have_changed"] = True
                            write_json(output / "status.json", status)
                            result = update(batch, version, shard)
                            if (
                                type(result.get("optimizer_steps")) is not int
                                or result["optimizer_steps"] < 1
                            ):
                                raise ValueError(
                                    "Streaming learner performed no verified update"
                                )
                            streamed_results.append(result)
                            append_jsonl(
                                directory / "stream_updates.jsonl",
                                dict(
                                    context_id=context["context_id"],
                                    behavior_version=version,
                                    pending_collectors=active,
                                    update_started=started,
                                    update_finished=time.monotonic(),
                                    optimizer_steps=result["optimizer_steps"],
                                ),
                            )
                    except CollectionRejected as error:
                        rejections.append(
                            dict(
                                context_id=context["context_id"],
                                reason=str(error),
                                optimizer_steps_in_rejected_attempt=0,
                            )
                        )
                    except Exception as error:
                        errors.append((context["context_id"], error))
                        error_stages[context["context_id"]] = stage
                if rejections:
                    write_json(directory / "collection_rejections.json", rejections)
                    status["contexts_rejected"] = sorted(
                        set(status["contexts_rejected"])
                        | {r["context_id"] for r in rejections}
                    )
                required_groups = {
                    c.get("coverage_group", c["context_id"]) for c in selected
                }
                accepted_groups = {
                    c.get("coverage_group", c["context_id"]) for c in accepted
                }
                status.update(
                    active_coverage_groups=sorted(required_groups),
                    accepted_coverage_groups=sorted(accepted_groups),
                    task_primitive_coverage_complete=required_groups == accepted_groups,
                )
                if rejections and (
                    len(rejections) > max_rejected_contexts
                    or (require_group_coverage and required_groups != accepted_groups)
                ):
                    errors.append(
                        (
                            "admission",
                            ValueError(
                                "Rejection budget exceeded or requested task/Primitive coverage lost"
                            ),
                        )
                    )
                if errors:
                    if streamed_results:
                        status.update(
                            unpublished_parameters_may_have_changed=True,
                            unpublished_optimizer_steps=sum(
                                r["optimizer_steps"] for r in streamed_results
                            ),
                        )
                    write_json(
                        directory / "collection_errors.json",
                        [
                            {
                                "context_id": i,
                                "stage": error_stages.get(i, "admission"),
                                "error": f"{type(e).__name__}: {e}",
                            }
                            for i, e in errors
                        ],
                    )
                    raise RuntimeError(
                        (
                            "Streaming learner update failed: "
                            if "learner_update" in error_stages.values()
                            else "Collection barrier failed: "
                        )
                        + ", ".join(i for i, _ in errors)
                    ) from errors[0][1]
            collection_seconds = time.monotonic() - collection_started
            if (
                not stream_updates and policy_identity() != old_identity
            ) or memory_identity() != memory_before:
                raise ValueError(
                    "Actor/head/critic or Memory changed during parallel collection"
                )
            torch.save(batches, directory / "rollouts.pt")
            status.update(status="UPDATING")
            write_json(output / "status.json", status)
            update_started = time.monotonic()
            try:
                if not batches and not require_group_coverage:
                    result = dict(optimizer_steps=0)
                    write_json(
                        directory / "no_update.json",
                        dict(
                            reason="No usable Record in this cohort",
                            rejected=rejections,
                        ),
                    )
                elif stream_updates:
                    result = dict(
                        optimizer_steps=sum(
                            r["optimizer_steps"] for r in streamed_results
                        )
                    )
                    for key in (
                        "actor_gradient_observed",
                        "physical_head_gradient_observed",
                        "critic_gradient_observed",
                    ):
                        result[key] = any(r.get(key, False) for r in streamed_results)
                    result["physical_label_gradients_observed"] = [
                        any(
                            r.get("physical_label_gradients_observed", [False] * 5)[i]
                            for r in streamed_results
                        )
                        for i in range(5)
                    ]
                    result["physical_label_counts"] = {
                        label: {
                            key: sum(
                                r.get("physical_label_counts", {})
                                .get(label, {})
                                .get(key, 0)
                                for r in streamed_results
                            )
                            for key in ("known", "positive")
                        }
                        for label in LABELS
                    }
                else:
                    result = update(batches, version, directory)
            except BaseException:
                status.update(
                    optimizer_steps_before_failed_batch=status["optimizer_steps"],
                    optimizer_steps=None,
                    unpublished_parameters_may_have_changed=True,
                )
                raise
            steps = result.get("optimizer_steps")
            if (
                type(steps) is not int
                or steps < 0
                or (steps == 0 and (batches or require_group_coverage))
            ):
                raise ValueError("Learner did not perform a verified optimizer step")
            status["optimizer_steps"] += steps
            if "physical_label_counts" in result:
                counts = status.setdefault(
                    "physical_label_counts",
                    {label: dict(known=0, positive=0) for label in LABELS},
                )
                for label, values in result["physical_label_counts"].items():
                    for key, value in values.items():
                        counts[label][key] += value
            for name in (
                "actor_gradient_observed",
                "physical_head_gradient_observed",
                "critic_gradient_observed",
            ):
                if name in result:
                    status[name] = status.get(name, False) or result[name]
            if "physical_label_gradients_observed" in result:
                previous = status.get("physical_label_gradients_observed", [False] * 5)
                status["physical_label_gradients_observed"] = [
                    a or b
                    for a, b in zip(
                        previous, result["physical_label_gradients_observed"]
                    )
                ]
            update_seconds = time.monotonic() - update_started
            if memory_identity() != memory_before:
                raise ValueError("Learner changed persistent Memory")
            status.update(status="CHECKPOINTING")
            write_json(output / "status.json", status)
            checkpoint_started = time.monotonic()
            publish(version + 1, directory / "checkpoint")
            write_json(
                directory / "timings.json",
                dict(
                    collection_s=collection_seconds,
                    update_s=update_seconds,
                    checkpoint_s=time.monotonic() - checkpoint_started,
                    contexts=len(selected),
                    trajectories=len(batches),
                    optimizer_steps=steps,
                ),
            )
            collected = set(status["contexts_collected"]) | {
                c["context_id"] for c in accepted
            }
            status.update(
                policy_version=version + 1,
                unpublished_parameters_may_have_changed=False,
                iterations_completed=iteration + 1,
                contexts_collected=sorted(collected),
            )
            write_json(output / "status.json", status)
        status.update(
            status="COMPLETED",
            context_coverage_complete=len(status["contexts_collected"])
            == len(contexts),
        )
        write_json(output / "status.json", status)
        return status
    except BaseException as error:
        status.update(status="ERROR", error=f"{type(error).__name__}: {error}")
        write_json(output / "status.json", status)
        raise


def _require_native_actor(policy):
    native = getattr(policy, "native_policy", None)
    if native is not None and native.action_infer_mode != "one_pass_future_cache":
        raise ValueError(
            "FPO++ requires the official one-pass actor"
        )


def collect_multi_intent(
    *,
    propose,
    restore,
    rollout,
    feedback,
    snapshot,
    snapshot_id,
    memory_identity,
    policy_identity,
    policy_version,
    rounds=1,
    intents=1,
):
    """J rounds × K intents, one old-policy trajectory per intent; N is probes."""
    from train_awam.post_training.collectors import IntentNotApplicable

    if any(type(v) is not int or v < 1 for v in (rounds, intents)) or not snapshot_id:
        raise ValueError("Positive J/K and snapshot identity required")
    memory_before, old_policy = memory_identity(), policy_identity()
    episodes, evidence = [], None
    for j in range(rounds):
        proposals = list(propose(evidence, intents))
        if len(proposals) != intents or any(
            not isinstance(p, str) or not p.strip() for p in proposals
        ):
            raise ValueError(
                "Frozen Planner must provide K complete invocation instructions"
            )
        current = []
        for k, instruction in enumerate(proposals):
            if restore(snapshot) != snapshot_id:
                raise ValueError(
                    "Independent rollout did not restore the same physical state"
                )
            try:
                episode = rollout(instruction, j, k, policy_version)
            except IntentNotApplicable:
                if (
                    policy_identity() != old_policy
                    or memory_identity() != memory_before
                ):
                    raise ValueError(
                        "Skipped intent changed policy or persistent Memory"
                    )
                continue
            if (
                episode.get("instruction") != instruction
                or episode.get("policy_version") != policy_version
                or episode.get("start_identity") != snapshot_id
            ):
                raise ValueError(
                    "Rollout instruction/start/old-policy identity mismatch"
                )
            current.append(episode)
            if policy_identity() != old_policy or memory_identity() != memory_before:
                raise ValueError(
                    "Old policy or persistent Memory changed during collection"
                )
        episodes.extend(current)
        evidence = feedback(current)
        if policy_identity() != old_policy or memory_identity() != memory_before:
            raise ValueError("Feedback changed old policy or persistent Memory")
    return episodes


def _physical_inputs(chunk, head):
    evidence = chunk.get("physical_evidence", {})
    if (
        evidence.get("verification") != "VERIFIED"
        or evidence.get("source") != "executed_outcome"
        or chunk.get("world_feature_source") != "native_one_pass_cache"
    ):
        raise ValueError(
            "Physical loss requires verified executed outcomes and the exact imagined feature"
        )
    reference = evidence.get("ref")
    if not reference or file_sha256(Path(reference)) != evidence.get("sha256"):
        raise ValueError("Physical supervision evidence hash mismatch")
    if (
        type(chunk.get("executed_rows")) is not int
        or not 0 < chunk["executed_rows"] <= 28
    ):
        raise ValueError("Physical supervision requires actual executed prefix rows")
    record = json.loads(Path(reference).read_text())

    if (
        record.get("condition_identity") != chunk["condition_identity"]
        or record.get("target") != chunk["physical_target"].reshape(5).tolist()
        or record.get("mask") != chunk["physical_mask"].reshape(5).tolist()
        or record.get("world_feature_sha256") != tensor_digest(chunk["world_feature"])
        or record.get("action_sha256") != tensor_digest(chunk["trace"]["action"])
        or record.get("executed_rows") != chunk["executed_rows"]
        or record.get("verification") != "VERIFIED"
    ):
        raise ValueError(
            "Physical evidence does not bind this exact sampled invocation/target"
        )
    parameter = next(head.parameters())
    feature = chunk["world_feature"].detach().to(parameter)
    target = chunk["physical_target"].detach().to(parameter).reshape(1, 5)
    mask = chunk["physical_mask"].detach().to(parameter.device).reshape(1, 5)
    if mask.dtype != torch.bool:
        raise ValueError("Physical mask must be boolean")
    if not bool(mask.any()):
        return parameter.new_zeros(()), False
    if (
        executed_prefix_mask(
            mask[0].tolist(), chunk["executed_rows"], target=target[0].tolist()
        )
        != mask[0].tolist()
    ):
        raise ValueError("Physical supervision includes unexecuted future outcomes")
    if bool(mask[0, 3]) and not record.get("collision_policy_id"):
        raise ValueError("Verified collision supervision requires a monitoring policy")
    if record.get("collision_policy_id") == "native_robot_scene_contact_coverage/v1":
        safety = record.get("safety", {})
        interval = record.get("native_interval", {})
        keys = (
            "physics_step_begin",
            "physics_step_end",
            "forbidden_step_begin",
            "forbidden_step_end",
        )
        if (
            not all(type(interval.get(k)) is int and interval[k] >= 0 for k in keys)
            or interval["physics_step_end"] <= interval["physics_step_begin"]
            or interval["forbidden_step_end"] < interval["forbidden_step_begin"]
            or safety.get("complete_substep_coverage") is not True
            or safety.get("error") is not None
        ):
            raise ValueError(
                "Native physical labels lack verified per-chunk monitoring intervals"
            )
        if safety.get("static_contact_witness") is not True:
            if bool(mask[0, 3]) and not bool(target[0, 3]):
                raise ValueError(
                    "Negative collision labels require a positive contact witness"
                )
            if (
                not (bool(mask[0, 3]) and bool(target[0, 3]))
                and record.get("label_scope")
                != "primitive_effect; collision separately masked"
            ):
                raise ValueError(
                    "Independent native labels require an explicit effect scope"
                )
        if bool(mask[0, 3]) and bool(target[0, 3]) != (
            interval["forbidden_step_end"] > interval["forbidden_step_begin"]
        ):
            raise ValueError(
                "Collision target does not match the executed chunk interval"
            )
    logits = head(feature)
    loss, _ = masked_physical_head_loss(
        logits, target, mask, allow_verified_events=True
    )
    return loss, bool(mask.any())


def prepare_gae_targets(episodes, *, gamma=0.99, gae_lambda=0.95):
    from train_awam.post_training.critic import temporal_gae

    for episode in episodes:
        chunks = episode["chunks"]
        rewards = torch.cat([torch.as_tensor(c["rewards"]).reshape(-1) for c in chunks])
        values = torch.cat(
            [torch.as_tensor(c["old_values"]).reshape(-1) for c in chunks]
        )
        terminals = torch.cat(
            [torch.as_tensor(c["terminated"]).reshape(-1) for c in chunks]
        )
        if any(
            len(c["rewards"]) != c["executed_rows"]
            or len(c["critic_features"]) != c["executed_rows"]
            for c in chunks
        ):
            raise ValueError("GAE records must match actually executed rows")
        advantages, targets = temporal_gae(
            rewards,
            values,
            terminals,
            episode["bootstrap_value"],
            gamma=gamma,
            lam=gae_lambda,
        )
        offset = 0
        for chunk in chunks:
            n = chunk["executed_rows"]
            chunk["advantage_start"] = advantages[offset].detach()
            chunk["value_targets"] = targets[offset : offset + n].detach()
            offset += n


def _gradient_norm(parameters):
    values = [
        parameter.grad.detach().float().norm()
        for parameter in parameters
        if parameter.grad is not None
    ]
    return float(torch.stack(values).norm()) if values else 0.0


def _physical_label_counts(chunks):
    """Count actual supervision separately from inherited Head capabilities."""
    counts = {label: dict(known=0, positive=0) for label in LABELS}
    for chunk in chunks:
        mask = chunk["physical_mask"].detach().cpu().reshape(5).tolist()
        target = chunk["physical_target"].detach().cpu().reshape(5).tolist()
        for label, known, value in zip(LABELS, mask, target):
            counts[label]["known"] += int(known)
            counts[label]["positive"] += int(known and value == 1)
    return counts


def _behavior_digest(chunk):
    """Bind all fixed replay inputs, not just the resulting old loss/value."""
    from dataclasses import fields, is_dataclass
    from awam.contracts.common import canonical_hash

    def summarize(value):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            return dict(
                dtype=str(tensor.dtype),
                shape=list(tensor.shape),
                sha256=hashlib.sha256(
                    tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            )
        if is_dataclass(value):
            return {
                field.name: summarize(getattr(value, field.name))
                for field in fields(value)
            }
        if isinstance(value, dict):
            return {key: summarize(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [summarize(item) for item in value]
        return value

    return {
        key: canonical_hash(summarize(value))
        for key, value in (
            ("trace", chunk["trace"]),
            ("old_values", chunk["old_values"]),
            ("critic_features", chunk["critic_features"]),
            ("executed_rows", chunk["executed_rows"]),
            ("rewards", chunk["rewards"]),
            ("terminated", chunk["terminated"]),
        )
    }


def certify_behavior_batch(policy, actor, critic, episodes, *, identity, output):
    """Verify old CFM and values on the independent frozen sampler before SGD."""
    from train_awam.post_training.run_artifacts import write_json

    for ei, episode in enumerate(episodes):
        for ci, chunk in enumerate(episode["chunks"]):
            condition = policy.build_condition(
                chunk["observation"], episode["instruction"]
            )
            if condition.identity != chunk["condition_identity"]:
                raise ValueError("Behavior condition mismatch")
            with torch.no_grad():
                validate_old_policy_replay(
                    chunk["trace"]["old_terms"],
                    actor.recompute(condition, chunk["trace"]),
                )
                features = torch.as_tensor(
                    chunk["critic_features"], device=next(critic.parameters()).device
                )
                old = torch.as_tensor(chunk["old_values"], device=features.device)
                if not torch.allclose(critic(features), old, atol=1e-5, rtol=1e-5):
                    raise ValueError("Frozen sampler critic replay mismatch")
            path = Path(output) / f"behavior_{ei:03d}_{ci:03d}.json"
            write_json(
                path,
                dict(
                    schema="awam-frozen-behavior/v2",
                    identity=identity,
                    policy_version=episode["policy_version"],
                    condition_identity=condition.identity,
                    bootstrap_value=float(episode["bootstrap_value"]),
                    digests=_behavior_digest(chunk),
                ),
            )
            chunk["behavior_evidence"] = dict(ref=str(path), sha256=file_sha256(path))


def update_fpo_plus_plus(
    policy,
    actor,
    head,
    optimizer,
    episodes,
    *,
    critic,
    critic_optimizer,
    version,
    output,
    epochs=1,
    physical_weight=1.0,
    clip_epsilon=0.2,
    gamma=0.99,
    gae_lambda=0.95,
    minibatch_chunks=None,
    behavior_identity=None,
):
    """Fixed chunk-start GAE, per-probe clipping, independent value optimization."""
    if (
        not episodes
        or type(epochs) is not int
        or epochs < 1
        or not math.isfinite(physical_weight)
        or physical_weight <= 0
    ):
        raise ValueError("Nonempty batch and positive update configuration required")
    _require_native_actor(policy)
    actor_parameters, head_parameters = list(policy.trainable_parameters()), list(
        head.parameters()
    )
    value_parameters = list(critic.parameters())
    validate_optimizer_scope(optimizer, actor_parameters + head_parameters)
    validate_optimizer_scope(critic_optimizer, value_parameters)
    if set(map(id, value_parameters)) & set(
        map(id, actor_parameters + head_parameters)
    ):
        raise ValueError("Critic must be independent from actor/head")
    critic.eval()
    head.eval()
    chunks = []
    physical_samples = 0
    supervised = list(getattr(head, "training_mask", (False,) * 5))
    # Validate ALL records and old-policy replay before ANY optimizer mutation.
    for e in episodes:
        if (
            e.get("action_mode", "original") != "original"
            or e.get("complete") is not True
            or e.get("reward_verified") is not True
            or e.get("policy_version") != version
            or not e.get("chunks")
            or not math.isfinite(e["return_value"])
        ):
            raise ValueError("Complete verified current-policy rollouts required")
        for c in e["chunks"]:
            if c["trace"].get("purpose") == "critic_mc_collection":
                raise ValueError("Critic-only trace")
            condition = policy.build_condition(c["observation"], e["instruction"])
            if condition.identity != c["condition_identity"]:
                raise ValueError("Public condition identity mismatch")
            if behavior_identity is not None:
                proof = c.get("behavior_evidence", {})
                if not proof.get("ref") or file_sha256(Path(proof["ref"])) != proof.get(
                    "sha256"
                ):
                    raise ValueError("Missing or changed frozen behavior evidence")
                checked = json.loads(Path(proof["ref"]).read_text())
                if (
                    checked.get("schema") != "awam-frozen-behavior/v2"
                    or checked.get("identity") != behavior_identity
                    or checked.get("policy_version") != version
                    or checked.get("condition_identity") != condition.identity
                    or checked.get("bootstrap_value") != float(e["bootstrap_value"])
                    or checked.get("digests") != _behavior_digest(c)
                ):
                    raise ValueError("Frozen behavior evidence/version mismatch")
            with torch.no_grad():
                if behavior_identity is None:
                    validate_old_policy_replay(
                        c["trace"]["old_terms"], actor.recompute(condition, c["trace"])
                    )
                physical, eligible = _physical_inputs(c, head)
                if not torch.isfinite(physical):
                    raise ValueError("Nonfinite physical preflight")
                physical_samples += int(eligible)
                features = torch.as_tensor(
                    c["critic_features"], device=next(critic.parameters()).device
                )
                old = torch.as_tensor(c["old_values"], device=features.device)
                if behavior_identity is None and not torch.allclose(
                    critic(features), old, atol=1e-5, rtol=1e-5
                ):
                    raise ValueError("Old critic replay mismatch")
            supervised = [
                a or bool(b) for a, b in zip(supervised, c["physical_mask"].reshape(5))
            ]
            chunks.append((e, c))
    prepare_gae_targets(episodes, gamma=gamma, gae_lambda=gae_lambda)
    torch.save(
        [
            dict(
                context_id=e.get("context_id"),
                instruction=e["instruction"],
                chunks=[
                    dict(
                        advantage_start=c["advantage_start"],
                        value_targets=c["value_targets"],
                        executed_rows=c["executed_rows"],
                    )
                    for c in e["chunks"]
                ],
            )
            for e in episodes
        ],
        Path(output) / "gae_targets.pt",
    )
    size = minibatch_chunks or len(chunks)
    if type(size) is not int or size < 1:
        raise ValueError("Positive chunk minibatch required")
    steps = 0
    actor_gradient_observed = False
    head_gradient_observed = False
    critic_gradient_observed = False
    label_gradients_observed = [False] * 5
    for epoch in range(epochs):
        order = torch.randperm(
            len(chunks),
            generator=torch.Generator().manual_seed(version * 1000003 + epoch),
        ).tolist()
        for start in range(0, len(chunks), size):
            batch = [chunks[i] for i in order[start : start + size]]
            optimizer.zero_grad(set_to_none=True)
            critic_optimizer.zero_grad(set_to_none=True)
            action_total = physical_total = value_total = 0.0
            ratio_metrics = []
            valid_states = sum(c["executed_rows"] for _, c in batch)
            for e, c in batch:
                condition = policy.build_condition(c["observation"], e["instruction"])
                old_terms = c["trace"]["old_terms"]
                if old_terms.ndim != 1 or not old_terms.numel():
                    raise ValueError("Nonempty per-probe old terms required")
                probe_count = old_terms.numel()
                action_total_chunk = 0.0
                evaluated = 0
                for index, term in enumerate(
                    actor.iter_recompute(condition, c["trace"])
                ):
                    if index >= probe_count:
                        raise ValueError("CFM probe count changed")
                    action_loss, metrics = fpo_clip_loss(
                        old_terms[index : index + 1],
                        term.reshape(1),
                        c["advantage_start"],
                        clip_epsilon=clip_epsilon,
                    )
                    if metrics["numerical_clamp_fraction"]:
                        raise FloatingPointError("FPO++ ratio numerical clamp")
                    ratio_metrics.append(metrics)
                    # Clip each probe, then average exactly as the stacked loss.
                    # No optimizer step occurs until every probe/chunk finishes.
                    (action_loss / (probe_count * len(batch))).backward()
                    action_total_chunk += float(action_loss.detach()) / probe_count
                    evaluated += 1
                    del term, action_loss
                if evaluated != probe_count:
                    raise ValueError("CFM probe count changed")
                physical_loss, eligible = _physical_inputs(c, head)
                if eligible:
                    (physical_weight * physical_loss / len(batch)).backward()
                features = torch.as_tensor(
                    c["critic_features"], device=next(critic.parameters()).device
                )
                target = c["value_targets"].to(features.device)
                value_loss = (
                    0.5 * (critic(features) - target).square().sum() / valid_states
                )
                value_loss.backward()
                action_total += action_total_chunk
                physical_total += float(physical_loss.detach())
                value_total += float(value_loss.detach())
            actor_norm = _gradient_norm(actor_parameters)
            head_norm = _gradient_norm(head_parameters)
            row_gradient = head.network[-1].weight.grad
            row_norms = (
                [0.0] * 5
                if row_gradient is None
                else row_gradient.detach().float().norm(dim=1).cpu().tolist()
            )
            norm = torch.nn.utils.clip_grad_norm_(
                actor_parameters + head_parameters, 1.0, error_if_nonfinite=True
            )
            value_norm = torch.nn.utils.clip_grad_norm_(
                value_parameters, 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            critic_optimizer.step()
            steps += 1
            actor_gradient_observed |= actor_norm > 0.0
            head_gradient_observed |= head_norm > 0.0
            critic_gradient_observed |= float(value_norm) > 0.0
            label_gradients_observed = [
                old or value > 0.0
                for old, value in zip(label_gradients_observed, row_norms)
            ]
            append_jsonl(
                Path(output) / "updates.jsonl",
                dict(
                    algorithm="FPO++",
                    advantage="temporal_GAE",
                    epoch=epoch,
                    policy_version=version,
                    episodes=len(episodes),
                    chunks=len(batch),
                    physical_samples=sum(
                        bool(c["physical_mask"].any()) for _, c in batch
                    ),
                    physical_label_counts=_physical_label_counts(c for _, c in batch),
                    gradient_norm=float(norm),
                    critic_gradient_norm=float(value_norm),
                    actor_gradient_norm=actor_norm,
                    physical_head_gradient_norm=head_norm,
                    physical_label_gradient_norms=row_norms,
                    action_loss=action_total / len(batch),
                    ratio_mean=sum(m["ratio_mean"] for m in ratio_metrics)
                    / len(ratio_metrics),
                    ratio_min=min(m["ratio_min"] for m in ratio_metrics),
                    ratio_max=max(m["ratio_max"] for m in ratio_metrics),
                    clip_fraction=sum(m["clip_fraction"] for m in ratio_metrics)
                    / len(ratio_metrics),
                    physical_loss=physical_total / len(batch),
                    value_loss=value_total,
                    video_frozen=True,
                    planner_frozen=True,
                ),
            )
    head.training_mask = tuple(supervised)
    return dict(
        optimizer_steps=steps,
        status="UPDATED",
        physical_samples=physical_samples,
        physical_label_counts=_physical_label_counts(c for _, c in chunks),
        training_mask=supervised,
        advantage="temporal_GAE",
        actor_gradient_observed=actor_gradient_observed,
        physical_head_gradient_observed=head_gradient_observed,
        critic_gradient_observed=critic_gradient_observed,
        physical_label_gradients_observed=label_gradients_observed,
    )


def save_fpo_plus_plus_checkpoint(
    policy, head, optimizer, output, *, policy_version, critic, critic_optimizer
):
    """Save a paired actor/head/optimizer checkpoint, never an actor-only RL result."""
    from awam.execution.physical_head import LABELS
    from train_awam.post_training.run_artifacts import write_json

    _require_native_actor(policy)
    if critic is None or critic_optimizer is None:
        raise ValueError("FPO++ v2 requires the paired critic and its optimizer")
    validate_optimizer_scope(
        optimizer, list(policy.trainable_parameters()) + list(head.parameters())
    )
    validate_optimizer_scope(critic_optimizer, list(critic.parameters()))
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    mask = validate_training_mask(getattr(head, "training_mask", None))
    base = policy.base_identity.get("checkpoint_sha256")
    if not base or type(policy_version) is not int or policy_version < 1:
        raise ValueError(
            "Paired checkpoint requires a positive version and base-WAM lineage"
        )
    output.mkdir(parents=True)
    policy.save_action_checkpoint(
        output / "action.pt", {"policy_version": policy_version, "algorithm": "FPO++"}
    )
    actor_hash = file_sha256(output / "action.pt")
    torch.save(
        {
            "physical_head": head.state_dict(),
            "base_wam_sha256": base,
            "action_checkpoint_sha256": actor_hash,
            "physical_head_config": {
                "input_contract": INPUT_CONTRACT,
                "label_order": list(LABELS),
                "training_mask": list(mask),
                "input_dim": head.world_encoder[1].in_features,
                "hidden_dim": head.world_encoder[1].out_features,
                "feature_source": "native_training_forward_world_feature",
            },
        },
        output / "physical_head.pt",
    )
    torch.save(
        {"optimizer": optimizer.state_dict(), "policy_version": policy_version},
        output / "optimizer.pt",
    )
    torch.save(
        {"critic": critic.state_dict(), "optimizer": critic_optimizer.state_dict()},
        output / "critic.pt",
    )
    manifest = {
        "schema": "awam-fpo-plus-plus-checkpoint/v2",
        "policy_version": policy_version,
        "advantage": "temporal_GAE",
        "critic_required": True,
        "base_wam_sha256": base,
        "frozen_revision": policy.frozen_revision,
        "files_sha256": {
            name: file_sha256(output / name)
            for name in ("action.pt", "physical_head.pt", "optimizer.pt", "critic.pt")
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def _validate_optimizer_state(optimizer, state):
    """Reject corrupt resume state before loading any paired model weights."""
    groups = state.get("param_groups", [])
    if len(optimizer.param_groups) != len(groups) or any(
        len(actual["params"]) != len(saved.get("params", []))
        for actual, saved in zip(optimizer.param_groups, groups)
    ):
        raise ValueError("Paired optimizer scope mismatch")
    parameters = {}
    for actual, saved in zip(optimizer.param_groups, groups):
        for key in ("lr", "eps", "weight_decay"):
            if key in saved and (not math.isfinite(saved[key]) or saved[key] < 0):
                raise ValueError("Invalid paired optimizer configuration: " + key)
        if "betas" in saved and (
            len(saved["betas"]) != 2
            or any(not 0 <= value < 1 for value in saved["betas"])
        ):
            raise ValueError("Invalid paired optimizer configuration: betas")
        for index, parameter in zip(saved["params"], actual["params"]):
            if index in parameters:
                raise ValueError("Repeated paired optimizer parameter")
            parameters[index] = parameter
    if not isinstance(state.get("state"), dict) or set(state["state"]) - set(
        parameters
    ):
        raise ValueError("Unexpected paired optimizer state")
    for index, values in state["state"].items():
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                if (
                    name != "step"
                    or type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError("Invalid paired optimizer value: " + name)
                continue
            if (
                not torch.isfinite(value).all()
                or (name == "step" and (value.numel() != 1 or bool((value < 0).any())))
                or (name != "step" and value.shape != parameters[index].shape)
            ):
                raise ValueError("Invalid paired optimizer tensor: " + name)


def load_fpo_plus_plus_checkpoint(
    policy, head, optimizer, *, critic, critic_optimizer, checkpoint
):
    """Resume all trainable models and both optimizers from one hash-bound version."""
    from awam.execution.physical_review import load_physical_head, load_stage2_manifest

    validate_optimizer_scope(
        optimizer, list(policy.trainable_parameters()) + list(head.parameters())
    )
    validate_optimizer_scope(critic_optimizer, list(critic.parameters()))
    checkpoint = Path(checkpoint)
    manifest = load_stage2_manifest(
        checkpoint,
        base_wam_sha256=policy.base_identity.get("checkpoint_sha256"),
        frozen_revision=policy.frozen_revision,
    )
    restored_head, mask = load_physical_head(
        checkpoint / "physical_head.pt",
        expected_sha256=manifest["files_sha256"]["physical_head.pt"],
    )
    if (
        restored_head.action_checkpoint_sha256 != manifest["files_sha256"]["action.pt"]
        or getattr(restored_head, "wam_checkpoint_sha256", None)
        != manifest["base_wam_sha256"]
    ):
        raise ValueError("Physical Head is not paired to this actor/base")
    value = torch.load(
        checkpoint / "critic.pt", map_location="cpu", weights_only=True, mmap=True
    )
    opt = torch.load(
        checkpoint / "optimizer.pt", map_location="cpu", weights_only=True, mmap=True
    )
    if opt.get("policy_version") != manifest["policy_version"]:
        raise ValueError("Optimizer policy version mismatch")
    for module, state in (
        (head, restored_head.state_dict()),
        (critic, value["critic"]),
    ):
        expected = module.state_dict()
        if set(expected) != set(state) or any(
            expected[k].shape != state[k].shape or not torch.isfinite(state[k]).all()
            for k in expected
        ):
            raise ValueError("Paired model architecture or finite-state mismatch")
    for target, state in (
        (optimizer, opt["optimizer"]),
        (critic_optimizer, value["optimizer"]),
    ):
        _validate_optimizer_state(target, state)
    policy.load_action_checkpoint(checkpoint / "action.pt")
    head.load_state_dict(restored_head.state_dict(), strict=True)
    head.training_mask = tuple(mask)
    critic.load_state_dict(value["critic"], strict=True)
    optimizer.load_state_dict(opt["optimizer"])
    critic_optimizer.load_state_dict(value["optimizer"])
    return manifest["policy_version"]
