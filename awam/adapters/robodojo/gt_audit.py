"""Simulator-side, read-only GT audit of the commands the official loop executes.

No reward/parser/termination calls, extra physics steps, scene reset or policy
feedback. Missing bindings and unavailable contacts remain explicitly unknown.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from awam.adapters.robodojo.physical_observer import NativePhysicalObserver
from awam.adapters.robodojo.native_bindings import native_role_binding
from awam.adapters.robodojo.primitive_outcomes import SCHEDULED_PRIMITIVES
from awam.contracts.common import append_jsonl, file_sha256, write_json
from awam.execution.robodojo_codec import native_to_wam
from awam.execution.physical_head import (
    LABELS,
    executed_prefix_mask,
    observed_collision_mask,
)

from awam.contracts.common import canonical_hash, project_path

ROOT = Path(__file__).resolve().parents[3]


class OnlineGroundTruthAudit(NativePhysicalObserver):
    """One observer per official world; every receipt is bound to one WAM chunk."""

    def __init__(self, environment, root):
        import yaml

        self.agent = SimpleNamespace(env=environment)
        self.root = Path(root).resolve()
        self.options = SimpleNamespace(strict_contact_policy=True)
        path = ROOT / "train_awam/configs/robodojo/native_bindings.yaml"
        self.binding_sha256 = file_sha256(path)
        self.task_spec = yaml.safe_load(path.read_text())["tasks"].get(
            environment.task_name.removesuffix("_random"), {}
        )
        self.joint_specs = self.task_spec.get("joint_goals", {})
        self.passive_sensors = {}
        self.operations = {}
        self.operation_goals = {}
        self.operation_calls = {}
        self.sensors = {}
        self.audit = None
        self.last_audit = None
        self.context = None
        self.active = False
        self.controller = None
        self.rows = 0
        self.action_step = 0
        self.errors = []

    def before_action(self, context, action):
        if self.controller is None:
            self._create_controller([])
        if context.get("serial") != (self.context or {}).get("serial"):
            self.finish_chunk("next_dispatch")
            self.context = context
            self.rows = 0
            self.errors = []
            self.trajectory = []
            if context.get("kind") == "wam":
                directory = (ROOT / context["directory"]).resolve()
                if not directory.is_relative_to(self.root):
                    raise ValueError("GT output outside the bound policy run")
                self.directory = directory / "simulator_gt"
                self.directory.mkdir(exist_ok=True)
                self.active = True
                self._begin()
            else:
                # Controller motion is measured as motion, never assigned Head labels.
                self.operations = {}
                self.operation_goals = {}
                self.operation_calls = {}
        command = native_to_wam(action)
        if self.controller is not None:
            self.controller.commands.append(command)
        if self.active:
            self.commands.append(command.tolist())

    def _begin(self):
        self.commands = []
        self.outcome = None
        self.binding = None
        old_operations = self.operations
        old_goals = self.operation_goals
        old_sensors = self.sensors
        old_calls = self.operation_calls
        self.entry_conditions = {}
        self.config = SimpleNamespace(
            task_config=SimpleNamespace(save_dir=str(self.directory))
        )
        try:
            self.trajectory.append(self._tcp())
        except Exception as error:
            self.errors.append("TCP measurement: " + str(error))
        try:
            if self.context.get("native_binding_error"):
                raise ValueError(self.context["native_binding_error"])
            declared = self.context.get("native_binding")
            expected = native_role_binding(self.context["composition"], self.task_spec)
            if (
                not isinstance(declared, dict)
                or self.context.get("bindings_sha256") != self.binding_sha256
                or any(declared.get(key) != value for key, value in expected.items())
            ):
                raise ValueError(
                    "Audit target declaration differs from the local private binding"
                )
            scheduled = {
                side
                for side, op in expected["operations"].items()
                if op["primitive"] in SCHEDULED_PRIMITIVES
            }
            if scheduled:
                limits = declared.get("call_limits", {})
                if (
                    set(limits) != scheduled
                    or any(type(v) is not int or v < 1 for v in limits.values())
                    or declared.get("condition_id") != self.context["condition_id"]
                    or self.context.get("memory_manifest_sha256")
                    != file_sha256(
                        ROOT
                        / "train_awam/data/prior_memory_robodojo/release_manifest.json"
                    )
                ):
                    raise ValueError("Released scheduled binding identity mismatch")
            self.binding = declared
            self.operations = self.binding["operations"]
            self.cooperative = "dual_arm" in self.binding["composition"]
            self.operation_calls = {
                s: old_calls.get(s, 0) if op == old_operations.get(s) else 0
                for s, op in self.operations.items()
            }
            previous_commands = (
                self.controller.commands if self.controller is not None else []
            )
            _, labels = self._create_controller(previous_commands)
            self._initialize_sensors(
                self.binding["assignments"],
                self.binding["eligible_labels"],
                labels,
                self.operations,
                old_sensors,
            )
            self._initialize_goals(
                self.operations,
                self.binding.get("call_limits", {}),
                old_goals,
                old_operations,
            )
            self._initialize_contacts(
                self.binding["assignments"], labels, self.last_audit
            )
        except Exception as error:
            self.errors.append(type(error).__name__ + ": " + str(error))
            if self.audit is not None:
                self.last_audit = self.audit
                self.audit.close()
                self.audit = None
            self.operations = {}
            self.operation_goals = {}
            self.sensors = {}

    def _tcp(self):
        manager = self.agent.env.robot_manager
        return {
            side: np.asarray(
                manager.get_real_endpose(
                    manager.get_robot_by_arm_name(side + "_arm"), is_relative=False
                )[0],
                dtype=float,
            )[:3].tolist()
            for side in ("left", "right")
        }

    def after_action(self):
        self.action_step += 1
        if not self.active:
            # Retention must reflect intervening controller motion, not stale history.
            for holders in self.sensors.values():
                for holder in holders.values():
                    holder.observe()
            return
        self.rows += 1
        if not self.errors:
            try:
                if (
                    self.rows == self.context["expected_rows"]
                    and self.audit is not None
                    and not self.audit.error
                    and not self.audit.forbidden_steps
                ):
                    for side, op in self.operations.items():
                        if op["primitive"] in SCHEDULED_PRIMITIVES:
                            self.operation_calls[side] += 1
                self._observe_outcome()
            except Exception as error:
                self.errors.append(type(error).__name__ + ": " + str(error))
        try:
            self.trajectory.append(self._tcp())
        except Exception as error:
            self.errors.append("TCP measurement: " + str(error))
        if self.rows == self.context["expected_rows"]:
            self.finish_chunk("prefix_completed")

    def finish_chunk(self, reason):
        if not self.active:
            return
        if self.errors and getattr(self, "binding_scene", None) is not None:
            self.binding_scene.caught_history_complete = False
        self.active = False
        contact = None
        native_evidence = []
        if self.audit is not None:
            audit, self.audit = self.audit, None
            contact = audit.close()
            self.last_audit = audit
            native_evidence = [
                dict(path=project_path(p), sha256=file_sha256(p))
                for p in sorted(audit.output.glob("*.json*"))
            ]
            if contact.get("static_contact_witness_source"):
                contact["static_contact_witness_source"] = project_path(
                    contact["static_contact_witness_source"]
                )
        target, mask = [0.0] * 5, [False] * 5
        if self.outcome is not None and not self.errors and contact is not None:
            target, mask = list(self.outcome["target"]), list(self.outcome["mask"])
            if not contact["complete_substep_coverage"]:
                mask = [False] * 5
                self.errors.append("Contact coverage is incomplete")
            elif (
                not contact["static_contact_witness"]
                and self.task_spec.get("measurement_policy") != "coarse_effect"
            ):
                # Zero contact values without a healthy sensor witness cannot
                # establish either collision absence or lack of interaction.
                mask = observed_collision_mask(mask, target)
                self.errors.append(
                    "Contact coverage lacks a complete positive native witness"
                )
        if self.context.get("reset_arm") is not None:
            mask = [False] * 5
            self.errors.append(
                "Mixed controller/WAM command differs from full imagined command"
            )
        if self.rows != self.context["expected_rows"]:
            mask = executed_prefix_mask(
                mask,
                self.rows,
                target=target,
                expected_rows=self.context["expected_rows"],
            )
            self.errors.append(
                "Official termination truncated the predicted execution prefix"
            )
        diagnostic = self.context.get("diagnostic") or {}
        # Bind the exact executed prefix to the forecast, not just a call index.
        if self.rows and diagnostic:
            arrays = self.directory.parent / "physical_head" / diagnostic["arrays"]
            if file_sha256(arrays) != diagnostic["arrays_sha256"]:
                mask = [False] * 5
                self.errors.append("GT/forecast array hash mismatch")
            with np.load(arrays, allow_pickle=False) as data:
                predicted = data["commands"][: self.rows]
            if not np.array_equal(predicted, np.asarray(self.commands)):
                mask = [False] * 5
                self.errors.append("Executed commands differ from the predicted prefix")
        record = dict(
            schema="robodojo-online-physical-gt/v1",
            task=self.agent.env.task_name,
            context=self.context,
            action_step=self.action_step,
            executed_rows=self.rows,
            prefix_completed=self.rows == self.context["expected_rows"],
            end_reason=reason,
            target=target,
            mask=mask,
            label_scope=(self.outcome or {}).get(
                "label_scope", "collision_free_primitive"
            ),
            errors=self.errors,
            outcome=self.outcome,
            contact_audit=contact,
            binding=self.binding,
            resolved_assignments=dict(getattr(self, "assignments", {})),
            resolved_eligible_labels=dict(getattr(self, "eligible_labels", {})),
            bindings_sha256=self.binding_sha256,
            executed_commands_sha256=canonical_hash(self.commands[: self.rows]),
            attempted_rows=len(self.commands),
            native_evidence=native_evidence,
            tcp_trajectory=self.trajectory,
            prediction=diagnostic.get("prediction"),
            prediction_controls_execution=bool(
                diagnostic.get("prediction_controls_execution", False)
            ),
            label_horizon="actual 28-row execution prefix; same target as Stage2 training",
        )
        append_jsonl(self.directory / "chunks.jsonl", record)
        write_json(
            self.directory / "summary.json", summarize(self.directory / "chunks.jsonl")
        )

    def close(self):
        self.finish_chunk("official_episode_end")


class GroundTruthBridge:
    """Audit failures are explicit evidence gaps, never evaluator failures."""

    def __init__(self, environment, root):
        self.environment, self.root = environment, Path(root)
        self.audit = None
        self.error_path = self.root / "gt_audit_errors.jsonl"

    def _call(self, method, *args):
        try:
            return method(*args)
        except Exception as error:
            append_jsonl(
                self.error_path,
                dict(
                    task=self.environment.task_name,
                    error=type(error).__name__ + ": " + str(error),
                ),
            )
            return None

    def before_action(self, context, action):
        def observe():
            if self.audit is None:
                self.audit = OnlineGroundTruthAudit(self.environment, self.root)
            self.audit.before_action(context, action)

        self._call(observe)

    def after_action(self):
        if self.audit is not None:
            self._call(self.audit.after_action)

    def close(self):
        if self.audit is not None:
            self._call(self.audit.close)


def classification_metrics(counts):
    """Masked class metrics; absent classes stay undefined rather than perfect."""
    known, positive = counts["known"], counts["positive"]
    tp, fp, fn = (
        counts[key] for key in ("true_positive", "false_positive", "false_negative")
    )
    negative = known - positive
    tn = negative - fp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / positive if positive else None
    specificity = tn / negative if negative else None
    return dict(
        negative=negative,
        true_negative=tn,
        accuracy=counts["correct"] / known if known else None,
        precision=precision,
        recall=recall,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        specificity=specificity,
        balanced_accuracy=(
            (recall + specificity) / 2
            if recall is not None and specificity is not None
            else None
        ),
    )


def gate_metrics(rows, *, review_config=None):
    """Audit the actual review rule on executed, GT-known chunks only.

    Positive means unsafe (failure or forbidden collision); a predicted reject
    or uncertain decision is a positive gate decision. Rejected proposals have
    no execution GT and cannot contribute false-negative or true-negative data.
    """
    from awam.execution.physical_review import PhysicalPrediction, PhysicalReviewer

    reviewer = PhysicalReviewer(**(review_config or {}))
    counts = dict(
        known=0,
        correct=0,
        positive=0,
        true_positive=0,
        false_positive=0,
        false_negative=0,
    )
    decisions = dict(pass_count=0, reject=0, uncertain=0)
    unscored = 0
    for row in rows:
        if row.get("executed_rows", 0) <= 0:
            unscored += 1
            continue
        p = row.get("prediction") or {}
        try:
            prediction = PhysicalPrediction(
                "gate-audit", "0" * 64, **{label: p.get(label) for label in LABELS}
            )
            decision = reviewer(prediction)["decision"]
        except (TypeError, ValueError):
            unscored += 1
            continue
        decisions["pass_count" if decision == "pass" else decision] += 1
        mask, target = row["mask"], row["target"]
        unsafe = any(mask[i] and bool(target[i]) for i in (2, 3))
        if not unsafe and not all(mask[i] for i in (2, 3)):
            unscored += 1
            continue
        blocked = decision != "pass"
        counts["known"] += 1
        counts["correct"] += blocked == unsafe
        counts["positive"] += unsafe
        counts["true_positive"] += blocked and unsafe
        counts["false_positive"] += blocked and not unsafe
        counts["false_negative"] += not blocked and unsafe
    return dict(
        scope="counterfactual review on executed chunks; no GT for unexecuted rejections",
        thresholds=dict(
            max_failure=reviewer.max_failure,
            max_collision=reviewer.max_collision,
            min_confidence=reviewer.min_confidence,
        ),
        rule_source=(
            "supplied_review_config" if review_config else "default_physical_reviewer"
        ),
        positive_definition="observed failure or forbidden collision",
        decisions=decisions,
        unscored=unscored,
        **counts,
        **classification_metrics(counts),
    )


def summarize(trace, *, review_config=None):
    """Masked five-label metrics and descriptive TCP reversal counts."""
    rows = [json.loads(line) for line in Path(trace).read_text().splitlines()]
    metrics = {
        name: dict(
            known=0,
            correct=0,
            positive=0,
            true_positive=0,
            false_positive=0,
            false_negative=0,
            brier_sum=0.0,
        )
        for name in LABELS
    }
    confusion = [[0] * 3 for _ in range(3)]
    previous = None
    reversals, eligible_pairs = 0, 0
    for row in rows:
        prediction = row.get("prediction") or {}
        probabilities = [prediction.get(label) for label in LABELS]
        triplet = all(p is not None for p in probabilities[:3])
        guessed = int(np.argmax(probabilities[:3])) if triplet else None
        if all(row["mask"][:3]) and triplet:
            confusion[int(np.argmax(row["target"][:3]))][guessed] += 1
        for i, label in enumerate(LABELS):
            if not row["mask"][i] or probabilities[i] is None:
                continue
            true = bool(row["target"][i])
            pred = guessed == i if i < 3 and triplet else probabilities[i] >= 0.5
            m = metrics[label]
            m["known"] += 1
            m["correct"] += pred == true
            m["positive"] += true
            m["true_positive"] += pred and true
            m["false_positive"] += pred and not true
            m["false_negative"] += not pred and true
            m["brier_sum"] += (probabilities[i] - float(true)) ** 2
        trajectory = row.get("tcp_trajectory", [])
        if (
            previous
            and previous["context"]["instruction"] == row["context"]["instruction"]
            and previous["action_step"] == row["action_step"] - row["executed_rows"]
            and trajectory
            and previous.get("tcp_trajectory")
        ):
            for side in ("left", "right"):
                a = (
                    np.asarray(previous["tcp_trajectory"][-1][side])
                    - previous["tcp_trajectory"][0][side]
                )
                b = np.asarray(trajectory[-1][side]) - trajectory[0][side]
                if min(np.linalg.norm(a), np.linalg.norm(b)) >= 0.01:
                    eligible_pairs += 1
                    reversals += (
                        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) < -0.5
                    )
        previous = row
    for m in metrics.values():
        m.update(classification_metrics(m))
        brier_sum = m.pop("brier_sum")
        m["brier"] = brier_sum / m["known"] if m["known"] else None
    return dict(
        schema="robodojo-online-physical-audit/v1",
        chunks=len(rows),
        gate=gate_metrics(rows, review_config=review_config),
        known_chunks=sum(any(r["mask"]) for r in rows),
        label_scopes={
            scope: sum(
                row.get("label_scope", "collision_free_primitive") == scope
                for row in rows
            )
            for scope in sorted(
                {row.get("label_scope", "collision_free_primitive") for row in rows}
            )
        },
        labels=metrics,
        result_confusion=confusion,
        result_labels=list(LABELS[:3]),
        trajectory=dict(
            reversals=int(reversals),
            eligible_arm_pairs=eligible_pairs,
            criterion="adjacent same-instruction measured TCP displacements >=1 cm, cosine < -0.5; excludes intervening controller rows",
        ),
        unknown_reasons={
            reason: sum(reason in r["errors"] for r in rows)
            for reason in sorted({e for r in rows for e in r["errors"]})
        },
        controls_execution=False,
    )
