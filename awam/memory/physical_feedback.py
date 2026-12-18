"""Runtime Stage2 execution experience, separate from imagined evidence and priors.

The journal is task-instance Memory in the run output. It never edits the
hash-bound global/Family corpus or promotes predictions to physical labels.
"""

from __future__ import annotations

from dataclasses import asdict
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path

from awam.contracts.common import file_sha256, write_json
from awam.execution.physical_review import PhysicalPrediction


class PhysicalExperienceMemory:
    def __init__(self, output: Path, *, task: str, evidence_root: Path):
        self.path = Path(output).resolve()
        self.evidence_root = Path(evidence_root).resolve()
        if not self.path.is_relative_to(self.evidence_root):
            raise ValueError(
                "Instance Memory must stay inside the run evidence directory"
            )
        if not task.strip():
            raise ValueError("Task identity is required")
        self.task = task
        self.rows = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                if (
                    row.get("task") != task
                    or row.get("schema") != "awam-physical-experience/v1"
                ):
                    raise ValueError("Experience journal task/schema mismatch")
                self._check_observation(row["observation"])
                PhysicalPrediction(**row["prediction"]).validate()
                self.rows.append(row)

    def _check_observation(self, observation):
        if (
            observation.get("source") != "actual_observation"
            or not isinstance(observation.get("summary"), str)
            or not observation["summary"].strip()
        ):
            raise ValueError(
                "Memory requires an actual observed summary, never a prediction"
            )
        path = (self.evidence_root / observation["ref"]).resolve()
        if (
            path == self.path
            or not path.is_relative_to(self.evidence_root)
            or file_sha256(path) != observation["sha256"]
        ):
            raise ValueError("Observed Memory evidence path/hash mismatch")
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            if (
                isinstance(payload, dict)
                and payload.get("schema") == "awam-post-execution-observation/v1"
            ):
                from awam.execution.observation import CAMERAS

                if set(payload.get("images", {})) != set(CAMERAS):
                    raise ValueError("Observed cameras are incomplete")
                for record in payload["images"].values():
                    image = (self.evidence_root / record["ref"]).resolve()
                    if (
                        not image.is_relative_to(self.evidence_root)
                        or file_sha256(image) != record["sha256"]
                    ):
                        raise ValueError("Observed camera evidence path/hash mismatch")

    def record_observation(self, observation, *, executed_rows):
        """Store actual RGB/state; do not invent an object or task outcome."""
        import numpy as np
        from PIL import Image
        from uuid import uuid4
        from awam.execution.observation import validate_native_observation, CAMERAS

        if type(executed_rows) is not int or executed_rows < 1:
            raise ValueError("Actual positive executed-row count required")
        state = validate_native_observation(observation)
        directory = (
            self.evidence_root
            / "observed_memory"
            / f"{len(self.rows):06d}_{uuid4().hex[:12]}"
        )
        directory.mkdir(parents=True, exist_ok=False)
        images = {}
        for name in CAMERAS:
            path = directory / f"{name}.png"
            Image.fromarray(np.asarray(observation["observation"][name]["rgb"])).save(
                path
            )
            images[name] = dict(
                ref=str(path.relative_to(self.evidence_root)), sha256=file_sha256(path)
            )
        arm_joints = [float(state[i]) for i in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)]
        summary = (
            f"After {executed_rows} executed rows, observed arm joints are {arm_joints}. "
            "Current Head/Left/Right images are recorded; no object-effect or task-success conclusion is inferred from motion."
        )
        path = directory / "observation.json"
        path.write_text(
            json.dumps(
                dict(
                    schema="awam-post-execution-observation/v1",
                    source="actual_observation",
                    proprio=np.asarray(state).tolist(),
                    images=images,
                    summary=summary,
                ),
                allow_nan=False,
            )
            + "\n"
        )
        return dict(
            source="actual_observation",
            ref=str(path.relative_to(self.evidence_root)),
            sha256=file_sha256(path),
            summary=summary,
        )

    def __call__(self, planned, prediction: PhysicalPrediction, result):
        prediction.validate()
        rows = result.get("executed_rows", result.get("executed_action_steps"))
        if type(rows) is not int or rows < 1:
            # No actual motion means no executed experience, including rejected futures.
            return None
        observation = result.get("observed_evidence")
        if not isinstance(observation, dict):
            raise ValueError(
                "Executed experience requires hash-bound post-action observation"
            )
        self._check_observation(observation)
        observation = {
            key: observation[key] for key in ("source", "ref", "sha256", "summary")
        }
        row = {
            "schema": "awam-physical-experience/v1",
            "task": self.task,
            "instruction": planned.condition,
            "executed_rows": rows,
            "prediction": asdict(prediction),
            "prediction_scope": "wam_operation_only",
            "reset_arm": result.get("reset_arm"),
            "execution_error": result.get("error") or result.get("failure_reason"),
            "observation": observation,
            "status": "OBSERVED_INSTANCE_NOT_GENERAL_RULE",
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.rows.append(row)
        # Only observation-grounded content refreshes the Planner's Memory.
        return self.context()[-1]

    def context(self):
        return [
            {
                "source": "observed_execution",
                "task": self.task,
                "instruction": row["instruction"],
                "summary": row["observation"]["summary"],
                "observation_ref": row["observation"]["ref"],
                "observation_sha256": row["observation"]["sha256"],
            }
            for row in self.rows
        ]


class TaskSpecificMemory:
    """Native RPent file tools and task-specific layout over a writable release.

    Only the instance audit/recipe pair is extended. Global/Family leaves and
    the source release remain immutable. Failed episodes are valid experiences.
    """

    LAYERS = ("task_execution", "phead_capability")

    def __init__(self, source: Path, root: Path):
        from awam.memory.layered import LayeredPlannerMemory
        from awam.memory.materialization import _require_released_hash
        from awam.contracts.common import copy_verified_file

        self.root = Path(root).resolve()
        self.source = Path(source).resolve()
        if self.root.is_relative_to(self.source) or self.source.is_relative_to(
            self.root
        ):
            raise ValueError("Online Memory must be separate from the formal release")
        prior = LayeredPlannerMemory(self.source)
        prior.verify_integrity()
        with self._lock():
            manifest = self.root / "release_manifest.json"
            if not manifest.exists():
                hashes = {
                    **prior.manifest.get("artifacts_sha256", {}),
                    **prior.manifest.get("memory_artifacts", {}).get("files", {}),
                    **prior.manifest.get("global_memory", {}).get("leaves", {}),
                }
                for name, expected in hashes.items():
                    source_file = _require_released_hash(self.source, name, expected)
                    target = self.root / name
                    if not target.resolve().is_relative_to(self.root):
                        raise ValueError("Online Memory artifact escapes its root")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copy_verified_file(source_file, target)
                payload = dict(prior.manifest)
                payload["online_source_sha256"] = file_sha256(
                    self.source / "release_manifest.json"
                )
                write_json(manifest, payload)
            if self.manifest.get("online_source_sha256") != file_sha256(
                self.source / "release_manifest.json"
            ):
                raise ValueError("Online Memory prior identity mismatch")
            LayeredPlannerMemory(
                self.root, benchmark=prior.benchmark
            ).verify_integrity()

    @property
    def manifest(self):
        return json.loads((self.root / "release_manifest.json").read_text())

    @contextmanager
    def _lock(self):
        directory = self.root / "_internal"
        if not directory.resolve().is_relative_to(self.root):
            raise ValueError("Online Memory lock escapes its root")
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "merge.lock").open("a+") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield  # Closing the descriptor also releases the native merge lock.

    def learn(
        self,
        loop,
        model,
        experience,
        *,
        solved: bool | None,
        max_turns=16,
        mounted_memory=None,
    ):
        """Continue the executing Agent with native common tools, no robot/GT tools."""
        from uuid import uuid4
        from rpent.memory import MemoryManager
        from rpent.tools.toolkit import Toolkit
        from rpent.dashboard.events import NullDashboardEventSink
        from pydantic_ai.messages import ModelMessagesTypeAdapter

        if not experience.rows:
            return dict(status="NO_EXECUTED_EXPERIENCE")
        if (
            (solved is not None and type(solved) is not bool)
            or type(max_turns) is not int
            or max_turns < 4
        ):
            raise ValueError(
                "Explicit outcome and a bounded Memory turn budget required"
            )
        if not loop.native_message_history or not loop.conversation_id:
            raise ValueError(
                "Memory learning requires the executing native conversation"
            )
        if getattr(loop.model, "model_name", None) != getattr(
            model, "model_name", None
        ):
            raise ValueError(
                "Memory learning must continue the executing Planner model"
            )
        from awam.memory.layered import LayeredPlannerMemory

        task = LayeredPlannerMemory(self.root).resolve_task(experience.task)
        cell = task + "_" + uuid4().hex[:16]
        inbox = self.root / "_internal/inbox" / cell
        inbox.mkdir(parents=True, exist_ok=False)
        history = inbox / "conversation_before.json"
        history.write_bytes(
            ModelMessagesTypeAdapter.dump_json(loop.native_message_history)
        )
        drafts = {name: inbox / (name + ".json") for name in self.LAYERS}
        # The native file tools delegate all access to this narrowly scoped manager.
        allowed_reads = {
            experience.path,
            *(
                experience.evidence_root / row["observation"]["ref"]
                for row in experience.rows
            ),
        }
        manifest = self.manifest
        allowed_reads.update(
            self.root / name for name in manifest["global_memory"]["default_leaves"]
        )
        allowed_reads.add(self.root / manifest["tasks"][task]["task_family"])
        for reference in manifest["tasks"][task].get("references") or []:
            allowed_reads.update(
                self.root / "task-specific" / (reference + suffix)
                for suffix in (".json", "_recipe.jsonl")
            )
        if mounted_memory is not None:
            mounted = Path(mounted_memory).resolve()
            if not mounted.is_relative_to(experience.evidence_root):
                raise ValueError(
                    "Mounted episode Memory must stay inside its evidence run"
                )
            allowed_reads.update(
                path.resolve()
                for path in mounted.rglob("*")
                if path.is_file()
                and path.relative_to(mounted).parts[0]
                in {"global", "task-family", "task-specific", "MEMORY.md"}
            )

        class InstanceManager(MemoryManager):
            def _authorize(self, path, *, write):
                from rpent.utils.config import get_repo_root

                resolved = (get_repo_root() / path).resolve()
                if write:
                    if resolved not in drafts.values():
                        raise PermissionError(
                            "Only the two Task Specific drafts may be written"
                        )
                elif resolved not in allowed_reads and resolved not in drafts.values():
                    raise PermissionError(
                        "Only public observation evidence and task Memory may be read"
                    )
                return resolved

        manager = InstanceManager(
            self.root, memory_access="inbox_write", inbox_cell_tag=cell
        )
        store = self
        from rpent.tools.base import ToolResult

        class LearningToolkit(Toolkit):
            def execute_tool(self, name, input_dict):
                if name == "finish":
                    try:
                        store._validated_layers(inbox, experience)
                    except (ValueError, OSError, TypeError) as error:
                        return ToolResult(
                            data={
                                "error": str(error),
                                "repair": "Rewrite the two supplied drafts to the exact schema, preserving evidence; then finish again. Provenance is added by the host.",
                            }
                        )
                return super().execute_tool(name, input_dict)

        toolkit = LearningToolkit(
            memory=manager,
            state=loop.execution_state,
            dashboard_events=NullDashboardEventSink(),
        )
        prompt = """Continue this exact robot conversation to learn Task Specific experience.
Robot execution has ended; no action tools or simulator-private ground truth are available.
Use the actual observed images and robot measurements in your history and the supplied
execution journal. Predictions are hypotheses, not observations. Keep task_execution and
phead_capability separate. The former describes observed attempts, outcomes and tested
repairs; the latter describes when the PHead prediction was supported, contradicted or
unverified by visible evidence. A command, task outcome, lack of movement, or a rejected
unexecuted candidate cannot establish a Primitive or collision verdict. Do not infer
collision absence or object control from missing views. Do not invent a repair's efficacy.
Null prediction fields are untrained/unknown, never negative labels. Capability lessons
are conditional on the recorded PHead checkpoint and scene; re-evaluate after changes.
Use exactly these two top-level fields; the host adds provenance metadata.
Each layer must be JSON: {"summary": "concise instance lesson", "claims": [
{"record": 1, "observation": "actual visible/measured cue", "lesson": "conditional lesson",
"limitation": "uncertainty", "assessment": "supported|contradicted|unverified"}]}.
Record numbers are 1-based journal rows. Assessment is your observation-based judgment,
not simulator GT. Use unverified when evidence cannot distinguish outcomes. Empty claims
and a summary explaining no supported lesson are valid. In phead_capability, do not
claim predictions for Reset; mixed calls forecast only the WAM operation while the peer
controller can alter the scene. The forecast horizon may exceed the executed prefix.
Write both drafts with native write_text_file, then finish. Never edit Global/Family,
create a new route, treat this single episode as a general rule, or fabricate success.
"""
        user = json.dumps(
            dict(
                journal=str(experience.path),
                drafts={k: str(v) for k, v in drafts.items()},
                record_count=len(experience.rows),
            ),
            ensure_ascii=False,
        )
        validator = loop.output_validator
        try:
            # The execution validator concerns robot termination, not analysis finish.
            # A blocked robot run may legitimately finish Memory with a native dict.
            loop.output_validator = None
            result = loop.continue_solve(
                system_prompt=prompt,
                user_message=user,
                toolkit=toolkit,
                max_turns=max_turns,
                model=model,
            )
        finally:
            loop.output_validator = validator
        (inbox / "conversation_after.json").write_bytes(
            ModelMessagesTypeAdapter.dump_json(loop.native_message_history)
        )
        if result.error or not result.finish_result:
            raise RuntimeError(
                "Native Task Specific continuation did not finish: " + str(result.error)
            )
        return self.merge_memory(cell_tag=cell, experience=experience, solved=solved)

    def _validated_layers(self, inbox, experience):
        """One schema/evidence gate shared by native finish and publication."""
        layers = {}
        for name in self.LAYERS:
            value = json.loads((inbox / (name + ".json")).read_text())
            if (
                not isinstance(value, dict)
                or set(value) != {"summary", "claims"}
                or not isinstance(value["summary"], str)
                or not value["summary"].strip()
                or len(value["summary"]) > 2000
                or not isinstance(value["claims"], list)
            ):
                raise ValueError(
                    f"{name}: expected only summary (1..2000 chars) and claims (list); got "
                    + str(
                        list(value) if isinstance(value, dict) else type(value).__name__
                    )
                )
            for claim in value["claims"]:
                if not isinstance(claim, dict) or set(claim) != {
                    "record",
                    "observation",
                    "lesson",
                    "limitation",
                    "assessment",
                }:
                    raise ValueError("Invalid Task Specific claim")
                number = claim["record"]
                if type(number) is not int or not 1 <= number <= len(experience.rows):
                    raise ValueError("Claim must reference an executed journal row")
                for key in ("observation", "lesson", "limitation"):
                    if (
                        not isinstance(claim[key], str)
                        or not claim[key].strip()
                        or len(claim[key]) > 2000
                    ):
                        raise ValueError(
                            "Claim requires concise observation, lesson and limitation"
                        )
                if claim["assessment"] not in {
                    "supported",
                    "contradicted",
                    "unverified",
                }:
                    raise ValueError("Invalid observation-based assessment")
                row = experience.rows[number - 1]
                experience._check_observation(row["observation"])
                PhysicalPrediction(**row["prediction"]).validate()
            layers[name] = value
        return layers

    def merge_memory(self, *, cell_tag, experience, solved):
        """Adapt RPent's successful-only task pair archival for both instance layers.

        The native merge routine accepts only global/family Markdown drafts; this
        scoped adapter publishes its standard task-specific JSON/recipe pair.
        """
        import re
        import shutil
        from awam.memory.layered import LayeredPlannerMemory

        task = LayeredPlannerMemory(self.root).resolve_task(experience.task)
        if not re.fullmatch(re.escape(task) + r"_[a-z0-9_]+", cell_tag) or (
            solved is not None and type(solved) is not bool
        ):
            raise ValueError("Invalid Task Specific identity/outcome")
        inbox = self.root / "_internal/inbox" / cell_tag
        layers = self._validated_layers(inbox, experience)
        payload = dict(
            schema="awam-task-specific-experience/v1",
            task=task,
            source_task=experience.task,
            solved=solved,
            layers=layers,
            confidence="single-shot",
            phead_checkpoints=sorted(
                {row["prediction"]["checkpoint_sha256"] for row in experience.rows}
            ),
            judgment_source="rpent_observation_assessment_not_simulator_gt",
            journal=dict(
                ref=f"_internal/merged/{cell_tag}/evidence/{experience.path.name}",
                sha256=file_sha256(experience.path),
            ),
        )
        recipe = "".join(
            json.dumps(
                dict(
                    record=i + 1,
                    instruction=row["instruction"],
                    executed_rows=row["executed_rows"],
                    reset_arm=row.get("reset_arm"),
                    prediction={
                        key: row["prediction"][key]
                        for key in (
                            "success",
                            "intermediate",
                            "failure",
                            "forbidden_collision",
                            "interaction_formed",
                        )
                    },
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
            for i, row in enumerate(experience.rows)
        )
        with self._lock():
            manifest = self.manifest
            reference = f"task-specific/{cell_tag}.json"
            recipe_ref = f"task-specific/{cell_tag}_recipe.jsonl"
            if reference in manifest["artifacts_sha256"]:
                raise FileExistsError("Task Specific experience already merged")
            # Keep evidence with the native inbox archive, independent of run relocation.
            evidence = inbox / "evidence"
            evidence.mkdir(exist_ok=False)
            if [
                json.loads(line) for line in experience.path.read_text().splitlines()
            ] != experience.rows:
                raise ValueError("Experience journal changed during learning")
            shutil.copy2(experience.path, evidence / experience.path.name)
            for row in experience.rows:
                observation = row["observation"]
                experience._check_observation(observation)
                paths = {observation["ref"]: observation["sha256"]}
                source = experience.evidence_root / observation["ref"]
                if source.suffix == ".json":
                    paths.update(
                        {
                            item["ref"]: item["sha256"]
                            for item in json.loads(source.read_text())
                            .get("images", {})
                            .values()
                        }
                    )
                for name, expected in paths.items():
                    destination = evidence / name
                    if not destination.resolve().is_relative_to(evidence.resolve()):
                        raise ValueError("Experience evidence escapes archive")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(experience.evidence_root / name, destination)
                    if file_sha256(destination) != expected:
                        raise ValueError("Archived observation hash mismatch")
            directory = self.root / "task-specific"
            directory.mkdir(exist_ok=True)
            write_json(self.root / reference, payload)
            (self.root / recipe_ref).write_text(recipe)
            for name in (reference, recipe_ref):
                manifest["artifacts_sha256"][name] = file_sha256(self.root / name)
            manifest["tasks"][task].setdefault("references", []).append(cell_tag)
            archive = self.root / "_internal/merged" / cell_tag
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(inbox), str(archive))
            for path in archive.rglob("*"):
                if path.is_file():
                    manifest["artifacts_sha256"][str(path.relative_to(self.root))] = (
                        file_sha256(path)
                    )
            # Publish the pair and its evidence together by replacing the manifest last.
            write_json(self.root / "release_manifest.json", manifest)
        return dict(
            status="MERGED_TASK_SPECIFIC",
            task=task,
            reference=cell_tag,
            layers=list(layers),
            solved=solved,
            semantic_truth="observation_based_not_independently_verified",
        )
