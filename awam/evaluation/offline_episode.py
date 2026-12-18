"""One native RPent conversation, gated recorded transitions, first GT mismatch stop.

Each matched call advances exactly the configured recorded action prefix, never a segment.
References and unvisited observations stay evaluator-private. A full match is
GT route reproduction, never benchmark-native physical task success.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic_ai.messages import ModelMessagesTypeAdapter
from rpent.tools import ToolResult, tool

from awam.contracts.common import canonical_hash, file_sha256, project_path
from awam.contracts.robodojo import load_released_conditions
from awam.evaluation.model_audits import article_insensitive_actions_equal
from awam.evaluation.episode import evaluate_episode
from awam.evaluation.offline_decision import _write, load_frozen
from awam.memory.layered import LayeredPlannerMemory
from awam.planner.models.api import ApiPlannerConfig, NativeAuditedApiModel
from awam.planner.primitives import (
    ControllerLaneCall,
    split_reset_lanes,
    PrimitiveConditionRegistry,
    PrimitiveLaneCall,
    action_lane_models,
    source_primitive_action,
)
from awam.planner.toolkit import HarnessVLAToolkit, execute_primitive_input_schema

SCHEMA = "awam-continuous-offline-memory/v2"
INPUT_SCHEMA = "awam-recorded-28-episodes/v1"
REAL_INPUT_SCHEMA = "awam-recorded-real-episodes/v1"


def _load_recorded(frozen: Path, manifest: dict) -> tuple[dict, list[dict]]:
    steps = manifest.get("dispatch_steps")
    if steps != 28 and not (steps == 24 and manifest.get("benchmark") == "real_robot"):
        raise ValueError("unsupported recorded execution prefix")
    if (
        file_sha256(Path(manifest["dataset"]) / "dataset_manifest.json")
        != manifest["dataset_manifest_sha256"]
    ):
        raise ValueError("strict replay dataset release drift")
    for name, digest in manifest["artifacts_sha256"].items():
        path = (frozen / name).resolve()
        if not path.is_relative_to(frozen.resolve()) or file_sha256(path) != digest:
            raise ValueError(f"strict replay asset hash/path mismatch: {name}")
    observations = {}
    for row in map(
        json.loads, (frozen / "observations.jsonl").read_text().splitlines()
    ):
        key = row["task"], row["episode"], row["frame"]
        if key in observations or set(row["images"]) != {
            "head",
            "left_wrist",
            "right_wrist",
        }:
            raise ValueError("duplicate or incomplete strict observation")
        if any(
            path not in manifest["artifacts_sha256"] for path in row["images"].values()
        ):
            raise ValueError("unbound strict observation image")
        observations[key] = {
            k: v for k, v in row.items() if k not in {"task", "episode"}
        }
    episodes = list(
        map(json.loads, (frozen / "episodes.jsonl").read_text().splitlines())
    )
    if (
        len(episodes) != manifest["episode_count"]
        or len({e["task"] for e in episodes}) != manifest["task_count"]
    ):
        raise ValueError("strict replay episode/task coverage mismatch")
    for episode in episodes:
        if (
            canonical_hash({k: v for k, v in episode.items() if k != "episode_sha256"})
            != episode["episode_sha256"]
        ):
            raise ValueError("strict episode content drift")
        allowed_splits = {"development", "train"} | (
            {"confirmation"} if manifest.get("confirmation_used") else set()
        )
        if episode["dispatch_steps"] != steps or episode["split"] not in allowed_splits:
            raise ValueError("invalid strict dispatch/split")
        local = {
            f: obs
            for (t, e, f), obs in observations.items()
            if (t, e) == (episode["task"], episode["episode"])
        }
        count = episode["valid_action_count"] // steps
        if (
            len(episode["cases"]) != count
            or episode["tail_rows"] != episode["valid_action_count"] % steps
        ):
            raise ValueError("strict replay prefix count/tail mismatch")
        if not all(frame in local for frame in range(0, count * steps + 1, steps)):
            raise ValueError("strict replay missing exact post-prefix observation")
        for index, case in enumerate(episode["cases"]):
            frame = index * steps
            start, end = case["reference"]["interval"]
            if (
                case["frame"] != frame
                or case["current"] != local[frame]
                or not start <= frame <= end
            ):
                raise ValueError("strict decision frame/reference mismatch")
        from awam.planner.primitives import canonical_recorded_action

        for case in episode["cases"]:
            case["reference"]["action"] = canonical_recorded_action(
                case["reference"].get("action")
            )
            if manifest.get("benchmark") == "real_robot":
                from awam.adapters.real import public_action

                case["reference"]["action"] = public_action(case["reference"]["action"])
            if case["reference"].get("annotated_lanes"):
                case["reference"]["annotated_lanes"] = canonical_recorded_action(
                    case["reference"]["annotated_lanes"]
                )
        episode["observations"] = local
    return manifest, episodes


def load_episodes(frozen: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((frozen / "manifest.json").read_text())
    if manifest.get("schema") in {INPUT_SCHEMA, REAL_INPUT_SCHEMA}:
        return _load_recorded(frozen, manifest)
    manifest, cases = load_frozen(frozen)
    if "observations.jsonl" not in manifest["artifacts_sha256"]:
        raise ValueError(
            "continuous replay requires freshly frozen observations.jsonl including final endpoints"
        )
    observations = {}
    for row in map(
        json.loads, (frozen / "observations.jsonl").read_text().splitlines()
    ):
        key = row["task"], row["episode"], row["frame"]
        if key in observations:
            raise ValueError("duplicate replay observation")
        if set(row["images"]) != {"head", "left_wrist", "right_wrist"} or any(
            path not in manifest["artifacts_sha256"] for path in row["images"].values()
        ):
            raise ValueError("unbound replay image")
        observations[key] = {
            k: v for k, v in row.items() if k not in {"task", "episode"}
        }
    episodes = []
    for source in manifest["episodes"]:
        task, number = source["task"], source["episode"]
        chain = sorted(
            (c for c in cases if (c["task"], c["episode"]) == (task, number)),
            key=lambda c: c["frame"],
        )
        if not chain or chain[0]["frame"] != 0:
            raise ValueError("replay must begin at frame zero")
        for i, case in enumerate(chain):
            start, end = case["reference"]["interval"]
            if start != case["frame"] or (
                i and start != chain[i - 1]["reference"]["interval"][1] + 1
            ):
                raise ValueError(
                    "replay cannot skip excluded segments or missing intervals"
                )
            if observations.get((task, number, start)) != case["current"]:
                raise ValueError("replay start differs from frozen case")
            if (task, number, end) not in observations:
                raise ValueError("replay endpoint absent")
        local = {
            frame: observation
            for (t, e, frame), observation in observations.items()
            if (t, e) == (task, number)
        }
        episodes.append(
            {
                "episode_id": f"{task}_e{number:03d}",
                "task": task,
                "episode": number,
                "task_instruction": chain[0]["task_instruction"],
                "cases": chain,
                "observations": local,
            }
        )
    return manifest, episodes


def bind_reference_segments(frozen: Path, episodes: list[dict]) -> str:
    """Load hash-bound annotation neighbors privately, never into Agent history."""
    manifest = json.loads((frozen / "manifest.json").read_text())
    if manifest.get("benchmark") == "real_robot":
        # Frozen references include source-bound corrections and quiet lead-ins;
        # never recover them by ambiguous source episode numbers across partitions.
        path = frozen / "gt_compositions.jsonl"
        digest = file_sha256(path)
        if digest != manifest["artifacts_sha256"]["gt_compositions.jsonl"]:
            raise ValueError("real boundary reference source hash mismatch")
        from awam.adapters.real import public_action

        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for episode in episodes:
            segments = [
                dict(
                    row,
                    action=public_action(row.get("action")),
                    tolerance_safe=row["status"] == "INCLUDED",
                )
                for row in rows
                if (row["task"], row["episode"])
                == (episode["task"], episode["episode"])
            ]
            segments.sort(key=lambda r: r["interval"][0])
            # episodes.jsonl is hash-checked by load_episodes. Its private
            # references own any reviewed corrections / same-prefix projection.
            references = {
                tuple(c["reference"]["interval"]): c["reference"]
                for c in episode["cases"]
            }
            bound = [
                dict(ref, tolerance_safe=ref["status"] == "INCLUDED")
                for ref in references.values()
            ]
            # Preserve unsampled phases only where they do not overlap any
            # authoritative dispatch reference (including quiet projections).
            bound.extend(
                r
                for r in segments
                if not any(
                    r["interval"][0] <= ref["interval"][1]
                    and ref["interval"][0] <= r["interval"][1]
                    for ref in references.values()
                )
            )
            segments = sorted(bound, key=lambda r: r["interval"][0])
            episode["reference_segments"] = segments
        return digest
    dataset = Path(manifest["dataset"])
    released = json.loads((dataset / "dataset_manifest.json").read_text())
    path = dataset / "compositions.jsonl"
    digest = file_sha256(path)
    if digest != released["artifacts_sha256"]["compositions.jsonl"]:
        raise ValueError("boundary reference source hash mismatch")
    grouped = {(e["task"], e["episode"]): [] for e in episodes}
    for row in map(json.loads, path.read_text().splitlines()):
        key = row["task"], row["episode"]
        if key in grouped:
            lanes = row["normalized_lanes"]
            grouped[key].append(
                {
                    "interval": row["interval"],
                    "action": (
                        source_primitive_action(lanes.get("left"), lanes.get("right"))
                        if row["status"] == "INCLUDED"
                        else None
                    ),
                    "instruction": (
                        row["instruction"] if row["status"] == "INCLUDED" else None
                    ),
                    "status": row["status"],
                    "annotated_lanes": {
                        side: {"primitive": lane["primitive"]}
                        for side, lane in lanes.items()
                    },
                    "tolerance_safe": row["status"] == "INCLUDED",
                }
            )
    for episode in episodes:
        segments = sorted(
            grouped[episode["task"], episode["episode"]], key=lambda r: r["interval"][0]
        )
        for case in episode["cases"]:
            refs = [
                r for r in segments if r["interval"] == case["reference"]["interval"]
            ]
            if (
                len(refs) != 1
                or refs[0]["instruction"] != case["reference"]["instruction"]
            ):
                raise ValueError("boundary references disagree with frozen GT")
        episode["reference_segments"] = segments
    return digest


def _observation_reference(reference: dict, task: str | None = None) -> bool:
    lanes = reference.get("annotated_lanes", {})
    kinds = {lane.get("primitive") for lane in lanes.values()}
    pure_observe = (
        bool(kinds) and "Observe" in kinds and kinds <= {"Observe", "inactive"}
    )
    # Tic-tac-toe source intervals include arm return while the opponent plays.
    # This is passive expert replay, not executing Reset through observe.
    turn_wait = (
        task == "play_tic_tac_toe"
        and reference.get("action") is None
        and reference.get("status") == "NO_MANIPULATION"
        and bool(kinds)
        and kinds <= {"Observe", "Reset", "inactive"}
    )
    return pure_observe or turn_wait


def _reset_reference(reference: dict, arm: str | None = None) -> bool:
    from awam.planner.primitives import display_action_lanes

    lanes = display_action_lanes(reference.get("annotated_lanes", {}))
    kinds = {lane.get("primitive") for lane in lanes.values()}
    reset_arms = {
        side for side, lane in lanes.items() if lane.get("primitive") == "Reset"
    }
    requested = {"left", "right"} if arm == "both" else {arm} if arm else reset_arms
    return (
        reference.get("action") is None
        and reference.get("status") == "NO_MANIPULATION"
        and bool(reset_arms)
        and kinds <= {"Reset", "inactive"}
        and requested == reset_arms
    )


class RecordedEpisode:
    def __init__(
        self,
        episode: dict,
        frozen: Path,
        registry: PrimitiveConditionRegistry,
        *,
        matching: str = "strict",
        semantic_judge=None,
    ):
        self.episode, self.frozen, self.registry = episode, frozen, registry
        if matching not in {"strict", "boundary", "sequence"}:
            raise ValueError("unknown recorded matching policy")
        if matching == "boundary" and not episode.get("reference_segments"):
            raise ValueError("boundary matching requires bound annotation neighbors")
        self.semantic_judge = semantic_judge
        self.matching = matching
        self.sequence = None
        if matching == "sequence":
            from awam.evaluation.recorded_actions import PrimitiveSequenceMatcher

            phases = []
            for reference in episode.get("reference_segments", []):
                action = reference.get("action")
                if action:
                    tool_name = "execute_primitive"
                    args = {
                        side: action[side]
                        for side in ("left", "right", "dual_arm")
                        if action.get(side)
                    }
                elif self.is_observation_reference(reference):
                    tool_name, args = "observe", {}
                elif _reset_reference(reference):
                    # Source posture returns are optional coordination, not ordered task events.
                    continue
                elif reference.get("annotated_lanes") and all(
                    lane["primitive"] == "inactive"
                    for lane in reference["annotated_lanes"].values()
                ):
                    continue
                else:
                    # Missing/rejected evidence is an unskippable source gap.
                    tool_name, args = "unsupported_source_phase", {}
                phases.append(
                    dict(tool=tool_name, arguments=args, interval=reference["interval"])
                )
            self.sequence = PrimitiveSequenceMatcher(phases)
        self.strict_prefix = 0
        self.strict_closed = False
        self.used_boundaries: set[int] = set()
        self.boundary_uses: dict[int, tuple[str, int]] = {}
        self.strict_segments: set[tuple[int, int]] = set()
        self.boundary_segments: set[tuple[int, int]] = set()
        self.free_observation = episode.get("observation_policy") == "free"
        self.skipped_manipulation_windows = 0
        self.first_operation_frame = None
        self.skipped_reset_windows: list[dict] = []
        self.index = 0
        self.frame = 0
        self.records: list[dict] = []
        self.terminal_reason: str | None = None
        self.dispatch_steps = episode.get("dispatch_steps")
        if self.dispatch_steps != 28 and not (
            self.dispatch_steps == 24 and episode.get("benchmark") == "real_robot"
        ):
            raise ValueError("unsupported recorded execution prefix")
        self._check_boundary()

    def _check_boundary(self):
        # Reset-only reference windows are coordination, not scored operations.
        # Move only through hash-bound recording snapshots, never simulate home.
        if self.episode.get("benchmark") == "real_robot":
            while self.index < len(self.episode["cases"]):
                case = self.episode["cases"][self.index]
                if not _reset_reference(case["reference"]):
                    break
                next_frame = self.frame + self.dispatch_steps
                if next_frame not in self.episode.get("observations", {}):
                    self.terminal_reason = "RECORDING_EVIDENCE_UNAVAILABLE"
                    return
                self.skipped_reset_windows.append(
                    dict(
                        case_id=case["case_id"],
                        frame=self.frame,
                        next_recorded_frame=next_frame,
                        reference=case["reference"],
                        scoring_excluded=True,
                        physical_execution=False,
                    )
                )
                self.index += 1
                self.frame = next_frame
        if self.sequence is not None:
            if self.sequence.complete:
                self.terminal_reason = "SEQUENCE_MATCHED"
            elif self.index == len(self.episode["cases"]):
                self.terminal_reason = "SEQUENCE_INCOMPLETE_AT_RECORDING_END"
            return
        if self.index == len(self.episode["cases"]):
            self.terminal_reason = (
                f"TAIL_SHORTER_THAN_{self.dispatch_steps}"
                if self.episode["tail_rows"]
                else (
                    "RESET_EXCLUDED_GRID_MATCHED"
                    if self.skipped_reset_windows
                    else (
                        "BOUNDARY_GRID_MATCHED"
                        if self.used_boundaries
                        else "GT_GRID_MATCHED"
                    )
                )
            )
        elif (
            self.episode["cases"][self.index]["reference"].get("action") is None
            and not self.is_observation_reference(
                self.episode["cases"][self.index]["reference"]
            )
            and not _reset_reference(self.episode["cases"][self.index]["reference"])
        ):
            self.terminal_reason = "UNSUPPORTED_REFERENCE_NON_MANIPULATION"

    def is_observation_reference(self, reference: dict) -> bool:
        if (
            self.episode.get("benchmark") == "real_robot"
            and reference.get("status") == "NO_MANIPULATION"
            and reference.get("action") is None
            and reference.get("annotated_lanes")
            and all(
                lane.get("primitive") == "inactive"
                for lane in reference["annotated_lanes"].values()
            )
        ):
            return True
        return _observation_reference(reference, self.episode.get("task"))

    def stopped(self) -> bool:
        return self.terminal_reason is not None

    def snapshot(self) -> dict:
        observation = self.episode["observations"][self.frame]
        result = dict(observation["snapshot"])
        # Replay provenance stays in the private run manifest, not sensor feedback.
        for name, key in (
            ("head", "_image_bytes"),
            ("left_wrist", "_image_cam_bytes"),
            ("right_wrist", "_image_wrist_bytes"),
        ):
            result[key] = (self.frozen / observation["images"][name]).read_bytes()
        return result

    def boundary_match(
        self, instruction: str | None, case: dict, arguments: dict | None = None
    ) -> dict | None:
        if self.matching != "boundary" or not self.records:
            return None
        # Annotation cards may divide repetitions of one unchanged complete
        # operation. Keep source labels intact; group only for timing alignment.
        phases = []
        for segment in self.episode["reference_segments"]:
            if (
                phases
                and segment["tolerance_safe"]
                and phases[-1]["tolerance_safe"]
                and segment["instruction"] == phases[-1]["instruction"]
                and segment.get("action") == phases[-1].get("action")
                and phases[-1]["interval"][1] + 1 == segment["interval"][0]
            ):
                phases[-1]["interval"][1] = segment["interval"][1]
                phases[-1]["source_intervals"].append(tuple(segment["interval"]))
            else:
                phases.append(
                    {
                        **segment,
                        "interval": list(segment["interval"]),
                        "source_intervals": [tuple(segment["interval"])],
                    }
                )
        index = next(
            i
            for i, r in enumerate(phases)
            if tuple(case["reference"]["interval"]) in r["source_intervals"]
        )
        current = phases[index]
        if not current["tolerance_safe"]:
            return None

        def visited(phase):
            return any(
                i in self.strict_segments or i in self.boundary_segments
                for i in phase["source_intervals"]
            )

        candidates = []
        previous = next(
            (r for r in reversed(self.records) if not r.get("scoring_excluded")), {}
        )
        if index + 1 < len(phases):
            nxt = phases[index + 1]
            boundary = nxt["interval"][0]
            if (
                0 < boundary - self.frame <= 56
                and current["interval"][1] + 1 == boundary
                and visited(current)
            ):
                candidates.append(("EARLY", boundary, nxt))
        if index:
            prev = phases[index - 1]
            boundary = current["interval"][0]
            if (
                0 <= self.frame - boundary <= 56
                and prev["interval"][1] + 1 == boundary
                and previous.get("instruction") == prev["instruction"]
                and visited(prev)
                and self.frame + self.dispatch_steps <= current["interval"][1]
                and self.index + 1 < len(self.episode["cases"])
            ):
                candidates.append(("LATE", boundary, prev))
        for direction, boundary, neighbor in candidates:
            prior_direction, count = self.boundary_uses.get(boundary, (direction, 0))
            if (
                prior_direction == direction
                and count < 2
                and neighbor["tolerance_safe"]
                and (
                    (instruction is not None and neighbor["instruction"] == instruction)
                    or (
                        arguments is not None
                        and neighbor.get("action")
                        and article_insensitive_actions_equal(
                            arguments, neighbor["action"]
                        )
                    )
                )
            ):
                self.boundary_uses[boundary] = (direction, count + 1)
                return {
                    "direction": direction,
                    "boundary_frame": boundary,
                    "offset_rows": self.frame - boundary,
                    "neighbor_interval": neighbor["interval"],
                    "window_limit": 2,
                    "use_index": count + 1,
                    "evidence": "up to two 28-row windows of transition timing only; not physical completion or event-count verification",
                }
        return None

    def ignore_reset(self, arm: str) -> dict:
        case = self.episode["cases"][self.index]
        self.records.append(
            dict(
                index=self.index,
                frame=self.frame,
                case_id=case["case_id"],
                reference=case["reference"],
                instruction=None,
                decision={"tool": "reset", "arguments": {"arm": arm}},
                status="RESET_IGNORED",
                matched=False,
                strict_matched=False,
                advanced=False,
                recorded_rows=0,
                scoring_excluded=True,
                physical_execution=False,
            )
        )
        return dict(
            executed_action_steps=0,
            physical_execution=False,
            reset_evidence="Reset excluded from offline matching; no physical home execution or new sensor evidence is established. Do not repeat Reset solely because the recorded pose is unchanged; continue the pending task.",
        )

    def decide(self, name: str, arguments: dict) -> dict:
        # Public tool validation owns reason; private replay matches physical lanes only.
        scoring_schema = execute_primitive_input_schema()
        scoring_schema["required"] = [
            k for k in scoring_schema.get("required", []) if k != "reason"
        ]
        if self.stopped():
            return {"error": "recorded episode stopped; no transition performed"}
        if (
            self.episode.get("benchmark") == "real_robot"
            and name == "reset"
            and set(arguments) <= {"arm"}
            and arguments.get("arm", "both") in {"left", "right", "both"}
        ):
            return self.ignore_reset(arguments.get("arm", "both"))
        case = self.episode["cases"][self.index]
        row = {
            "index": self.index,
            "case_id": case["case_id"],
            "frame": self.frame,
            "decision": {"tool": name, "arguments": arguments},
            "reference": case["reference"],
            "matched": False,
            "strict_matched": False,
            "boundary_tolerance": None,
            "advanced": False,
            "recorded_rows": 0,
            "physical_execution": False,
        }
        status = "GT_MISMATCH"
        expected = actual = None
        advance_rows = self.dispatch_steps
        if name != "observe" and self.first_operation_frame is None:
            self.first_operation_frame = self.frame
        if name == "reset":
            arm = arguments.get("arm", "both")
            if (
                set(arguments) <= {"arm"}
                and arm in {"left", "right", "both"}
                and _reset_reference(case["reference"], arm)
                and self.frame + advance_rows in self.episode["observations"]
            ):
                status = "RESET_MATCH"
                row["matched"] = row["advanced"] = row["strict_matched"] = True
                row["reset_evidence"] = (
                    "source Reset phase replay only; not verified physical episode-start posture execution"
                )
            else:
                status = "RESET_OBSERVATION_UNAVAILABLE"
        elif name == "observe":
            windows = 0
            for candidate in self.episode["cases"][self.index : self.index + 1]:
                if not self.is_observation_reference(candidate["reference"]):
                    break
                windows += 1
            if not windows:
                status = "OBSERVE_AT_MANIPULATION"
            advance_rows = windows * self.dispatch_steps
            if (
                not arguments
                and advance_rows
                and self.frame + advance_rows in self.episode["observations"]
            ):
                if self.free_observation:
                    status = "OBSERVE_ONLY"
                    row["advanced"] = True
                    self.skipped_manipulation_windows += sum(
                        not self.is_observation_reference(c["reference"])
                        for c in self.episode["cases"][
                            self.index : self.index + windows
                        ]
                    )
                else:
                    status = "OBSERVE_MATCH"
                    row["matched"] = row["advanced"] = row["strict_matched"] = True
        elif self.free_observation and self.skipped_manipulation_windows:
            status = "MISSED_MANIPULATION_START"
        elif self.is_observation_reference(case["reference"]):
            status = (
                "RECORDING_EVIDENCE_UNAVAILABLE"
                if self.episode.get("benchmark") == "real_robot"
                else (
                    "OBSERVATION_INCOMPLETE" if self.free_observation else "GT_MISMATCH"
                )
            )
        elif name == "execute_primitive":
            if not Draft202012Validator(scoring_schema).is_valid(arguments):
                status = "MODEL_TOOL_SCHEMA_ERROR"
            else:
                reference_action = case["reference"]["action"] or {}
                try:
                    expected = self.registry.resolve(
                        **action_lane_models(reference_action)
                    )
                except (ValueError, TypeError):
                    expected = None
                    if (
                        self.episode.get("benchmark") == "real_robot"
                        and reference_action
                    ):
                        # A recording may omit a controller Reset lane from a
                        # train-published complete binding. Resolve that private
                        # scoring reference without creating a runtime capability.
                        def operation(action):
                            return {
                                k: v
                                for k, v in action.items()
                                if not isinstance(v, dict)
                                or v.get("primitive") != "Reset"
                            }

                        candidates = [
                            call
                            for call in getattr(self.registry, "public_calls", ())
                            if any(
                                isinstance(v, dict) and v.get("primitive") == "Reset"
                                for v in call.values()
                            )
                            and operation(call) == operation(reference_action)
                        ]
                        if len(candidates) == 1:
                            reference_action = candidates[0]
                            expected = self.registry.resolve(
                                **action_lane_models(reference_action)
                            )
                            row["reference_reset_binding"] = reference_action
                try:
                    lanes = action_lane_models(arguments)
                    if not any(
                        lanes.get(side) for side in ("left", "right", "dual_arm")
                    ):
                        raise ValueError("controller-only reset has no WAM binding")
                    actual = self.registry.resolve(**lanes)
                    row["instruction"] = actual.instruction
                except (ValueError, TypeError):
                    actual = None
                if expected is None:
                    status = (
                        "RECORDING_EVIDENCE_UNAVAILABLE"
                        if self.episode.get("benchmark") == "real_robot"
                        and case["reference"].get("action") is None
                        else "REFERENCE_CAPABILITY_GAP"
                    )
                elif (
                    self.episode.get("benchmark") == "real_robot"
                    and any(
                        isinstance(v, dict) and v.get("primitive") == "Reset"
                        for v in [*arguments.values(), *reference_action.values()]
                    )
                    and {
                        k: v
                        for k, v in arguments.items()
                        if not isinstance(v, dict) or v.get("primitive") != "Reset"
                    }
                    == {
                        k: v
                        for k, v in reference_action.items()
                        if not isinstance(v, dict) or v.get("primitive") != "Reset"
                    }
                ):
                    status = "MATCH"
                    row["matched"] = row["advanced"] = row["strict_matched"] = True
                    row["reset_lane_difference_ignored"] = True
                    row["runtime_prediction_resolvable"] = actual is not None
                elif actual is None:
                    status = "UNSUPPORTED_PREDICTION"
                elif actual.instruction == expected.instruction:
                    status = "MATCH"
                    row["matched"] = row["advanced"] = row["strict_matched"] = True
                else:
                    tolerance = self.boundary_match(actual.instruction, case)
                    if tolerance:
                        status = "BOUNDARY_MATCH"
                        row["matched"] = row["advanced"] = True
                        row["boundary_tolerance"] = tolerance
                        self.used_boundaries.add(tolerance["boundary_frame"])
        if (
            self.episode.get("benchmark") != "real_robot"
            and not row["matched"]
            and name == "execute_primitive"
            and expected is not None
            and status in {"GT_MISMATCH", "UNSUPPORTED_PREDICTION"}
        ):
            tolerance = self.boundary_match(
                actual.instruction if actual else None, case, arguments
            )
            if tolerance:
                status = "BOUNDARY_MATCH"
                row["matched"] = row["advanced"] = True
                row["boundary_tolerance"] = tolerance
                self.used_boundaries.add(tolerance["boundary_frame"])
        if (
            self.episode.get("benchmark") != "real_robot"
            and not row["matched"]
            and name == "execute_primitive"
            and status
            in {"GT_MISMATCH", "UNSUPPORTED_PREDICTION", "REFERENCE_CAPABILITY_GAP"}
            and case["reference"].get("action") is not None
            and article_insensitive_actions_equal(
                arguments, case["reference"]["action"]
            )
        ):
            row["exact_match_status"] = status
            row["runtime_prediction_resolvable"] = actual is not None
            row["runtime_reference_resolvable"] = expected is not None
            row["article_equivalence"] = True
            status = "ARTICLE_MATCH"
            row["matched"] = row["advanced"] = True
        if (
            not row["matched"]
            and self.semantic_judge is not None
            and name == "execute_primitive"
            and case["reference"].get("action") is not None
            and status
            in {"GT_MISMATCH", "UNSUPPORTED_PREDICTION", "REFERENCE_CAPABILITY_GAP"}
        ):
            row["exact_match_status"] = status
            audit = self.semantic_judge(
                arguments,
                case["reference"]["action"],
                self.episode["observations"][self.frame],
                self.frozen,
            )
            row["semantic_equivalence"] = audit
            row["runtime_prediction_resolvable"] = actual is not None
            row["runtime_reference_resolvable"] = expected is not None
            if audit["verdict"] == "equivalent":
                status = "SEMANTIC_MATCH"
                row["matched"] = row["advanced"] = True
            elif audit["verdict"] == "uncertain":
                status = (
                    "SEMANTIC_JUDGE_ERROR"
                    if audit.get("error_type")
                    else "SEMANTIC_UNCERTAIN"
                )
        if self.sequence is not None:
            row["frame_alignment_status"] = status
            row["frame_alignment_matched"] = row["matched"]
            valid = (
                name == "execute_primitive"
                and Draft202012Validator(scoring_schema).is_valid(arguments)
                or name == "observe"
                and not arguments
                or name == "reset"
                and set(arguments) <= {"arm"}
                and arguments.get("arm", "both") in {"left", "right", "both"}
            )
            audit = (
                self.sequence.match(name, arguments)
                if valid
                else {"matched": False, "evidence": "invalid tool arguments"}
            )
            row["sequence_match"] = audit
            if name == "execute_primitive" and valid and not row.get("instruction"):
                try:
                    lanes = action_lane_models(arguments)
                    if any(lanes.get(side) for side in ("left", "right", "dual_arm")):
                        row["instruction"] = self.registry.resolve(**lanes).instruction
                except (ValueError, TypeError):
                    pass
            row["matched"] = row["advanced"] = audit["matched"]
            row["strict_matched"] = bool(audit["matched"] and row["strict_matched"])
            status = (
                "SEQUENCE_MATCH"
                if audit["matched"]
                else (
                    "MODEL_TOOL_SCHEMA_ERROR"
                    if not valid
                    else "SEQUENCE_ORDER_MISMATCH"
                )
            )
            if audit["matched"]:
                advance_rows = self.dispatch_steps
        row["status"] = status
        if (
            not row["matched"]
            and name == "execute_primitive"
            and status == "GT_MISMATCH"
        ):
            from awam.evaluation.recorded_actions import strike_window_conflict

            diagnosis = strike_window_conflict(
                self.records,
                self.episode.get("reference_segments", []),
                self.frame,
                arguments,
            )
            if diagnosis:
                row["recorded_window_conflict"] = diagnosis
        if status == "BOUNDARY_MATCH":
            start, end = row["boundary_tolerance"]["neighbor_interval"]
            self.boundary_segments.update(
                tuple(segment["interval"])
                for segment in self.episode["reference_segments"]
                if start <= segment["interval"][0] <= segment["interval"][1] <= end
            )
        if status in {"ARTICLE_MATCH", "SEMANTIC_MATCH"}:
            self.strict_segments.add(tuple(case["reference"]["interval"]))
        if row["strict_matched"]:
            self.strict_segments.add(tuple(case["reference"]["interval"]))
            if not self.strict_closed:
                self.strict_prefix += advance_rows // self.dispatch_steps
        elif not (self.free_observation and name == "observe"):
            self.strict_closed = True
        if row["advanced"]:
            self.index += advance_rows // self.dispatch_steps
            self.frame += advance_rows
            if self.frame not in self.episode["observations"]:
                raise ValueError(
                    "exact post-transition observation absent; refusing segment jump"
                )
            row["recorded_rows"] = advance_rows
            row["next_recorded_frame"] = self.frame
            self._check_boundary()
            # The fresh snapshot already supplies action_step and observations.
            # Replay provenance and row counts belong to the private records,
            # not repeated hints about completion in the Planner conversation.
            public = {}
        else:
            self.terminal_reason = status
            # No expected action, verdict or unvisited frame enters model history.
            public = {"error": "recorded evaluation stopped; no transition performed"}
        self.records.append(row)
        return public


class RecordedEpisodeToolkit(HarnessVLAToolkit):
    def __init__(self, *, replay: RecordedEpisode, **kwargs):
        self.replay = replay
        self.reads: list[dict] = []
        super().__init__(**kwargs)
        from awam.planner.toolkit import align_rpent_tools

        align_rpent_tools(self, benchmark=replay.episode.get("benchmark"))

    def _reject_recorded_reset(self, arm, arguments=None):
        replay = self.replay
        case = replay.episode["cases"][replay.index]
        replay.terminal_reason = "RESET_OBSERVATION_UNAVAILABLE"
        replay.records.append(
            dict(
                index=replay.index,
                frame=replay.frame,
                case_id=case["case_id"],
                reference=case["reference"],
                instruction=None,
                decision={
                    "tool": "execute_primitive" if arguments is not None else "reset",
                    "arguments": arguments if arguments is not None else {"arm": arm},
                },
                status=replay.terminal_reason,
                matched=False,
                strict_matched=False,
                advanced=False,
                recorded_rows=0,
                physical_execution=False,
            )
        )
        return ToolResult(
            data={
                "schema": "awam-arm-reset/v2",
                "success": False,
                "arm": arm,
                "executed_action_steps": 0,
                "scene_reset": False,
                "target": "episode_start_joint_posture",
                "error": "requested arm return and post-return observations are unavailable in this recording; no transition performed",
            }
        )

    @tool
    def recover(self) -> ToolResult:
        """Never fabricate a current-Primitive-start return from expert playback."""
        replay = self.replay
        if replay.episode.get("benchmark") == "real_robot":
            return ToolResult(
                data={
                    "error": "Recover is unavailable; use Reset for posture repair",
                    "executed_action_steps": 0,
                }
            )
        case = replay.episode["cases"][replay.index]
        replay.terminal_reason = "RECOVER_OBSERVATION_UNAVAILABLE"
        replay.records.append(
            dict(
                index=replay.index,
                frame=replay.frame,
                case_id=case["case_id"],
                reference=case["reference"],
                instruction=None,
                decision={"tool": "recover", "arguments": {}},
                status=replay.terminal_reason,
                matched=False,
                strict_matched=False,
                advanced=False,
                recorded_rows=0,
                physical_execution=False,
            )
        )
        return ToolResult(
            data={
                "success": False,
                "executed_action_steps": 0,
                "scene_reset": False,
                "target": "current_primitive_initial_joint_posture",
                "error": "this recording has no verified return to the current complete Primitive first-chunk joint/gripper targets or corresponding observations; no transition performed",
            }
        )

    @tool
    def reset(self, arm: Literal["left", "right", "both"] = "both") -> ToolResult:
        """Return selected arms only with actual recorded posture evidence."""
        import numpy as np

        replay = self.replay
        if replay.episode.get("benchmark") == "real_robot":
            return ToolResult(data=replay.ignore_reset(arm))
        case = replay.episode["cases"][replay.index]
        if self._recorded_home_hold(arm=arm, rows=0):
            replay.records.append(
                dict(
                    index=replay.index,
                    frame=replay.frame,
                    case_id=case["case_id"],
                    reference=case["reference"],
                    instruction=None,
                    decision={"tool": "reset", "arguments": {"arm": arm}},
                    status="RESET_ALREADY_HOME",
                    matched=True,
                    strict_matched=False,
                    advanced=False,
                    recorded_rows=0,
                    physical_execution=False,
                )
            )
            return ToolResult(
                data={
                    "success": True,
                    "arm": arm,
                    "executed_action_steps": 0,
                    "target": "episode_start_joint_posture",
                    "already_home": True,
                    "scene_reset": False,
                }
            )
        q = self._recorded_joint_states()
        end = replay.frame + replay.dispatch_steps
        if q is not None and end < len(q) and _reset_reference(case["reference"], arm):
            selected = (
                list(range(14))
                if arm == "both"
                else list(range(0, 7) if arm == "left" else range(7, 14))
            )
            peer = [i for i in range(14) if i not in selected]
            target = q[0].copy()
            target[[6, 13]] = 1
            if np.allclose(q[end, selected], target[selected], atol=1e-5, rtol=0) and (
                not peer
                or np.allclose(
                    q[replay.frame : end + 1, peer],
                    q[replay.frame, peer],
                    atol=1e-5,
                    rtol=0,
                )
            ):
                result = replay.decide("reset", {"arm": arm})
                if replay.records[-1]["advanced"]:
                    replay.records[-1][
                        "reset_evidence"
                    ] = "source Reset interval; measured arm return endpoint and recorded open-gripper targets verified; peer targets preserved"
                    result.update(
                        success=True,
                        arm=arm,
                        executed_action_steps=replay.dispatch_steps,
                        target="episode_start_joint_posture",
                        scene_reset=False,
                    )
                return ToolResult(data=result)
        return self._reject_recorded_reset(arm)

    def _recorded_joint_states(self):
        """Read hash-bound measured arm joints and recorded gripper targets."""
        import h5py
        import numpy as np

        replay = self.replay
        if replay.episode.get("benchmark", "robodojo") != "robodojo":
            return None
        if not hasattr(self, "_source_home_states"):
            self._source_home_states = None
            source = Path(replay.episode.get("source", ""))
            expected = replay.episode.get("source_sha256")
            if source.is_file() and expected and file_sha256(source) == expected:
                keys = (
                    "left_arm_joint_states",
                    "left_ee_joint_states",
                    "right_arm_joint_states",
                    "right_ee_joint_states",
                )
                try:
                    with h5py.File(source, "r") as handle:
                        q = np.concatenate(
                            [handle["state/" + key][:] for key in keys], axis=1
                        )
                    if q.ndim == 2 and q.shape[1] == 14 and np.isfinite(q).all():
                        self._source_home_states = q
                except (KeyError, OSError, ValueError):
                    pass
        return self._source_home_states

    def _recorded_home_hold(self, arm="both", rows=None):
        import numpy as np

        replay = self.replay
        q = self._recorded_joint_states()
        end = replay.frame + (replay.dispatch_steps if rows is None else rows)
        if q is None or end >= len(q):
            return False
        target = q[0].copy()
        target[[6, 13]] = 1
        selected = (
            list(range(14))
            if arm == "both"
            else list(range(0, 7) if arm == "left" else range(7, 14))
        )
        return bool(
            np.allclose(
                q[replay.frame : end + 1, selected], target[selected], atol=1e-5, rtol=0
            )
        )

    @tool
    def observe(self) -> ToolResult:
        """Watch an external event only with verified recorded home-posture evidence."""
        if self.replay.episode.get("benchmark") == "real_robot":
            replay = self.replay
            case = replay.episode["cases"][replay.index]
            replay.records.append(
                dict(
                    index=replay.index,
                    frame=replay.frame,
                    case_id=case["case_id"],
                    decision={"tool": "observe", "arguments": {}},
                    reference=case["reference"],
                    instruction=None,
                    status="OBSERVE_UNSCORED",
                    matched=False,
                    strict_matched=False,
                    advanced=False,
                    recorded_rows=0,
                    physical_execution=False,
                    scoring_excluded=True,
                    home_evidence="UNVERIFIED; no controller execution or temporal advancement fabricated",
                )
            )
            return ToolResult(
                data={
                    "observed_steps": 0,
                    "executed_action_steps": 0,
                    "recorded_frame": replay.frame,
                    "physical_execution": False,
                    "observation_evidence": "current recorded Head only; no new temporal sample or controller home execution is available",
                    "replay_limitation": "This is unavailable recording evidence, not a controller failure. Do not compensate with Reset or infer failed home from the unchanged frame. Keep inspection pending with Observe until fresh evidence is available.",
                }
            )
        if self._recorded_home_hold():
            result = self.replay.decide("observe", {})
            if self.replay.records and self.replay.records[-1]["advanced"]:
                row = self.replay.records[-1]
                row["home_evidence"] = (
                    "hash-bound measured arm joints at home and recorded open-gripper targets throughout interval; not measured finger aperture"
                )
                result.update(
                    observation_posture="episode_start_joint_posture",
                    home_executed_action_steps=0,
                    observed_steps=row["recorded_rows"],
                )
            return ToolResult(data=result)
        case = self.replay.episode["cases"][self.replay.index]
        self.replay.records.append(
            dict(
                index=self.replay.index,
                frame=self.replay.frame,
                case_id=case["case_id"],
                decision={"tool": "observe", "arguments": {}},
                reference=case["reference"],
                instruction=None,
                status="OBSERVE_HOME_EVIDENCE_UNAVAILABLE",
                matched=False,
                strict_matched=False,
                advanced=False,
                recorded_rows=0,
                physical_execution=False,
            )
        )
        self.replay.terminal_reason = "OBSERVE_HOME_EVIDENCE_UNAVAILABLE"
        return ToolResult(
            data={
                "error": "Observe requires both arms home with open grippers; this recording has no verified controller home transition or already-home observation interval. No transition or observation advancement performed.",
                "observed_steps": 0,
                "executed_action_steps": 0,
                "physical_execution": False,
            }
        )

    def _recorded_observe_samples(self, start, end):
        """Sample only the accepted interval of the hash-verified native source.

        Both boundaries must reproduce the frozen RGB pixels. The frozen images
        determine channel order; neither task labels nor future frames are read.
        Unsupported/missing sources keep the existing frozen observation path.
        """
        import io
        import cv2
        import h5py
        import numpy as np
        from PIL import Image

        if self._recorded_joint_states() is None:
            return None
        replay = self.replay
        try:
            boundaries = [
                np.asarray(
                    Image.open(
                        replay.frozen
                        / replay.episode["observations"][frame]["images"]["head"]
                    ).convert("RGB")
                )
                for frame in (start, end)
            ]
            with h5py.File(replay.episode["source"], "r") as handle:
                stream = handle["vision/cam_head/colors"]

                def decode(frame):
                    value = np.asarray(stream[frame])
                    if (
                        value.ndim == 3
                        and value.shape[-1] == 3
                        and value.dtype == np.uint8
                    ):
                        return value
                    raw = value.tobytes().rstrip(b"\0")
                    decoded = cv2.imdecode(
                        np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                    if decoded is None:
                        raise ValueError("native Head decode failed")
                    return decoded

                decoded = [decode(frame) for frame in (start, end)]
                flip = next(
                    (
                        flip
                        for flip in (False, True)
                        if all(
                            np.array_equal(
                                image[..., ::-1] if flip else image, expected
                            )
                            for image, expected in zip(decoded, boundaries)
                        )
                    ),
                    None,
                )
                if flip is None:
                    return None
                frames = sorted(set([start, *range(start + 7, end, 7), end]))
                samples = []
                for frame in frames:
                    rgb = decode(frame)
                    if flip:
                        rgb = rgb[..., ::-1]
                    encoded = io.BytesIO()
                    Image.fromarray(rgb).save(encoded, format="PNG")
                    samples.append({"step": frame, "png": encoded.getvalue()})
            return samples
        except (KeyError, OSError, ValueError, IndexError, cv2.error):
            return None

    def get_env_state(self, *, command, result, elapsed_s):
        is_observe = command.get("action") == "observe" or (
            command.get("action") == "execute_primitive"
            and all(
                isinstance(command.get(side), dict)
                and command[side].get("primitive") == "Observe"
                for side in ("left", "right")
            )
        )
        dense = None
        if is_observe and self.replay.records and self.replay.records[-1]["advanced"]:
            dense = self._recorded_observe_samples(
                self.replay.records[-1]["frame"], self.replay.frame
            )
            if dense:
                self._head_samples = dense
        observed = super().get_env_state(
            command=command, result=result, elapsed_s=elapsed_s
        )
        if (
            is_observe
            and self.replay.episode.get("benchmark") == "real_robot"
            and self.replay.records
            and self.replay.records[-1]["status"] == "OBSERVE_UNSCORED"
        ):
            observed.images = observed.images[:1]
            observed.data.update(
                artifacts=[],
                image_order="Head only; same recorded frame, no temporal advancement",
                observation_frames=[self.replay.frame],
                image_samples=[
                    dict(image_index=1, camera="Head", recorded_frame=self.replay.frame)
                ],
                observation_sampling="same_frame_recorded_head",
                executed_action_steps=0,
            )
            return observed
        if is_observe and self.replay.records and self.replay.records[-1]["advanced"]:
            end = self.replay.frame
            if dense:
                frames = [sample["step"] for sample in dense]
                images = [sample["png"] for sample in dense]
            else:
                frames = sorted(
                    f
                    for f in self.replay.episode["observations"]
                    if self.replay.records[-1]["frame"] < f <= end
                    and (f - self.replay.records[-1]["frame"]) % 28 == 0
                )
                images = []
                for frame in frames:
                    sample = self.replay.episode["observations"][frame]
                    images.append(
                        (self.replay.frozen / sample["images"]["head"]).read_bytes()
                    )
            data = dict(observed.data)
            data["agent_call_index"] = data.pop("step", None)
            data["recorded_frame"] = end
            data["artifacts"] = []
            data["observation_frames"] = frames
            data["observation_sampling"] = (
                "verified_native_7_row_head" if dense else "frozen_head_only"
            )
            data["image_order"] = "Head only, in frame order"
            data["image_samples"] = [
                {"image_index": i + 1, "camera": "Head", "recorded_frame": frame}
                for i, frame in enumerate(frames)
            ]
            observed = ToolResult(data=data, images=images)
        return observed

    @tool
    def execute_primitive(
        self,
        reason: str,
        left: PrimitiveLaneCall | ControllerLaneCall | None = None,
        right: PrimitiveLaneCall | ControllerLaneCall | None = None,
        dual_arm: PrimitiveLaneCall | None = None,
    ) -> ToolResult:
        """Request exactly one 28-row recorded Primitive prefix with optional left/right lanes. Inspect the automatically returned fresh Head/Left Wrist/Right Wrist images before choosing another action. No WAM/robot execution or physical completion verification occurs."""
        arguments = {
            side: lane.model_dump(exclude_none=True)
            for side, lane in (("left", left), ("right", right), ("dual_arm", dual_arm))
            if lane
        }
        from awam.planner.primitives import controller_command

        try:
            command = controller_command(left, right, dual_arm)
        except ValueError as exc:
            return ToolResult(data={"error": str(exc), "executed_rows": 0})
        if command == "Recover":
            return self.recover()
        if command == "Observe":
            return self.observe()
        if any(
            lane is not None and lane.primitive == "Reset" and lane.lift
            for lane in (left, right)
        ):
            return ToolResult(
                data={
                    "executed_rows": 0,
                    "error": "recordings cannot verify a counterfactual lifted Reset",
                }
            )
        left, right, resets = split_reset_lanes(left, right, dual_arm)
        if resets and left is None and right is None:
            return self.reset(arm="both" if len(resets) == 2 else resets[0])
        if (
            resets
            and self.replay.episode.get("benchmark") != "real_robot"
            and not self._recorded_home_hold(arm=resets[0])
        ):
            return self._reject_recorded_reset(resets[0], arguments)
        try:
            resolved = self._condition_registry.resolve(
                left=left, right=right, dual_arm=dual_arm
            )
        except ValueError:
            resolved = None
        if resolved is not None:
            blocked = self._operation_budget.before(
                resolved.condition_id, planned=resolved.planned
            )
            if blocked:
                return ToolResult(
                    data={
                        "executed_rows": 0,
                        "error": blocked["error"],
                        "operation_schedule_complete": True,
                    }
                )
        source_case = self.replay.episode["cases"][self.replay.index]
        result = self.replay.decide("execute_primitive", arguments)
        row = self.replay.records[-1]
        row["reason"] = reason
        if row["advanced"]:
            motion = self._tcp_trace.summarize(source_case.get("tcp_trajectory") or [])
            if motion:
                row["robot_motion_summary"] = motion
        if resolved is not None:
            row = self.replay.records[-1]
            budget = self._operation_budget.record(
                resolved.condition_id,
                planned=resolved.planned,
                rows=row["recorded_rows"],
                succeeded=row["advanced"],
            )
            if budget:
                row["operation_budget"] = budget["operation_budget"]
                result["operation_schedule_complete"] = budget["operation_budget"][
                    "reached"
                ]
        from awam.evaluation.recorded_actions import recorded_budget_conflict

        conflict = recorded_budget_conflict(self.replay.records)
        if conflict:
            row["recorded_budget_conflict"] = conflict
        return ToolResult(data=result)

    def execute_tool(self, name: str, input_dict: dict) -> ToolResult:
        if not self.planner_tool_available(name):
            return super().execute_tool(name, input_dict)
        if name == "execute_primitive":
            if self.replay.stopped():
                return ToolResult(
                    data={"error": "recorded episode stopped; no transition performed"}
                )
            if not Draft202012Validator(execute_primitive_input_schema()).is_valid(
                input_dict
            ):
                return ToolResult(data=self.replay.decide(name, input_dict))
        result = super().execute_tool(name, input_dict)
        if (
            name == "view_env_state"
            and not self.replay.stopped()
            and self.replay.is_observation_reference(
                self.replay.episode["cases"][self.replay.index]["reference"]
            )
        ):
            result = ToolResult(data=result.data, images=result.images[:1])
        if name == "read_text_file":
            path = Path(input_dict.get("path", ""))
            if not path.is_absolute():
                path = self.memory.root / path
            path = path.resolve()
            self.reads.append(
                {
                    "path": (
                        project_path(path)
                        if path.is_relative_to(Path.cwd())
                        else str(path)
                    ),
                    "error": result.data.get("error"),
                    "sha256": file_sha256(path) if path.is_file() else None,
                }
            )
        return result


def _audit_sdk_validation_rejections(replay, model):
    """Keep invalid intentions without preempting RPent's native tool retry.

    SDK-rejected arguments execute no Toolkit action. They must not consume a
    recorded transition or become an environment stop before the model receives
    the SDK's validation feedback. Preserve them separately from executed calls.
    """
    schema = execute_primitive_input_schema()
    rejected = getattr(replay, "validation_rejections", None)
    if rejected is None:
        rejected = replay.validation_rejections = []
    seen = {(row["request_index"], row["call_index"]) for row in rejected}
    for request_index, audit in enumerate(getattr(model, "context_audits", [])):
        for call_index, call in enumerate(audit.get("accepted_tool_calls", [])):
            if (request_index, call_index) in seen:
                continue
            if call.get("name") == "execute_primitive" and not Draft202012Validator(
                schema
            ).is_valid(call.get("arguments")):
                rejected.append(
                    dict(
                        request_index=request_index,
                        call_index=call_index,
                        frame=replay.frame,
                        decision=call,
                        executed_rows=0,
                        physical_execution=False,
                        status="MODEL_TOOL_SCHEMA_ERROR",
                    )
                )


def evaluate_recorded_episode(
    episode: dict,
    frozen: Path,
    memory: Path,
    output: Path,
    model: Any,
    *,
    max_requests: int = 100,
    timeout: float = 600,
    matching: str = "strict",
    semantic_judge=None,
    system_prompt: str | None = None,
    observation_judge=None,
) -> dict:
    if output.exists():
        raise FileExistsError(output)
    memory_manifest = json.loads((memory / "release_manifest.json").read_text())
    benchmark = episode.get("benchmark", "robodojo")
    capability_split = memory_manifest.get("task_family_memory", {}).get(
        "source_split", "all"
    )
    if benchmark == "real_robot":
        from awam.adapters.real import load_real_conditions

        steps = load_real_conditions(memory, episode["task"])
    else:
        steps = load_released_conditions(
            Path(json.loads((frozen / "manifest.json").read_text())["dataset"]),
            episode["task"],
            split=capability_split,
        )
    replay = RecordedEpisode(
        episode,
        frozen,
        PrimitiveConditionRegistry(steps),
        matching=matching,
        semantic_judge=semantic_judge,
    )

    def stopped():
        _audit_sdk_validation_rejections(replay, model)
        return replay.stopped()

    toolkit_holder = []

    def factory(**kwargs):
        toolkit = RecordedEpisodeToolkit(replay=replay, **kwargs)
        toolkit_holder.append(toolkit)
        return toolkit

    def persist(loop, model, root, summary):
        (output / "native_messages.json").write_bytes(
            ModelMessagesTypeAdapter.dump_json(
                loop.native_message_history or [], indent=2
            )
        )

    infrastructure_error = None
    planner_error = None
    try:
        evaluation = evaluate_episode(
            model=model,
            steps=steps,
            execute_primitive=lambda _: None,
            task_success=lambda: False,
            evaluation_stopped=stopped,
            output_dir=output,
            task_instruction=episode["task_instruction"],
            capture_state=replay.snapshot,
            max_turns=max_requests,
            timeout_seconds=timeout,
            task=episode["task"],
            benchmark=benchmark,
            layered_memory=LayeredPlannerMemory(memory, benchmark=benchmark),
            memory_enabled=True,
            seed=episode["episode"],
            task_config="continuous_recorded_development",
            checkpoint_identity="not_loaded_recorded_backend",
            toolkit_factory=factory,
            post_episode_memory=persist,
            system_prompt=system_prompt,
            execution_steps=replay.dispatch_steps,
            execution_frequency_hz=(
                json.loads((frozen / "manifest.json").read_text()).get("fps", 30)
                if benchmark == "real_robot"
                else None
            ),
        )
        planner_error = evaluation.error
        if (
            not replay.stopped()
            and evaluation.error
            and evaluation.error.startswith(
                ("ModelAPIError:", "ModelHTTPError:", "APIConnectionError:")
            )
        ):
            infrastructure_error = evaluation.error
    except Exception as exc:
        infrastructure_error = type(exc).__name__
    _audit_sdk_validation_rejections(replay, model)
    audits = getattr(model, "context_audits", [])
    last_truncated = bool(
        audits
        and audits[-1].get("provider_finish_reason") == "length"
        and not audits[-1].get("accepted_tool_calls")
    )
    reason = replay.terminal_reason or (
        "INFRASTRUCTURE_ERROR"
        if infrastructure_error
        else (
            "MODEL_OUTPUT_TOKEN_LIMIT"
            if planner_error
            and ("Model token limit" in planner_error or last_truncated)
            else "PLANNER_STOPPED_OR_BUDGET"
        )
    )
    if (
        reason == "PLANNER_STOPPED_OR_BUDGET"
        and replay.records
        and replay.records[-1]["status"] in {"OBSERVE_UNSCORED", "RESET_IGNORED"}
        and not infrastructure_error
    ):
        reason = (
            "OBSERVATION_ONLY_RECORDING_LIMIT"
            if replay.records[-1]["status"] == "OBSERVE_UNSCORED"
            else "RESET_ONLY_RECORDING_LIMIT"
        )
    if reason == "GT_GRID_MATCHED" and any(
        r["status"] == "SEMANTIC_MATCH" for r in replay.records
    ):
        reason = "SEMANTIC_GRID_MATCHED"
    result = {
        "schema": SCHEMA,
        "episode_id": episode["episode_id"],
        "task": episode["task"],
        "episode": episode["episode"],
        "status": reason,
        "planned": (
            sum(c["reference"].get("action") is not None for c in episode["cases"])
            if replay.free_observation
            else (
                sum(not _reset_reference(c["reference"]) for c in episode["cases"])
                if benchmark == "real_robot"
                else len(episode["cases"])
            )
        ),
        "matched_prefix": (
            sum(
                r["matched"]
                and r["decision"]["tool"] == "execute_primitive"
                and any(
                    isinstance(lane, dict) and lane.get("primitive") != "Reset"
                    for side, lane in r["decision"]["arguments"].items()
                    if side in {"left", "right", "dual_arm"}
                )
                for r in replay.records
            )
            if replay.free_observation
            else replay.index - len(replay.skipped_reset_windows)
        ),
        "matching_policy": matching,
        "boundary_window_limit": 2 if matching == "boundary" else 0,
        "strict_matched_prefix": replay.strict_prefix,
        "tolerant_matched_prefix": (
            sum(
                r["matched"]
                and r["decision"]["tool"] == "execute_primitive"
                and any(
                    isinstance(lane, dict) and lane.get("primitive") != "Reset"
                    for side, lane in r["decision"]["arguments"].items()
                    if side in {"left", "right", "dual_arm"}
                )
                for r in replay.records
            )
            if replay.free_observation
            else replay.index - len(replay.skipped_reset_windows)
        ),
        "tolerant_grid_matched": reason
        in {
            "GT_GRID_MATCHED",
            "BOUNDARY_GRID_MATCHED",
            "SEMANTIC_GRID_MATCHED",
            "RESET_EXCLUDED_GRID_MATCHED",
        },
        "boundary_tolerance_count": len(replay.used_boundaries),
        "observation_policy": episode.get("observation_policy", "aligned"),
        "first_operation_frame": replay.first_operation_frame,
        "operation_matched_prefix": sum(
            r["matched"]
            and r["decision"]["tool"] == "execute_primitive"
            and any(
                isinstance(lane, dict) and lane.get("primitive") != "Reset"
                for side, lane in r["decision"]["arguments"].items()
                if side in {"left", "right", "dual_arm"}
            )
            for r in replay.records
        ),
        "observation_timing": (
            "MISSED"
            if replay.skipped_manipulation_windows
            else (
                "EARLY"
                if reason == "OBSERVATION_INCOMPLETE"
                else (
                    "NOT_STARTED"
                    if replay.first_operation_frame is None
                    else "ON_AVAILABLE_GRID"
                )
            )
        ),
        "skipped_manipulation_windows": replay.skipped_manipulation_windows,
        "observation_call_count": sum(
            r["decision"]["tool"] == "observe" for r in replay.records
        ),
        "observation_match_count": sum(
            r["status"] == "OBSERVE_MATCH" for r in replay.records
        ),
        "observation_unscored_count": sum(
            r["status"] == "OBSERVE_UNSCORED" for r in replay.records
        ),
        "manipulation_match_count": sum(
            r["matched"]
            and r["decision"]["tool"] == "execute_primitive"
            and any(
                isinstance(lane, dict) and lane.get("primitive") != "Reset"
                for side, lane in r["decision"]["arguments"].items()
                if side in {"left", "right", "dual_arm"}
            )
            for r in replay.records
        ),
        "ignored_reset_count": sum(
            r["status"] == "RESET_IGNORED" for r in replay.records
        ),
        "skipped_reset_windows": replay.skipped_reset_windows,
        "semantic_match_count": sum(
            r["status"] == "SEMANTIC_MATCH" for r in replay.records
        ),
        "article_match_count": sum(
            r["status"] == "ARTICLE_MATCH" for r in replay.records
        ),
        "strict_match_count": sum(r["strict_matched"] for r in replay.records),
        "route_reproduced": reason == "GT_GRID_MATCHED"
        and not replay.used_boundaries
        and not any(r["status"] == "SEMANTIC_MATCH" for r in replay.records),
        "full_grid_reproduced": replay.index == len(episode["cases"])
        and replay.strict_prefix == len(episode["cases"]),
        "grid_exhausted": replay.index == len(episode["cases"]),
        "native_task_success": "NOT_EVALUATED",
        "dispatch_steps": replay.dispatch_steps,
        "observation_steps": replay.dispatch_steps,
        "recorded_rows": (replay.index - len(replay.skipped_reset_windows))
        * replay.dispatch_steps,
        "current_frame": replay.frame,
        "tail_rows": episode["tail_rows"],
        "split": episode["split"],
        "simulator_steps": 0,
        "physical_execution": False,
        "records": replay.records,
        "remaining_cases": [c["case_id"] for c in episode["cases"][replay.index :]],
        "unvisited_cases": [
            c["case_id"]
            for c in episode["cases"][
                replay.index
                + int(
                    bool(replay.records)
                    and not replay.records[-1]["advanced"]
                    and not replay.records[-1].get("scoring_excluded")
                    and reason != "RESET_OBSERVATION_UNAVAILABLE"
                ) :
            ]
        ],
        "first_stop_case": (
            episode["cases"][replay.index]["case_id"]
            if replay.index < len(episode["cases"])
            else None
        ),
        "infrastructure_error": infrastructure_error,
        "planner_error": planner_error,
        "memory_reads": toolkit_holder[0].reads if toolkit_holder else [],
        "validation_rejections": replay.validation_rejections,
        "schema_rejection_count": len(replay.validation_rejections),
        "output_truncation_count": sum(
            a.get("provider_finish_reason") == "length" for a in audits
        ),
        "memory_manifest_sha256": file_sha256(memory / "release_manifest.json"),
        "matching": (
            "exact/boundary/article then evaluator-private semantic equivalence; no prediction rewrite"
            if semantic_judge is not None
            else "canonical complete instruction, including active arms, object/reference and modifiers; no alias repair"
        ),
        "conversation": "one shared evaluate_episode/ApiAgentLoop; no injected expert history or restart",
        "transition_unit": f"manipulation{replay.dispatch_steps}; score GT at dispatch start",
    }
    if replay.sequence is not None:
        result.update(
            sequence_phase_count=len(replay.sequence.phases),
            sequence_phases_visited=replay.sequence.cursor + 1,
            sequence_reproduced=replay.sequence.complete,
            matching="complete Primitive order; repeat current or enter next; no timestamp tolerance window",
            transition_unit=f"{replay.dispatch_steps} recorded rows per accepted decision; sequence cursor independent of frame",
            remaining_sequence_phase_indices=list(
                range(replay.sequence.cursor + 1, len(replay.sequence.phases))
            ),
            sequence_scope="consecutive identical complete operations coalesced; call/event counts and physical success not evaluated",
        )
    if observation_judge is not None:
        result["observation_information"] = observation_judge(
            episode, frozen, replay.records, getattr(model, "context_audits", [])
        )
        _write(
            output / "observation_information.json", result["observation_information"]
        )
    _write(output / "provider_audit.json", getattr(model, "context_audits", []))
    _write(output / "prefix_result.json", result)
    return result


def _worker(payload):
    try:
        if file_sha256(Path(payload["config"])) != payload["config_sha256"]:
            raise ValueError("Planner config changed after run identity was frozen")
        if (
            file_sha256(Path(payload["memory"]) / "release_manifest.json")
            != payload["memory_sha256"]
        ):
            raise ValueError("Memory changed after run identity was frozen")
        config = ApiPlannerConfig.from_yaml(payload["config"])
        if payload.get("model"):
            config = replace(config, model=payload["model"])
        config.install_credentials()
        model = NativeAuditedApiModel.from_config(
            config, benchmark=payload["episode"].get("benchmark", "robodojo")
        )
        from awam.evaluation.model_audits import SemanticActionJudge

        judge = SemanticActionJudge(config) if payload.get("semantic") else None
        from awam.evaluation.model_audits import ObservationInformationJudge

        info_judge = (
            ObservationInformationJudge(config)
            if payload["episode"].get("observation_policy") == "free"
            and any(
                _observation_reference(c["reference"], payload["episode"]["task"])
                for c in payload["episode"]["cases"]
            )
            else None
        )
        return evaluate_recorded_episode(
            payload["episode"],
            Path(payload["frozen"]),
            Path(payload["memory"]),
            Path(payload["output"]),
            model,
            max_requests=payload["max_requests"],
            timeout=payload["timeout"],
            matching=payload.get("matching", "strict"),
            semantic_judge=judge,
            system_prompt=payload.get("system_prompt"),
            observation_judge=info_judge,
        )
    except Exception as exc:
        # Exception text may contain provider credentials.
        result = {
            "episode_id": payload["episode"]["episode_id"],
            "task": payload["episode"].get("task", payload["episode"]["episode_id"]),
            "status": "INFRASTRUCTURE_ERROR",
            "matched_prefix": 0,
            "planned": len(payload["episode"]["cases"]),
            "error_type": type(exc).__name__,
        }
        Path(payload["output"]).mkdir(parents=True, exist_ok=True)
        _write(Path(payload["output"]) / "prefix_result.json", result)
        return result


def run(
    frozen: Path,
    memory: Path,
    config: Path,
    output: Path,
    *,
    workers=4,
    max_requests=100,
    timeout=600,
    planner_model=None,
    matching="strict",
    semantic=False,
    system_prompt: str | None = None,
    observation_policy: str = "aligned",
    episode_panel: Path | None = None,
    live_review: bool = False,
    tasks: list[str] | None = None,
) -> dict:
    frozen, memory, config, output = map(
        lambda p: p.resolve(), (frozen, memory, config, output)
    )
    if workers < 1 or max_requests < 1 or timeout <= 0:
        raise ValueError("budgets must be positive")
    manifest, episodes = load_episodes(frozen)
    benchmark = manifest.get("benchmark", "robodojo")
    if benchmark == "real_robot" and (
        matching not in {"strict", "boundary"}
        or semantic
        or observation_policy != "aligned"
    ):
        raise ValueError(
            "real replay requires fixed, strict/boundary, aligned decisions without semantic fallback"
        )
    if tasks:
        missing = set(tasks) - {e["task"] for e in episodes}
        if missing:
            raise ValueError(f"tasks absent from frozen inputs: {sorted(missing)}")
        episodes = [e for e in episodes if e["task"] in set(tasks)]
    if manifest.get("schema") not in {INPUT_SCHEMA, REAL_INPUT_SCHEMA}:
        raise ValueError(
            "run-episode requires strict prefix inputs; old segment replay cannot run"
        )
    if matching not in {"strict", "boundary", "sequence"}:
        raise ValueError("unknown matching policy")
    if matching == "sequence" and (semantic or observation_policy != "aligned"):
        raise ValueError(
            "sequence matching uses deterministic complete-action order and aligned recording observations"
        )
    if observation_policy not in {"aligned", "free"}:
        raise ValueError("unknown observation policy")
    panel_identity = None
    if episode_panel is not None:
        panel = json.loads(episode_panel.read_text())
        from awam.evaluation.episode_panel import locked_episodes

        episodes = locked_episodes(episodes, panel, manifest["dataset_manifest_sha256"])
        panel_identity = {
            "path": project_path(episode_panel),
            "sha256": file_sha256(episode_panel),
        }
    for episode in episodes:
        episode["observation_policy"] = observation_policy
    boundary_source = (
        bind_reference_segments(frozen, episodes)
        if matching in {"boundary", "sequence"}
        else None
    )
    corpus = LayeredPlannerMemory(memory, benchmark=benchmark)
    corpus.verify_integrity()
    if (
        benchmark == "real_robot"
        and corpus.manifest["source_release_manifest_sha256"]
        != manifest["dataset_manifest_sha256"]
    ):
        raise ValueError("real replay dataset differs from the released Memory source")
    cfg = ApiPlannerConfig.from_yaml(config)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    identity = {
        "schema": SCHEMA,
        "episode_panel": panel_identity,
        "evaluation_label": "fixed_episode",
        "episode_selection": "fixed",
        "initial_episode_ids": [e["episode_id"] for e in episodes],
        "observation_policy": observation_policy,
        "semantic_equivalence_enabled": semantic,
        "article_equivalence_enabled": True,
        "matching_policy": matching,
        "boundary_window_limit": 2 if matching == "boundary" else 0,
        "boundary_reference_sha256": boundary_source,
        "mode": "first_mismatch_stop",
        "dispatch_steps": manifest["dispatch_steps"],
        "observation_steps": manifest["dispatch_steps"],
        "frozen": project_path(frozen),
        "cases_manifest_sha256": file_sha256(frozen / "manifest.json"),
        "memory": project_path(memory),
        "memory_manifest_sha256": file_sha256(memory / "release_manifest.json"),
        "planner_model": planner_model or cfg.model,
        "planner_config_sha256": file_sha256(config),
        "source_sha256": {
            p: file_sha256(Path(p))
            for p in (
                "awam/evaluation/offline_episode.py",
                "awam/evaluation/episode.py",
                "awam/evaluation/recorded_actions.py",
                "awam/execution/primitive_budget.py",
                "awam/execution/tcp_trace.py",
                "awam/planner/toolkit.py",
                "awam/planner/prompts.py",
                "awam/planner/protocol.py",
                "awam/planner/models/history.py",
                "awam/planner/models/api.py",
                "awam/evaluation/model_audits.py",
                "awam/evaluation/episode_panel.py",
            )
        },
        "episode_ids": [e["episode_id"] for e in episodes],
        "planned_cases": sum(len(e["cases"]) for e in episodes),
        "split_counts": manifest["split_counts"],
        "tail_policy": manifest["tail_policy"],
        "max_requests": max_requests,
        "timeout_seconds": timeout,
        "max_output_tokens": cfg.max_output_tokens,
        "workers": workers,
        "gt_visible_to_model": False,
        "expert_history_injected": False,
        "physical_execution": False,
        "system_prompt_override": system_prompt,
    }
    identity.update(
        benchmark=benchmark,
        article_equivalence_enabled=benchmark != "real_robot",
        wam_checkpoint="NOT_LOADED",
        wam_inference=False,
        public_action_contract=(
            "piper-real-place/v2" if benchmark == "real_robot" else "native"
        ),
        enable_thinking=cfg.enable_thinking,
        reasoning_effort=cfg.reasoning_effort if cfg.enable_thinking else "none",
        code_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    if matching == "sequence":
        identity.update(
            mode="first_sequence_mismatch_stop",
            sequence_time_tolerance="unbounded within available recording",
            sequence_policy="repeat current or enter immediate next task operation; no skip or reverse; reset is optional strategy with no task-order progress; event counts not scored",
        )
    if benchmark == "real_robot":
        identity["real_reset_matching"] = (
            "ignore model Reset mismatch; omit GT Reset-only windows with actual recorded snapshots, not physical execution; keep operation matching"
        )
        identity["real_observe_scoring"] = (
            "excluded; current recorded Head only, no home or temporal transition fabricated"
        )
        identity["source_sha256"]["deploy/AWAM/AWAM/offline/memory_builder.py"] = (
            file_sha256(Path("deploy/AWAM/AWAM/offline/memory_builder.py"))
        )
        identity["source_sha256"]["awam/adapters/real.py"] = file_sha256(
            Path("awam/adapters/real.py")
        )
        for name in ("awam/adapters/real.py", "awam/planner/primitives.py"):
            identity["source_sha256"][name] = file_sha256(Path(name))
    _write(output / "run_manifest.json", identity)
    results = []

    def progress():
        done = {r["episode_id"] for r in results}
        state = {
            **identity,
            "status": "RUNNING",
            "completed": len(results),
            "remaining": [
                e["episode_id"] for e in episodes if e["episode_id"] not in done
            ],
            "episodes": sorted(results, key=lambda r: r["episode_id"]),
        }
        _write(output / "progress.json", state)

    progress()
    if live_review:
        with (output / "review_watch.log").open("a") as review_log:
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "awam.cli.review_conversation",
                    "--offline-run",
                    str(output),
                    "--watch",
                    "--watch-parent-pid",
                    str(os.getpid()),
                ],
                stdout=review_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(
                _worker,
                {
                    "episode": episode,
                    "frozen": str(frozen),
                    "memory": str(memory),
                    "config": str(config),
                    "output": str(output / "episodes" / episode["episode_id"]),
                    "max_requests": max_requests,
                    "timeout": timeout,
                    "model": planner_model,
                    "config_sha256": identity["planner_config_sha256"],
                    "memory_sha256": identity["memory_manifest_sha256"],
                    "matching": matching,
                    "semantic": semantic,
                    "system_prompt": system_prompt,
                },
            )
            for episode in episodes
        ]
        for job in as_completed(jobs):
            result = job.result()
            results.append(result)
            progress()
            print(
                json.dumps(
                    {
                        k: result[k]
                        for k in ("episode_id", "status", "matched_prefix", "planned")
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    summary = {
        **identity,
        "status": (
            "COMPLETE"
            if all(
                r["status"] not in {"INFRASTRUCTURE_ERROR", "PLANNER_STOPPED_OR_BUDGET"}
                for r in results
            )
            else "INCOMPLETE"
        ),
        "episodes": sorted(results, key=lambda r: r["episode_id"]),
        "route_reproduced_count": sum(bool(r.get("route_reproduced")) for r in results),
        "sequence_reproduced_count": sum(
            bool(r.get("sequence_reproduced")) for r in results
        ),
        "sequence_phases_visited_total": sum(
            r.get("sequence_phases_visited", 0) for r in results
        ),
        "sequence_phases_total": sum(r.get("sequence_phase_count", 0) for r in results),
        "matched_prefix_total": sum(r["matched_prefix"] for r in results),
        "strict_matched_prefix_total": sum(
            r.get("strict_matched_prefix", 0) for r in results
        ),
        "tolerant_grid_matched_count": sum(
            bool(r.get("tolerant_grid_matched")) for r in results
        ),
        "boundary_tolerance_total": sum(
            r.get("boundary_tolerance_count", 0) for r in results
        ),
        "semantic_match_total": sum(r.get("semantic_match_count", 0) for r in results),
        "article_match_total": sum(r.get("article_match_count", 0) for r in results),
        "claim_boundary": "GT route reproduction only; unvisited points are not independently evaluated; no native task-success claim",
    }
    _write(output / "summary.json", summary)
    _write(
        output / "progress.json",
        {**summary, "completed": len(results), "remaining": []},
    )
    corpus.verify_integrity()
    return summary
