"""Validate runtime with explicit workflow subcommands."""
from __future__ import annotations

import argparse
import hashlib
import json
import asyncio
import time
import ast
import importlib.util
import platform
import subprocess
import sys
import h5py
import numpy as np
import torch
from pathlib import Path
from jsonschema import Draft202012Validator
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition
from awam.contracts.common import file_sha256
from awam.planner.models.api import ApiPlannerConfig, NativeAuditedApiModel
from awam.planner.toolkit import execute_primitive_input_schema
from typing import Any
from awam.execution.codec import ZScoreNormalizer
from awam.execution.robodojo_codec import (
    NATIVE_KEYS,
    native_to_wam,
    rpent_to_wam_action,
    wam_to_native_action,
    wam_to_rpent_action,
)
from awam.cli import dispatch


# verifier
def audit_rows(rows):
    previous, findings = {}, []
    for index, row in enumerate(rows, 1):
        current = {}
        lanes = (row.get("completion_evidence") or {}).get("lanes") or {}
        for side, action in (row.get("resolved_primitive") or {}).items():
            if not action:
                continue
            goal = (action.get("primitive"), action.get("object"), action.get("reference"))
            result = lanes.get(side) or {}
            count = result.get("stable_action_count")
            evidence = result.get("evidence") or {}
            raw = (evidence.get("retained_grasp") if goal[0] in {"Grasp", "Hold"} else
                   evidence.get("released") and evidence.get("supported") and
                   all(distance <= evidence.get("placement_tolerance_m", 0)
                       for distance in evidence.get("target_distance_m", [float("inf")])))
            old_goal, old_count = previous.get(side, (None, 0))
            if result.get("verified") and isinstance(count, int) and raw:
                expected = old_count + 1 if goal == old_goal else 1
                if count != expected:
                    findings.append({"audit_line": index, "lane": side,
                        "goal": goal, "old_count": count, "consecutive_count": expected,
                        "kind": "PEER_CHANGE_RESET" if goal == old_goal else "STALE_AFTER_INTERRUPTION"})
                current[side] = (goal, expected)
            else:
                current[side] = (goal, 0)
        previous = current
    return findings


def _verifier_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    runs = []
    for path in sorted(args.source.glob("*/*/episode*/loop/states/execution_audits.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        runs.append({"source": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "chunks": len(rows), "counter_findings": audit_rows(rows)})
    if not runs:
        raise ValueError("no executed evidence")
    payload = {"schema": "awam-primitive-verifier-audit-v1", "runs": runs,
        "boundary": "counter consistency under recorded predicate flags, not relabeled physical truth",
        "release_and_support_recomputation": "UNAVAILABLE_WITHOUT_RAW_CONTACT_SNAPSHOTS",
        "historical_labels_modified": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"runs": len(runs), "counter_findings": sum(len(x['counter_findings']) for x in runs)}))


# planner
READ_SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}},
               "required": ["path"], "additionalProperties": False}


def check_response(response, tools: list[ToolDefinition], expected: dict | None,
                   required_text: str | None = None) -> list[str]:
    """HTTP success alone does not establish valid JSON or argument semantics."""
    calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
    if expected is None:
        text = "".join(getattr(part, "content", "") for part in response.parts
                       if type(part).__name__ == "TextPart")
        if not text.strip() or calls:
            return ["expected non-empty text without tools"]
        return [] if required_text is None or required_text in text else ["required response text is missing"]
    if len(calls) != 1:
        return ["expected exactly one tool call"]
    call = calls[0]
    definitions = {tool.name: tool for tool in tools}
    if call.tool_name not in definitions:
        return ["unavailable tool"]
    try:
        args = json.loads(call.args) if isinstance(call.args, str) else call.args
    except (ValueError, TypeError):
        return ["invalid tool argument JSON"]
    errors = ["tool arguments violate schema"] if not Draft202012Validator(
        definitions[call.tool_name].parameters_json_schema).is_valid(args) else []
    if call.tool_name != expected["name"] or args != expected["arguments"]:
        errors.append("tool name or argument values differ from request")
    return errors


async def probe(model, *, repeat: int, timeout: float, images: list[Path], save) -> dict:
    rows = []
    read = ToolDefinition(name="read_text_file", parameters_json_schema=READ_SCHEMA)
    action = ToolDefinition(name="execute_primitive", parameters_json_schema=execute_primitive_input_schema())

    async def request(name, messages, tools, expected, required_text=None):
        started = time.monotonic()
        try:
            response = await asyncio.wait_for(model.request(messages, {"max_tokens": 2048,
                "parallel_tool_calls": False}, ModelRequestParameters(function_tools=tools)), timeout)
            issues = check_response(response, tools, expected, required_text)
            row = {"test": name, "status": "FAIL" if issues else "PASS", "issues": issues,
                   "audit": model.context_audits[-1]}
        except Exception as exc:
            response = None
            # Provider exception text can contain credentials; persist types/status only.
            row = {"test": name, "status": "ERROR", "error_type": type(exc).__name__,
                   "http_status": getattr(exc, "status_code", None)}
        row["seconds"] = round(time.monotonic() - started, 3)
        rows.append(row)
        save({"status": "RUNNING", "tests": rows})
        return response, row["status"] == "PASS"

    await request("text", [ModelRequest(parts=[UserPromptPart("Reply exactly API_READY.")])], [], None, "API_READY")
    for index in range(repeat):
        history = [ModelRequest(parts=[UserPromptPart("Call read_text_file with path MEMORY.md.")])]
        response, valid = await request(f"read_tool_{index}", history, [read],
            {"name": "read_text_file", "arguments": {"path": "MEMORY.md"}})
        if valid:
            call = next(part for part in response.parts if isinstance(part, ToolCallPart))
            history.extend([response, ModelRequest(parts=[ToolReturnPart(call.tool_name,
                "Diagnostic file content: API_READY. No filesystem read occurred.", tool_call_id=call.tool_call_id),
                UserPromptPart("Reply with the diagnostic file content. Do not call another tool.")])])
            await request(f"native_tool_history_{index}", history, [read], None, "API_READY")
        else:
            rows.append({"test": f"native_tool_history_{index}", "status": "NOT_RUN",
                         "reason": "preceding tool call failed validation"})
        expected = {"reason": "API format diagnostic; no robot action.",
                    "left": {"primitive": "Grasp", "object": "number 8",
                             "reference": None}}
        # A diagnostic must obey the same current schema it tests.
        Draft202012Validator(action.parameters_json_schema).validate(expected)
        await request(f"nested_tool_{index}", [ModelRequest(parts=[UserPromptPart(
            "This is an API format test, without a robot. Call execute_primitive with exactly this JSON: "
            + json.dumps(expected))])], [action], {"name": "execute_primitive", "arguments": expected})
    if images:
        content = ["Describe the visible objects briefly. Images are Head, Left Wrist, Right Wrist in that order."]
        content.extend(BinaryContent(data=path.read_bytes(), media_type="image/png") for path in images)
        await request("three_views", [ModelRequest(parts=[UserPromptPart(content)])], [], None)
    return {"status": "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL",
            "tests": rows, "passed": sum(row["status"] == "PASS" for row in rows),
            "total": len(rows), "physical_execution": False}


def _planner_cli(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner-config", type=Path, default=Path("train_awam/configs/planner/deepseek.example.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--images", nargs=3, type=Path, metavar=("HEAD", "LEFT_WRIST", "RIGHT_WRIST"))
    args = parser.parse_args(argv)
    outputs = Path(__file__).resolve().parents[2] / "outputs"
    if (outputs.is_symlink() or args.output.resolve() == outputs or
            not args.output.resolve().is_relative_to(outputs) or args.output.exists()):
        parser.error("output must be a new directory under real project-local outputs/")
    if args.repeat < 1 or args.timeout <= 0:
        parser.error("repeat and timeout must be positive")
    images = args.images or []
    for path in images:
        if not path.is_file():
            parser.error(f"missing image: {path}")
    cfg = ApiPlannerConfig.from_yaml(args.planner_config)
    cfg.install_credentials()
    model = NativeAuditedApiModel(cfg.model, base_url=cfg.base_url,
        enable_thinking=cfg.enable_thinking, reasoning_effort=cfg.reasoning_effort,
        legacy_max_tokens=cfg.legacy_max_tokens, request_retries=cfg.request_retries,
        request_interval_seconds=cfg.request_interval_seconds)
    args.output.mkdir(parents=True)
    identity = {"model": cfg.model, "config_sha256": file_sha256(args.planner_config),
                "repeat": args.repeat, "timeout_seconds": args.timeout, "max_output_tokens": 2048,
                "image_sha256": [file_sha256(path) for path in images]}

    def save(result):
        (args.output / "result.json").write_text(json.dumps({**identity, **result}, ensure_ascii=False, indent=2) + "\n")

    result = asyncio.run(probe(model, repeat=args.repeat, timeout=args.timeout, images=images, save=save))
    save(result)
    print(json.dumps({key: value for key, value in result.items() if key != "tests"}))
    return int(result["status"] != "PASS")


REPO = Path(__file__).absolute().parents[2]


def _path(path: str | Path) -> str:
    # Keep workspace aliases such as data/ instead of resolving their symlinks.
    return str(Path(path).absolute().relative_to(REPO))


def _file_identity(path: Path) -> dict[str, Any]:
    return {"path": _path(path), "sha256": file_sha256(path),
            "bytes": path.stat().st_size}


def _rpent_converter():
    """Run the vendored pure converter without importing optional simulators.

    Extracting just this function avoids replacing missing simulator packages
    with mocks. It validates the actual RPent vector mapping, not live execution.
    """
    path = REPO / "third_party/RPent/robots/robodojo/rlinf_env.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_policy_action")
    namespace = {"np": np, "Any": Any}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_policy_action"], _file_identity(path)


def validate_episode(source: Path, normalizer: ZScoreNormalizer,
                     rpent_converter) -> dict[str, Any]:
    """Check every valid transition; never mistake clipped values for roundtrips."""
    with h5py.File(source, "r") as handle:
        groups = {
            group: {key: np.asarray(handle[f"{group}/{key}s"][:]) for key in NATIVE_KEYS}
            for group in ("state", "action")
        }
        length = len(groups["state"][NATIVE_KEYS[0]])
        if length < 2 or any(len(part) != length for parts in groups.values()
                             for part in parts.values()):
            raise ValueError(f"invalid or mismatched episode lengths: {source}")
        frequency = float(handle["additional_info/frequency"][()])
        instruction = handle["instruction"][()]
        if isinstance(instruction, bytes):
            instruction = instruction.decode("utf-8")
        metadata_keys = sorted(handle.get("additional_info", {}).keys())
        attributes = sorted(handle.attrs.keys())

    if frequency != 25:
        raise ValueError(f"expected 25 Hz source, found {frequency}: {source}")
    canonical = {}
    for group, parts in groups.items():
        canonical[group] = np.stack([
            native_to_wam({key: part[index] for key, part in parts.items()})
            for index in range(length)
        ])
    action = canonical["action"][:-1]
    state = canonical["state"][:-1]
    if not np.array_equal(rpent_to_wam_action(wam_to_rpent_action(action)), action):
        raise AssertionError("RPent flat-vector roundtrip changed source commands")
    for index, row in enumerate(action):
        native = wam_to_native_action(row)
        through_rpent = rpent_converter(wam_to_rpent_action(row))
        for key in NATIVE_KEYS:
            expected = groups["action"][key][index]
            if not np.array_equal(native[key], expected):
                raise AssertionError(f"native codec changed {key} at row {index}")
            if not np.array_equal(through_rpent[key], expected):
                raise AssertionError(f"RPent codec changed {key} at row {index}")

    normalization = {}
    for group, values in (("action", action), ("state", state)):
        value = torch.from_numpy(values).float()
        stats = getattr(normalizer, group)
        mean = torch.as_tensor(stats["global_mean"], dtype=value.dtype)
        std = torch.as_tensor(stats["global_std"], dtype=value.dtype)
        raw_z = (value - mean) / (std + 1e-8)
        clipped = raw_z.abs() > 5.0
        normalized = (normalizer.normalize_action(value) if group == "action"
                      else normalizer.normalize_proprio(value))
        restored = normalizer._denormalize(normalized, stats)
        error = (restored - value).abs()
        max_error = float(error[~clipped].max()) if bool((~clipped).any()) else None
        if max_error is not None and max_error > 2e-6:
            raise AssertionError(f"{group} normalization roundtrip error {max_error}")
        normalization[group] = {
            "dtype": "float32", "valid_rows": len(values),
            "unclipped_max_abs_error": max_error,
            "clipped_elements": int(clipped.sum()),
            "clipped_elements_per_dimension": clipped.sum(0).tolist(),
            "elements": int(clipped.numel()),
        }
        if group == "action":
            # Check the entire deployment conversion on restored model-space
            # actions, comparing only dimensions unaffected by z-score clipping.
            decoded = np.stack([native_to_wam(rpent_converter(wam_to_rpent_action(row)))
                                for row in restored.numpy()])
            native_error = np.abs(decoded - value.numpy())[~clipped.numpy()]
            maximum = float(native_error.max()) if native_error.size else None
            if maximum is not None and maximum > 2e-6:
                raise AssertionError(f"normalized deployment roundtrip error {maximum}")
            normalization[group]["deployment_unclipped_max_abs_error"] = maximum

    alignment = float(np.max(np.abs(action - canonical["state"][1:])))
    return {
        **_file_identity(source), "status": "PASS", "rows": length,
        "validated_transition_rows": length - 1, "frequency_hz": frequency,
        "instruction": str(instruction),
        "source_action_to_native_exact": True, "rpent_converter_exact": True,
        "action_t_vs_state_t_plus_1_max_abs_error": alignment,
        "normalization": normalization,
        "source_additional_info_keys": metadata_keys, "source_attribute_keys": attributes,
        "exact_scene_provenance": "UNVERIFIED",
    }


def runtime_inventory(asset_root: Path) -> dict[str, Any]:
    modules = ("isaacsim", "isaaclab", "omni", "pxr")
    present = {name: importlib.util.find_spec(name) is not None for name in modules}
    missing = [name for name, available in present.items() if not available]
    assets = {}
    for name in ("Robots", "Object", "Material", "Eval_Layout"):
        root = asset_root / "Assets" / name
        files = sorted(path for path in root.rglob("*") if path.is_file()) if root.exists() else []
        sample = files[0] if files else None
        is_pointer = False
        if sample:
            with sample.open("rb") as stream:
                is_pointer = stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1")
        assets[name] = {"files": len(files), "sample_is_lfs_pointer": is_pointer,
                        "sample": _file_identity(sample) if sample else None}
    representative = [asset_root / "Assets/Robots/x5/robot_config.yml",
                      asset_root / "Assets/Robots/x5/X5A.urdf"]
    representative.extend(sorted((asset_root / "Assets/Eval_Layout").glob(
        "RoboDojo/arx_x5/*/stack_blocks_0.json")))
    blockers = [f"missing Python module: {name}" for name in missing]
    source = REPO / 'third_party/RoboDojo/src/eval_client/eval_env.py'
    if not source.is_file():
        blockers.append('missing project-local native EvalEnv source')
    if sys.version_info[:2] != (3, 11):
        blockers.append("RPent RoboDojo documented runtime requires Python 3.11")
    for name, entry in assets.items():
        if not entry["files"] or entry["sample_is_lfs_pointer"]:
            blockers.append(f"asset subtree missing or sampled LFS pointer: {name}")
    return {
        "python": sys.executable, "python_version": platform.python_version(),
        "module_available": present, "asset_root": _path(asset_root), "assets": assets,
        "representative_asset_identities": [_file_identity(path) for path in representative if path.is_file()],
        "runtime_blockers": blockers,
        "runtime_source_revision": None,
        "runtime_source_identity": _file_identity(source) if source.is_file() else None,
        "runtime_source_revision_status": "LOCAL_SOURCE" if source.is_file() else "MISSING",
        "live_replay_status": "NOT_RUN", "simulator_steps_executed": 0,
        "native_success": None,
        "exact_scene_replay_blocker": (
            "Raw episode has no verified mapping to Eval_Layout variant and reset seed; "
            "episode filename alone does not establish the scene identity."
        ),
    }


def _robodojo_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True,
                        help="Original HDF5 episode; repeat for multiple episodes")
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, default=Path("third_party/RoboDojo"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite validation evidence: {args.output}")
    normalizer = ZScoreNormalizer(args.normalization)
    converter, converter_identity = _rpent_converter()
    episodes = [validate_episode(path, normalizer, converter) for path in args.source]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    report = {
        "schema": "robodojo_task_runtime_encoding_validation/v1",
        "scope": "CPU source/action normalization and native-interface compatibility; no simulation",
        "repository_revision": revision,
        "validator": _file_identity(Path(__file__).absolute()),
        "codec": _file_identity(REPO / "awam/execution/robodojo_codec.py"),
        "normalization": _file_identity(args.normalization),
        "rpent_policy_converter": converter_identity,
        "rpent_upstream": (REPO / "third_party/RPent.UPSTREAM").read_text().strip(),
        "canonical_order": "left_arm_6,left_gripper,right_arm_6,right_gripper",
        "gripper_state_semantics": "previous normalized control command; not measured finger position",
        "codec_status": "PASS", "episodes": episodes,
        "runtime": runtime_inventory(args.asset_root),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": _path(args.output), "codec_status": "PASS",
                      "episodes": len(episodes), "live_replay_status": "NOT_RUN"}))


def main(argv=None):
    return dispatch(__doc__, {'verifier': _verifier_cli, 'planner': _planner_cli, 'robodojo': _robodojo_cli}, argv)


if __name__ == '__main__':
    raise SystemExit(main())
