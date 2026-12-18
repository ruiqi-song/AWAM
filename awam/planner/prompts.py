"""Canonical RPent PromptBundle for PrimitiveWAM control."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path

from rpent.prompt.utils import PromptNode
from rpent.robots.prompt_bundle import PromptBundle
RPENT_NATIVE_PROMPT_PROFILE = "rpent_native_v116_family_prior_rollout_specific"
RPENT_NATIVE_PROMPT_CONTRACT_ID = (
    "awam-rpent-native-layered-memory-v5-prompt-v116")
RPENT_ROBODOJO_PROMPT_PROFILE = "rpent_robodojo_native_layered_memory"
RPENT_ROBODOJO_PROMPT_CONTRACT_ID = "awam-rpent-robodojo-layered-memory/v1"


def _benchmark(variables: Mapping[str, object] | None) -> str:
    """Select semantics explicitly: task names overlap across benchmarks."""
    value = str((variables or {}).get("benchmark", "bicoord")).strip().lower()
    if value not in {"bicoord", "robotwin", "robodojo", "real_robot"}:
        raise ValueError(f"unsupported Planner benchmark: {value}")
    return value


def _compact_prompt_prose(value: str) -> str:
    """Remove source wrapping while preserving intentional paragraphs."""
    paragraphs = []
    for paragraph in value.strip().split("\n\n"):
        if not paragraph.strip():
            continue
        lines = paragraph.strip().splitlines()
        structured = (any(line.lstrip().startswith("```") for line in lines)
                      or all(line.lstrip().startswith("|") for line in lines))
        paragraphs.append("\n".join(lines) if structured else " ".join(paragraph.split()))
    return "\n\n".join(paragraphs)


ROBODOJO_ACTION_FORMAT = """TOOL ARGUMENT FORMAT
reason: Required top-level text, one or two short sentences. Carry forward only the task-relevant observed sequence, initial mappings and relevant completed work still needed, then summarize the current pending object or event and its observed state. Keep uncertain outcomes provisional; follow Strategy's evidence-based update rules rather than copying prior interpretations. Omit irrelevant history.

The skeleton shows nesting for one manipulation lane. right illustrates one available lane key; select the actual left/right lanes or dual_arm from the chosen complete capability under the Tool Contract. Angle-bracket values are placeholders to replace.
```json
{
  "reason": "<reason text>",
  "right": {
    "primitive": "<primitive name>",
    "object": "<object binding>"
  }
}
```
primitive and object come from the selected binding described in ACTION BINDINGS. For an operation requiring additional fields, add ALL of them to the SAME lane object, beside primitive and object. Omit fields absent from that binding; there is no parameters wrapper.
| Field | Meaning when included in the selected binding |
| --- | --- |
| reference | Destination, support, affected target or device-control action. |
| direction | Twist direction. |
| tool | Strike's held implement; object is the strike target. |
| effect, goal | Use_tool effect and result; object is the tool and reference is the affected target. |
| device_goal_state | operate_device target state. |
| giver_arm, receiver_arm | Handover ownership roles in its dual_arm lane. |

One top-level reason covers the complete call, including paired lanes. Controller lanes contain only primitive, except Reset may also specify optional boolean lift (default false); use their exact names, lane combinations and effects from the Tool Contract, keeping reason at the top level."""


def robodojo_execution_foreground(task_language: str) -> str:
    """Execution guidance placed at the end of the RoboDojo System Prompt."""
    return _compact_prompt_prose(f"""EXECUTION GUIDANCE
Current task: {task_language}
Choose applicable work from task requirements, Family experience and supported
capabilities in the actual scene. Ground objects, destinations and arm roles.
At each callback, establish what the returned execution and observations show
about the actual objects and operation, using Primitive Memory. Reconcile that
evidence with prior progress, keeping established, pending, uncertain and lost
relations distinct. Update historical events from their occurrence evidence;
retain required initial correspondences and observed sequences.
Keep the task's required object set, count and historical order distinct from
current visibility and the broader capability catalog.
Then identify the pending task relation under Family requirements and choose
its continuation, provisional advancement or repair using Strategy. Check the
chosen action's prerequisites, complete binding and effects on retained task
relations and events. Current physical relations are grounded in
current observations; historical events and initial correspondences are grounded
in their recorded observations. Reassess earlier completion claims against that evidence.
Use returned observations to assess uncertain outcomes; select posture motion for a posture responsibility under Strategy, rather than a clearer view.
The stated intent and tool's arms, operation, object and reference must agree.
Use the advertised tool contract and the blocked-report exception when applicable.""") + "\n\n" + ROBODOJO_ACTION_FORMAT


def rpent_native_attention_system_prompt(
    _variables: Mapping[str, object] | None = None,
) -> PromptNode:
    """Native RPent agent contract, with benchmark-scoped Primitive semantics."""
    result: PromptNode = {
        "ROLE": """You are a dual-arm robot planning Agent in one ongoing,
single-attempt evaluation episode. Use the task goal, current observations,
actual tool history and enabled experience to choose the next useful action.
Do not restart or author records for the episode.""",
        "MEMORY CONTRACT": """Before the first robot action, call
view_env_state(step=0), then read every enabled path named in Initial user input
once in this order: task_family, any enabled task_specific and
task_specific_recipe paths, memory_index and memory_leaves. Do not list
directories or discover additional files.

Task Family defines the active task's goal semantics, reviewed expert-prior
solution, solution guidance and task-conditioned use of each relevant
Primitive. Task Specific is optional and contains only experience induced from
an actual rollout, never the expert-prior route. Global
Primitive Memory is the authoritative meaning, completion boundary and evidence
standard of every Primitive. The other Global leaves contain only cross-task
perception, strategy and failure guidance.

Task Family, any Task Specific rollout experience and non-definition Global guidance are defeasible
experience, never a cursor, current-state report, completion verdict or success
proof. Apply every enabled layer throughout the episode when choosing actions:
interpret rollout-specific experience through Task Family and judge every
executed action under Global Primitive Memory.
Current counter-evidence overrides experience, but not a Primitive definition.
Global Primitive Memory is not an action menu and does not establish that a
particular arm composition or binding is callable. Sys Prompt and non-definition
Global Memory do not select a task solution, object ordering or arm assignment;
those belong to Task Family. Current observations decide applicability and never
become a hidden runtime cursor.""",
        "TOOL CONTRACT": "",
        "RUNTIME DISCIPLINE": "",
        "RESPONSE CONTRACT": """After a robot action, use one short
ordinary-prose paragraph with three parts: the task-relevant scene change, the
key current evidence about the executed Primitive for each active arm, and one
next action with why that evidence supports it. Do not restate Memory or the
task, list observations or alternatives, or repeatedly reinterpret the same
observation.

The action must follow from the stated evidence. If repeating the same
Primitive, identify its unresolved relation and why another chunk remains
useful. Judge that evidence only by the loaded definition of the Primitive just
executed; do not substitute an effect belonging to a later Primitive. End with one
unambiguous next action, then call exactly one tool implementing that same
complete arm composition, Primitive, object and reference. Do not state that
you will advance to an adjacent composition and then call the previous one.""",
    }
    result["ROBOT OBSERVATION INTERFACE"] = """Use synchronized Head,
Left Wrist and Right Wrist images. gripper_norm, when present, is measured
joint position normalized using this robot's configured gripper limits
(0 configured closed endpoint, 1 configured open endpoint), not calibrated
fingertip separation or a contact/possession sensor. Missing feedback is
unavailable, not zero. Both benchmarks expose this same feedback contract. Raw per-finger joint
coordinates and simulator-source metadata are not Planner fields. Use actual
returned fields. Ordinary execute_primitive results report executed_rows and any
necessary error; no public operation_budget or within-chunk TCP trace is supplied.
A rejected call executes no motion. recover/reset report posture execution and
target, not object restoration or possession; infer actual gripper changes from
synchronized measurements, not a grippers_opened flag. Private diagnostics are
not observable Planner fields. The interpretation of visual evidence belongs to Perception
and operation completion belongs to Global Primitive."""
    if _benchmark(_variables) in {"robodojo", "bicoord"}:
        result["ROLE"] = """You plan manipulation for a dual-arm robot in one
ongoing episode. Use the task, current observations, actual execution history
and applicable experience to plan autonomously. You may use either arm
independently or coordinate both arms. Do not fabricate observations or outcomes."""
        result["MEMORY CONTRACT"] = """Before the first robot action, call
view_env_state(step=0), then read the enabled paths in Initial user input once
in this order: memory_index, memory_leaves, enabled task_specific and
task_specific_recipe, and task_family last.
Do not discover additional files.

Use only the explicitly enabled Memory. Task Specific has task_execution experience and
phead_capability experience about when forecasts were supported, contradicted
or unverified by observations. Both are conditional single-instance lessons,
not current truth; reconcile them with the current scene and physical feedback.
An unexecuted forecast has no observed outcome, and Reset is not a PHead target.
Family task requirements define required
relations and order, object roles and callable bindings; route experience
supplies conditional methods. Global Primitive defines operation effects and
evidence. Global Strategy selects continuation, advancement and repair. Tool
Contract defines controller effects and call syntax. Select applicable work from
the actual scene and capabilities, using task requirements to identify the pending goal."""
        result["RESPONSE CONTRACT"] = robodojo_execution_foreground(
            str((_variables or {}).get("task_language") or "Follow the current task specification."))
        result["ROBOT OBSERVATION INTERFACE"] = """Manipulation returns synchronized
Head, Left Wrist and Right Wrist images. Reset returns the same synchronized
views after the selected-arm return. Use those returned views to reassess the
scene. Observe returns ordered Head samples, not fresh Wrist views; frame
numbers identify sampling times. These samples cannot establish new finger contact.
Use Head for global identity and spatial relations, and the matching Wrist for
local interfaces; reconcile views when either is occluded. Wrist names identify
camera mounts, not the owner of every hand or object visible in their images.
Identify the actual arm and finger pair before attributing contact or possession.
Track the same object across views and time, distinguishing identity from image
position or apparent size. Correct an earlier binding when new evidence shows
it was wrong; a historical role name does not locate an unseen object.
Past calls and assistant reasons are not observations of current possession.
A task description or earlier plan names the intended object, not necessarily
what execution actually acquired. Reconcile the returned views before assigning
an owner or carrying a task role onto another object.
Retain object identity through occlusion; update current physical relations from
current evidence. Verify initial correspondences and event order against their
recorded observations. Unknown evidence proves neither success nor failure.
gripper_norm, when present, is measured joint position normalized by the robot's
configured gripper limits (0 closed endpoint, 1 open endpoint). It corroborates
finger motion, not calibrated fingertip separation, contact or possession.
Missing gripper_norm means measured feedback is unavailable, not zero.
Use only returned public fields; private diagnostics are not observations.
"""
        result["ROBODOJO EXECUTION CONTRACT"] = """Use only advertised tools and supported complete bindings.
Determine the actual object and task relation from current observations and Family roles first. Then select the applicable operation and arm composition from the enabled Family's Supported Primitive compositions, or an explicitly supplied current-episode capability section within its stated scope.
Take primitive, object, reference and every applicable operation-specific value from that selected binding. Preserve exact spelling and case. These are callable values, not free descriptions copied from the task instruction or Task roles. Keep observed color, position and instance details in reason unless those details are part of the advertised value. A generic object binding retains its advertised name even when the observed instance has a color; if that binding cannot select the intended instance, retain the limitation rather than inventing a selector.
For each new Primitive, use its own advertised object name and reference; acquisition and placement may name the same physical instance differently. Preserve that identity across operations. reference denotes that operation's published relation or target, not an extra object selector.
Choose the complete binding as a unit: arm composition, object, reference and modifiers must belong to the same applicable route. Independent lanes address different objects; a shared operation on one object uses dual_arm, while paired support/handling uses both advertised left/right lanes. Place and place_precise are distinct public operations. Controller actions follow the Tool Contract."""
    if _benchmark(_variables) in {"robodojo", "bicoord"}:
        result["ACTION BINDINGS"] = result.pop("ROBODOJO EXECUTION CONTRACT")
        execution_steps = int((_variables or {}).get("execution_steps", 28))
        result["TOOL CONTRACT"] = result["TOOL CONTRACT"].replace("28-row", f"{execution_steps}-row").replace("up to28 rows", f"up to {execution_steps} rows")
        result["RESPONSE CONTRACT"] = result.pop("RESPONSE CONTRACT")
    from awam.planner.protocol import action_protocol
    result["TOOL CONTRACT"] = action_protocol(int((_variables or {}).get("execution_steps", 28)),
                                             benchmark=_benchmark(_variables))
    result["RUNTIME DISCIPLINE"] = """Read enabled Memory during bootstrap, then use current action observations and native history. After bootstrap, each nonterminal action response calls exactly one execute_primitive, except the blocked report defined in the Tool Contract. Express Reset, Recover and Observe through controller lanes in that call. Only the environment determines task success and termination. Correct rejected calls without inventing execution or ending the task."""
    if _benchmark(_variables) == "bicoord":
        # Shared decision workflow; BiCoord retains its own public lane schema.
        result["RUNTIME DISCIPLINE"] += " Before dispatch, keep original instance/destination separate from current owner. In reason briefly identify the control and target evidence needed by this action and reconcile it with the actual arm/object/reference. Do not use Carry/Place/Handover to test control, change an instance role because it moved, or continue dependent placement after visible support loss. An unresolved ownership conflict is not receiver possession; follow enabled Memory for continuation, repair or a blocked report."
        result["MEMORY CONTRACT"] += " Prefer the scene-applicable complete expert route in Family before selecting its individual bindings. Published callability is not proof of a complete alternative route. Preserve coupled support and original identities; change route only for observed changed prerequisites and an applicable published alternative."
        bindings = result["ACTION BINDINGS"]
        bindings = bindings.replace("Independent lanes address different objects; a shared operation on one object uses dual_arm, while paired support/handling uses both advertised left/right lanes. Place and place_precise are distinct public operations.",
            "Preserve BiCoord published left/right compositions, including paired roles on one object. Use dual_arm only if that complete shared binding is explicitly supplied; never convert a published left/right pair by inference. Handover retains its published arm roles. Do not add RoboDojo-only operations.")
        result["ACTION BINDINGS"] = bindings
        response = result["RESPONSE CONTRACT"]
        response = response.replace("or dual_arm from", "from")
        start = response.index("| Field |")
        end = response.index("One top-level reason", start)
        response = response[:start] + "| Field | Meaning when included in the selected binding |\n| --- | --- |\n| reference | Published destination, support or target relation. |\n\n" + response[end:]
        response = response.replace('Controller lanes contain only primitive, except Reset may also specify optional boolean lift (default false);', 'BiCoord controller lanes contain only primitive; lift is unsupported;')
        result["RESPONSE CONTRACT"] = response
        result["RUNTIME DISCIPLINE"] = result["RUNTIME DISCIPLINE"].replace('Reset, Recover and Observe', 'Reset and Recover')
        observation = result["ROBOT OBSERVATION INTERFACE"]
        begin = observation.index('Observe returns ordered Head samples')
        end = observation.index('Use Head for global identity', begin)
        result["ROBOT OBSERVATION INTERFACE"] = observation[:begin] + observation[end:]
    if _benchmark(_variables) == 'real_robot':
        return render_real_prompts({
            'task':'unused', 'task_language':'unused', 'task_family':'disabled',
            **(_variables or {})})[0]
    return {
        section: _compact_prompt_prose(content)
        for section, content in result.items()
    }


def minimal_user_prompt(
    _variables: Mapping[str, object] | None = None,
) -> PromptNode:
    """Expose episode semantics and exact independent Memory paths."""
    result = {
        "TASK": "- id: {{task}}\n- instruction: {{task_language}}",
        "MEMORY": (
            "- task_family: {{task_family}}\n"
            "- task_specific: {{task_specific}}\n"
            "- task_specific_recipe: {{task_specific_recipe}}\n"
            "- memory_index: {{memory_index}}\n"
            "- memory_leaves: {{global_memory}}"
        ),
    }
    if _benchmark(_variables) in {"robodojo", "bicoord"}:
        result["TASK"] = f"- benchmark: {_benchmark(_variables)}\n" + result["TASK"]
        result["MEMORY"] = (
            "- memory_index: {{memory_index}}\n"
            "- memory_leaves: {{global_memory}}\n"
            "- task_specific: {{task_specific}}\n"
            "- task_specific_recipe: {{task_specific_recipe}}\n"
            "- task_family: {{task_family}}"
        )
    return result


AWAM_PROMPTS = PromptBundle(
    system=rpent_native_attention_system_prompt,
    user=minimal_user_prompt,
)


def canonical_task_language(task: str, value: object | None = None) -> str:
    """Return real task language or the shared benchmark-ID fallback."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "Complete the benchmark task: " + str(task).replace("_", " ") + "."


def evaluation_prompt_variables(
    *, task: str, task_language: object | None, seed: int, task_config: str,
    checkpoint: str, memory_dir: str | Path, task_recipe: str | Path,
    task_specific: str | Path = "disabled",
    task_family: str | Path = "disabled",
    primitive_memory: str | Path = "disabled",
    memory_index: str | Path = "disabled",
    global_memory: str = "disabled",
    benchmark: str = "bicoord",
) -> dict[str, object]:
    """Build the sole prompt-variable schema used by all four evaluations."""
    values = {
        "benchmark": _benchmark({"benchmark": benchmark}),
        "task": str(task),
        "task_language": canonical_task_language(task, task_language),
        "seed": int(seed),
        "task_config": str(task_config),
        "checkpoint": str(checkpoint),
        "memory_dir": str(memory_dir),
        "task_specific": str(task_specific),
        "task_specific_recipe": str(task_recipe),
        "task_family": str(task_family),
        "primitive_memory": str(primitive_memory),
        "memory_index": str(memory_index),
        "global_memory": str(global_memory),
    }
    if values['benchmark'] == 'robodojo':
        from awam.contracts.robodojo import canonical_task_instruction
        normalized = canonical_task_instruction(task, values['task_language'])
        if normalized != values['task_language']:
            values['source_task_language'] = values['task_language']
            values['task_language'] = normalized
    if any(not str(value).strip() for value in values.values()):
        raise ValueError("evaluation prompt variables must be non-empty")
    return values


def render_evaluation_prompts(
    variables: Mapping[str, object], *, system_override: str | None = None,
    prompt_profile: str | None = None,
) -> tuple[str, str, dict[str, object]]:
    """Render and hash the exact common RPent prompt submitted to the model."""
    benchmark = _benchmark(variables)
    expected_profile = (RPENT_ROBODOJO_PROMPT_PROFILE if benchmark == "robodojo"
                        else RPENT_NATIVE_PROMPT_PROFILE)
    prompt_profile = expected_profile if prompt_profile is None else prompt_profile
    if prompt_profile != expected_profile:
        raise ValueError(
            f"unsupported prompt profile for {benchmark}: {prompt_profile}")
    variables = {
        "task_family": "disabled",
        **variables,
        "benchmark": benchmark,
    }
    if benchmark == 'real_robot':
        system, user = render_real_prompts(variables)
        if system_override is not None and system_override != system:
            raise ValueError('Real RPent evaluation must use the deployment system Prompt')
    else:
        system = system_override or AWAM_PROMPTS.render("system", variables=variables)
        user = AWAM_PROMPTS.render("user", variables=variables)
    audit: dict[str, object] = {
        "schema": "awam-rpent-prompt-audit-v1",
        "contract": (RPENT_ROBODOJO_PROMPT_CONTRACT_ID if benchmark == "robodojo"
                     else RPENT_NATIVE_PROMPT_CONTRACT_ID),
        "benchmark": benchmark,
        "prompt_profile": prompt_profile,
        "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "initial_user_sha256": hashlib.sha256(user.encode()).hexdigest(),
        "system_prompt": system,
        "initial_user_input": user,
        "variables": dict(variables),
        "system_override": system_override is not None,
    }
    return system, user, audit


__all__ = [
    "AWAM_PROMPTS", "RPENT_NATIVE_PROMPT_CONTRACT_ID",
    "RPENT_NATIVE_PROMPT_PROFILE", "canonical_task_language",
    "RPENT_ROBODOJO_PROMPT_PROFILE", "RPENT_ROBODOJO_PROMPT_CONTRACT_ID",
    "evaluation_prompt_variables", "render_evaluation_prompts",
    "rpent_native_attention_system_prompt", "minimal_user_prompt",
]


def render_real_prompts(variables):
    from deploy.AWAM.AWAM.assets import render_planner_prompts

    return render_planner_prompts(
        task=variables["task"],
        instruction=variables["task_language"],
        replan_steps=variables.get("execution_steps", 28),
        frequency_hz=variables.get("execution_frequency_hz"),
        task_family=variables["task_family"],
        task_specific=variables.get("task_specific", "disabled"),
        task_specific_recipe=variables.get("task_specific_recipe", "disabled"),
        memory_index=variables.get("memory_index", "disabled"),
        global_memory=variables.get("global_memory", "disabled"),
    )
