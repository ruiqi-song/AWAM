---
id: task-family_robodojo_prior_tplay_Xylophone
scope: task-family
suite: robodojo
regime: prior
task_id: play_Xylophone
task_language: Pick up the mallet and strike all xylophone keys from left to right.
confidence: probable
---

# Task family memory

## Task definition

Pick up the mallet and strike all xylophone keys from left to right.

### Completion conditions

The mallet tip hits all xylophone keys from left to right, and after each hit the mallet is lifted by at least 0.025 m.

## Task roles

The mallet is the held tool and the xylophone keys are strike targets. Key order refers to their spatial sequence; transferring the mallet changes ownership without changing the required strike sequence.

## Strategy

### Object order preference

Follow keys one through eight. Complete the first four strikes with the left-held mallet, transfer the mallet, then complete keys five through eight with the right-held mallet. Key targets are object bindings, not reference fields.

### Conditional route experience

Acquire/control the mallet using the supported route. Strike the first four keys left to right with the left arm, lifting between hits. Transfer the same mallet left-to-right with Handover, then strike keys five through eight with the right arm. Keep each key as the struck target and the mallet as tool; transfer preparation belongs to Handover, preserving the completed strike record. Select the pending Handover for tool presentation and transfer; a new Strike belongs only to an unresolved required key event. In reason retain the keys with established strike-and-return events and the current unresolved key separately from dispatched calls. Establish the current key's hit and return before advancing the ordered target. Transfer preserves the event record; an attempted Strike does not supply a missing hit.

### Arm coordination

The left hand controls the mallet for the first four strikes; Handover establishes right-hand ownership for keys five through eight.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**handover:**

Both arms jointly support Handover "the mallet" (giver_arm="left"; receiver_arm="right"); these use one dual_arm entry.

**use tool:**

Left arm alone supports Grasp "the mallet"; Strike "the first xylophone key", "the fourth xylophone key", "the second xylophone key", "the third xylophone key" (tool="the mallet").

Right arm alone supports Strike "the eighth xylophone key", "the fifth xylophone key", "the seventh xylophone key", "the sixth xylophone key" (tool="the mallet").
