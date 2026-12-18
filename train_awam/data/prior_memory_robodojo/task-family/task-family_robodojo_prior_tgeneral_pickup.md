---
id: task-family_robodojo_prior_tgeneral_pickup
scope: task-family
suite: robodojo
regime: prior
task_id: general_pickup
task_language: Pick up the target object by 10 cm.
confidence: probable
---

# Task family memory

## Task definition

Pick up the target object by 10 cm.

### Completion conditions

The target object is lifted at least 10 cm.

## Task roles

The current task specifies which object to pick up. Other visible objects are alternatives or distractors, not substitutes for an unresolved target. CURRENT EPISODE CAPABILITIES supplies the actual task-target bindings; the doll entries in this prior are templates, not an extra target.

## Strategy

### Object order preference

Select the object specified by the current task and retain that identity through acquisition and the required lift.

### Conditional route experience

Identify the requested target from the current task instruction and images. The episode capability binding substitutes that target for the video example while preserving the published arm, Grasp and Carry route. Establish control of that same target, then Carry it up in the air to achieve the required lift. Target binding is an estimated category transfer; assess actual response and retention from returned images.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

Right arm alone supports Carry "the doll" (reference "up in the air"); Grasp "the doll".
