---
id: task-family_robodojo_prior_tpour_liquid_into_cup
scope: task-family
suite: robodojo
regime: prior
task_id: pour_liquid_into_cup
task_language: Pour the liquid from the bottle into the cup.
confidence: probable
---

# Task family memory

## Task definition

Pour the liquid from the bottle into the cup.

### Completion conditions

The cup contains the required amount of liquid and the bottle is upright.

## Task roles

The bottle is the controlled source, the cup is the receiver and the liquid is the transferred content. The required received quantity and the bottle returned upright are distinct outcomes.

## Strategy

### Object order preference

Keep the source bottle and receiving cup fixed through the required transfer and bottle put-down; the received quantity and independent support are separate pending relations.

### Conditional route experience

Acquire the source bottle through a supported route, establish the pouring approach to the cup and Pour using the fixed schedule. Preserve receiver position and source control while transferring the requested amount. Then Place the bottle upright on the table while preserving control until its base provides independent support and the fingers release. Keep bottle control and the upright-placement goal through a stalled attempt; reassess receiving support and choose an applicable supported repair from the current state. Track the received amount separately from the attempt budget; do not extend an exhausted Pour merely because the liquid level is uncertain.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. Keep bottle control through pouring and upright placement; the bottle needs independent support before release.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**acquire objects:**

Left arm alone supports Grasp "the bottle".

Right arm alone supports Grasp "the bottle".

**pour contents:**

Left arm alone supports Place "the bottle" (reference "on the table"); Pour "the bottle" (reference "the cup").

Right arm alone supports Place "the bottle" (reference "on the table"); Pour "the bottle" (reference "the cup").
