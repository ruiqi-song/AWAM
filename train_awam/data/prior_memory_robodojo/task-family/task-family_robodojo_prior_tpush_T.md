---
id: task-family_robodojo_prior_tpush_T
scope: task-family
suite: robodojo
regime: prior
task_id: push_T
task_language: Push the T-shaped block to align it precisely with the gray T-shaped
  pad.
confidence: probable
---

# Task family memory

## Task definition

Push the T-shaped block to align it precisely with the gray T-shaped pad.

### Completion conditions

The T-shaped block is within the target xy threshold, its orientation matches the target, the block is never lifted above the allowed height.

## Task roles

Each T-shaped object is the pushed item and its corresponding gray T-shaped pad specifies target position and orientation. The block pose and the pad pose remain distinct until aligned.

## Strategy

### Object order preference

Preserve each actual T-block-to-pad assignment. The pending work is its required position and orientation, not whichever callable push target is easiest.

### Conditional route experience

Bind each T object to its corresponding gray pad. Choose a supported pushing arm and contact direction from the current block-to-pad geometry, preserving that target pairing through arm changes. Use the supported precise-alignment Push for the full pad-alignment goal, including approach and position/orientation correction. The coarse closer-to-pad binding expresses only an intermediate displacement; it is an alternative partial goal, not a mandatory first stage before alignment. Preserve the no-lift constraint and correct both position and orientation. Do not substitute another Push as withdrawal or infer alignment merely from nearness.

### Arm coordination

Preserve the object-to-pad position and orientation while ending pushing contact; do not drag or lift the aligned block.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**push objects / to align it precisely with the gray T-shaped pad:**

Left arm alone supports Push "the T-shaped block" (reference "closer to the gray T-shaped pad"); Push "the T-shaped block" (reference "to align it precisely with the gray T-shaped pad").

Right arm alone supports Push "the T-shaped block" (reference "closer to the gray T-shaped pad"); Push "the T-shaped block" (reference "to align it precisely with the gray T-shaped pad").
