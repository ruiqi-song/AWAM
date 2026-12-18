---
id: task-family_robodojo_prior_talign_blocks
scope: task-family
suite: robodojo
regime: prior
task_id: align_blocks
task_language: Use the set square to push the three blocks into a straight, aligned
  row, then reset the robot arm.
confidence: probable
---

# Task family memory

## Task definition

Use the set square to push the three blocks into a straight, aligned row, then reset the robot arm.

### Completion conditions

The three cubes are in one straight aligned row, no cube has been lifted above the allowed height during the episode.

Task clarification: The method starts with shared Push; no tool-acquisition Primitive is listed.

## Task roles

The blocks are the items to align; the set square is their common pushing interface. The requested straight row and parallel orientation are relations to establish, not identities inferred from current overlap.

## Strategy

### Object order preference

Treat the three blocks as one alignment group; use the current common square interface to establish the required row.

### Conditional route experience

Use the set square as the common interface to push all three blocks into a straight, parallel row without lifting them. Apply the supported shared dual_arm Push rather than independently pushing two blocks. Keep the square aligned with the row while correcting remaining block offsets. No additional Grasp capability is listed.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

Both arms jointly support Push "the set square" (reference "to align the three blocks into a straight, aligned row"); these use one dual_arm entry.
