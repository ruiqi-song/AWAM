---
id: task-family_robodojo_prior_tstack_blocks_by_language
scope: task-family
suite: robodojo
regime: prior
task_id: stack_blocks_by_language
task_language: Stack the three blocks on top of each other in the order of color₁,
  color₂, and color₃, then reset the robot arm.
confidence: probable
---

# Task family memory

## Task definition

Stack the three blocks on top of each other in the order of color₁, color₂, and color₃, then reset the robot arm.

### Completion conditions

Stack all three specified blocks in the instructed order, retaining the base on the table and releasing the pieces.

## Task roles

The current instruction assigns colored blocks to bottom-to-top support roles. The named color selects the acquisition instance; "the block" denotes that same currently handled block during placement. Support references identify the actual recipient block or stack, not an alternative name for the held block.

## Strategy

### Object order preference

The current instruction defines bottom, middle and top object roles. Complete the lower support before the next instructed layer, using the actually observed colors.

### Conditional route experience

Read the instruction’s three colors and bind each to its bottom, middle or top role. Establish the instructed base, add the middle block and then the top, preserving support and orientation at each layer. Use a published color name only for the observed block it actually identifies. Treat listed colors as exact object names available for those observed colors, rather than assigning their example bottom/middle/top roles to a different instruction. When an instructed block or support has no matching binding, retain its layer as pending and identify that specific capability gap rather than trying another color name.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

Left arm alone supports Grasp "the green block"; Place "the block" (reference "in the middle of the table").

Right arm alone supports Grasp "the deep blue block", "the light blue block"; place_precise "the block" (reference "onto the green block"); place_precise "the block" (reference "onto the stack in the middle of the table").
