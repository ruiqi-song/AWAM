---
id: task-family_robodojo_prior_tstack_blocks
scope: task-family
suite: robodojo
regime: prior
task_id: stack_blocks
task_language: Stack the three blocks with different textures.
confidence: probable
---

# Task family memory

## Task definition

Stack the three blocks with different textures.

### Completion conditions

Stack all three distinct blocks in a stable pile and release them.

## Task roles

Keep individual unplaced blocks distinct from the placed base/stack. Acquisition names can change with source-state roles, while the target instance and intended support relation remain continuous.

## Strategy

### Object order preference

Establish one base in the middle, then add a distinct second block and the remaining third block. Choose the next physical block from the current scene, preserving placed layers; source side determines its handling arm.

### Conditional route experience

Identify the three physical blocks and their current source positions. Acquire a block on the left side of the table with the left arm and a block on the right side with the right arm. For a central block, choose an unobstructed supported approach. Keep the acquiring arm for that block's placement onto the central base or stack. Establish the selected base with Place in the middle of the table; use place_precise for the second block on the first block and the remaining block on the stack. Preserve each block identity across the acquisition names and retain the same recipient stack. A layer is vertically supported by the block beneath it; three blocks arranged front-to-back on the tabletop, or overlapping along a Wrist viewing direction, do not form that stack. Keep a released block beside the base pending for that same layer, and repair a displaced lower support before adding another block.

### Arm coordination

Keep lower layers independently supported while adding the next block. Preserve the same controlling arm through that block's placement and release. After a block is stably supported and released, use Reset with lift=true for the returning arm: lift vertically before returning to avoid striking the placed block or stack. Do not return while still holding the block or providing required support.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**arrange objects:**

Left arm alone supports Grasp "a block", "another uncaught block", "the last uncaught block"; Place "the block" (reference "in the middle of the table"); place_precise "the block" (reference "on top of the first block in the middle of the table"); place_precise "the block" (reference "on top of the stack in the middle of the table").

Right arm alone supports Grasp "a block", "another uncaught block", "the last uncaught block"; Place "the block" (reference "in the middle of the table"); place_precise "the block" (reference "on top of the first block in the middle of the table"); place_precise "the block" (reference "on top of the stack in the middle of the table").
