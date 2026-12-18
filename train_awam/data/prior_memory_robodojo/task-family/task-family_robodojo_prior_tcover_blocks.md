---
id: task-family_robodojo_prior_tcover_blocks
scope: task-family
suite: robodojo
regime: prior
task_id: cover_blocks
task_language: 'Cover the blocks from left to right, remember their colors, then uncover
  them in the order: red, green, and blue.'
confidence: probable
---

# Task family memory

## Task definition

Cover the blocks from left to right, remember their colors, then uncover them in the order: red, green, and blue.

### Completion conditions

All three blocks are first covered from left to right, then uncovered in red, green, and blue order; cup orientation remains valid.

## Task roles

Cup object names identify the actual left, middle and right cup instances; they are not color names. Record the initial left/middle/right block colors from the scene, and track which physical cup currently covers each color. Moving a cup preserves its identity; an observed successful re-cover can change its cup-to-block relation without changing block colors or past events.

## Strategy

### Task requirements

Cover all three blocks from left to right, then uncover red, green and blue in that order. Preserve the observed initial color positions and actual event order. Exposure during Grasp already counts as uncovering.

### Object order preference

Cover spatially left to right, then follow the required red, green, blue exposure order. Bind each color to its observed initial position and current covering cup before selecting that cup.

### Conditional route experience

Cover left, middle, right using their corresponding physical cups; the supported covering arms are left for left/middle and right for right. Use place_precise reference "over the block above the cup". For each block retain whether its cup is actually over it with valid orientation: a cup beside the block, opening upward, or leaving the block exposed is unfinished covering even after release.

Begin removal only after all three current cup-to-block coverage relations are established; working on another covering cup does not settle an earlier failed one. Preserve the observed initial color positions and later cup moves. For removal, locate the cup currently covering the next required color: red, then green, then blue. Use the supported Grasp/Place arm for its actual position and Place reference "below the block". Colors determine which physical cup to select, not a new reference string. Lifting already exposes the block, so resolve identity before acquisition. Keep actual exposure order separately from current coverage; re-covering cannot erase an exposure event. A mismatched acquisition changes actual handling, not requested identity.

### Arm coordination

Keep the actual handling arm, physical cup identity and target block color aligned in each complete call.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**Covering — left to right:**

Left arm alone supports Grasp "the cup in the middle", "the cup on the left"; place_precise "the cup in the middle", "the cup on the left" (reference "over the block above the cup").

Right arm alone supports Grasp "the cup on the right"; place_precise "the cup on the right" (reference "over the block above the cup").

**place objects / away from the blocks:**

Left arm alone supports Grasp "the cup in the middle", "the cup on the left"; Place "the cup in the middle", "the cup on the left" (reference "below the block").

Right arm alone supports Grasp "the cup in the middle", "the cup on the right"; Place "the cup in the middle", "the cup on the right" (reference "below the block").
