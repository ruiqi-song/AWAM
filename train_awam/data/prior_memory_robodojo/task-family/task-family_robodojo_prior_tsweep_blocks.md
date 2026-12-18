---
id: task-family_robodojo_prior_tsweep_blocks
scope: task-family
suite: robodojo
regime: prior
task_id: sweep_blocks
task_language: Pick up the broom, hand it over to the right hand, then use the dustpan
  to sweep the blocks.
confidence: probable
---

# Task family memory

## Task definition

Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the blocks.

### Completion conditions

The dustpan is positioned left of the broom, stably placed upright on the table, all blocks are inside the dustpan.

## Task roles

The broom is the active tool, the dustpan is the receiving container and the blocks are the affected items. The pan-support and sweeping responsibilities belong to different objects; collecting one block does not account for the others.

## Strategy

### Object order preference

Establish broom control and its working hand first, then dustpan control, then sweep the remaining blocks while both tool responsibilities stay valid.

### Conditional route experience

Use left Grasp of the broom, then left-to-right Handover to establish its right-hand role. Acquire and Carry the dustpan with the left while right Hold preserves the broom. Present the pan’s low open front lip toward the collection path at the left of the blocks; distinguish that entrance from its handle and curved rear wall. Once the entrance is usable, pair left Hold with right Use_tool to sweep. Reposition the pan only for an identifiable receiving-geometry mismatch, not merely because the broom is still approaching. Keep sweeping remaining blocks across the lip, preserving pan support and counting blocks still outside as unfinished. Retain tool control through sweeping; once all blocks are inside, preserve the pan upright on its tabletop support before ending support responsibility under Global Strategy. The published routes reacquire the broom with the left arm. If the broom is lost while the left hand controls the dustpan, establish the pan's independent upright support and end that left-hand responsibility before assigning left Grasp to the broom. Rebuild the left-to-right broom transfer, then the pan's left-hand working role, using bindings applicable to the actual tool locations.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. The left hand supports the dustpan while the right controls the broom. Preserve both roles until all blocks are inside the independently supported upright pan.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**acquire objects:**

Left arm alone supports Grasp "the broom".

Independent left/right entries in one complete call support left Carry "the dustpan" (reference "to the left side of the blocks on the table") with right Hold "the broom" (reference "in position to receive the blocks"); left Grasp "the dustpan" with right Hold "the broom" (reference "in position to receive the blocks").

**handover:**

Both arms jointly support Handover "the broom" (giver_arm="left"; receiver_arm="right"); these use one dual_arm entry.

**use tool:**

Independent left/right entries in one complete call support left Hold "the dustpan" (reference "in position to receive the blocks") with right Use_tool "the broom" (reference "the blocks"; effect="sweep"; goal="into the dustpan").
