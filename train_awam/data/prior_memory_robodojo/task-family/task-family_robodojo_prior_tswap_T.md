---
id: task-family_robodojo_prior_tswap_T
scope: task-family
suite: robodojo
regime: prior
task_id: swap_T
task_language: Pick up the two T-shaped blocks, swap their positions, and place them
  back with the correct orientations.
confidence: probable
---

# Task family memory

## Task definition

Pick up the two T-shaped blocks, swap their positions, and place them back with the correct orientations.

### Completion conditions

The two T-shaped blocks swap their original xy positions, their orientations match the swapped targets.

## Task roles

Each T block keeps its identity and original position/orientation. The peer original pose is its final destination; temporarily cleared space is not a new final goal. Holding and moving roles can differ between the two objects.

## Strategy

### Task requirements

Each block's destination is the other block's episode-start position and orientation. Retain those two original target poses through displacement, posture returns and replanning.

### Object order preference

Preserve both episode-start target poses. Prefer establishing red control, then blue control, red at blue's original pose, then blue at red's original pose, retaining the required peer support.

### Conditional route experience

Use left Grasp then Carry for red; left Hold accompanies right Grasp then Carry for blue. Next use left precise placement at blue's original pose with right Hold, then right precise placement at red's original pose. This route establishes left red control before the paired right acquisition. Adapt clearance and applicable repair while preserving those dependencies and original destinations. Grip the narrow stems. Clear an original footprint with Carry while maintaining the other object's actual control or support, then use precise placement into the saved peer target. Restore lost control before work that needs it, preserving any still-held block and the unfinished swap.

Retain each T's original position and orientation independently of current occupancy. Release near the peer's original position leaves any observed position or angle mismatch pending; repair that same T without redefining either original pose.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. Both hands may have continuing roles during the swap. Preserve each block control and both original target poses through staging.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**acquire objects:**

Left arm alone supports Carry "the red T-shaped block" (reference "clear of the original position"); Grasp "the red T-shaped block".

Independent left/right entries in one complete call support left Hold "the red T-shaped block" (reference "keep it clear off the table") with right Carry "the blue T-shaped block" (reference "clear of the original position"); left Hold "the red T-shaped block" (reference "keep it clear off the table") with right Grasp "the blue T-shaped block".

**place objects / in each other's original positions(exchanged):**

Right arm alone supports place_precise "the blue T-shaped block" (reference "in the red T-shaped block's original position").

Independent left/right entries in one complete call support left place_precise "the red T-shaped block" (reference "in the blue T-shaped block's original position") with right Hold "the blue T-shaped block" (reference "keep it clear off the table").
