---
id: task-family_robodojo_prior_tswap_blocks
scope: task-family
suite: robodojo
regime: prior
task_id: swap_blocks
task_language: Swap the two blocks using the empty mat, pressing the button after
  each move.
confidence: probable
---

# Task family memory

## Task definition

Swap the two blocks using the empty mat, pressing the button after each move.

### Completion conditions

The two target blocks are swapped using the empty mat, the button is pressed once after each of the three moves, the blocks finish on each other's original mats.

## Task roles

Each block keeps its original destination-pad assignment for the swap. The initially empty pad is temporary staging. The middle button confirms each placement and is a separate role from all pads.

## Strategy

### Task requirements

Record both blocks' original pads and the initially empty temporary pad. Preserve the three-stage route: first block to the empty pad, peer to the vacated final pad, then staged block to the peer's original pad. Complete one Press of the middle button after each correct placement, including the final move, before starting the next move.

### Object order preference

Resolve this episode's required source and destination sequence before selecting a handling arm. Complete each pending move and its button confirmation before advancing. No single left/middle/right destination sequence dominates the expert routes.

### Conditional route experience

Retain exactly two physical block identities: A is the first block selected for transfer, B is its peer. Preserve each original occupied pad and T, the initially empty pad. Judge each remaining move against those original roles, not by renaming current occupancy.

| Required relation | Next event |
| --- | --- |
| A placed and released at T | One confirmation Press, then B to A's original pad. |
| B placed and released at A's original pad | One confirmation Press, then that same A from T to B's original pad. |
| A placed and released at B's original pad, B at A's original pad | One final confirmation Press; no fourth transfer to T. |

For the initial left/right occupied, middle-empty arrangement, the supported right-first route is right Grasp right-pad block → right place_precise middle → Press; left Grasp left-pad block → left place_precise right → Press; acquire that same staged middle block and place_precise left → Press. The final middle-block acquisition/delivery supports either arm: prefer the demonstrated right continuation when access permits, with the supported left route available for changed access or repair. A free button hand does not determine the next acquisition hand. Other initial vacancies require their applicable complete published route.

Preserve block identity and already completed confirmations through repair. Restore only the actual failed placement and complete only that stage's still-pending confirmation. A changed position does not create a third block, restart move numbering, or turn T into an originally occupied pad. If a prior reason's stage number conflicts with the retained two-block original mapping, correct that number rather than introducing another move. A displaced block without applicable reacquisition remains an explicit limitation.

### Arm coordination

Prefer the right arm for the first required manipulation after its target is identified and within reach. Preserve the staged block, original pad assignments and each completed move confirmation through repair.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / on the left pad:**

Left arm alone supports Grasp "the block on the middle pad"; place_precise "the block" (reference "on the left pad").

Right arm alone supports Grasp "the block on the middle pad", "the block on the right pad"; place_precise "the block" (reference "on the left pad").

**place objects / on the middle pad:**

Left arm alone supports Grasp "the block on the left pad"; place_precise "the block" (reference "on the middle pad").

Right arm alone supports Grasp "the block on the right pad"; place_precise "the block" (reference "on the middle pad").

**place objects / on the right pad:**

Left arm alone supports Grasp "the block on the left pad", "the block on the middle pad"; place_precise "the block" (reference "on the right pad").

Right arm alone supports Grasp "the block on the middle pad"; place_precise "the block" (reference "on the right pad").

**press object:**

Left arm alone supports Press "the button".

Right arm alone supports Press "the button".
