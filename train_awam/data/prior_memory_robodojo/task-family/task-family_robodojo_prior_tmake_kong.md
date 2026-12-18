---
id: task-family_robodojo_prior_tmake_kong
scope: task-family
suite: robodojo
regime: prior
task_id: make_kong
task_language: Wait for the opponent to discard a tile, then declare a kong with the
  matching tiles.
confidence: probable
---

# Task family memory

## Task definition

Wait for the opponent to discard a tile, then declare a kong with the matching tiles.

### Completion conditions

The three matching Mahjong tiles are pushed down, the non-matching tiles remain upright on the table, the target tile is correctly grasped and placed at the required position, the gripper is open, and no invalid robot motion is detected.

## Task roles

The opponent discard provides the face to match. Three matching policy-row tiles must be identified separately from non-matching tiles. The extra stack tile is a separate acquisition target; its final rightmost placement is not a substitute for matching and tipping the policy tiles.

## Strategy

### Object order preference

After observing the discard, identify its three actual matching row tiles and prefer handling them in first, second, third spatial order. Complete their flat states before taking the extra stack tile.

### Conditional route experience

Observe while the opponent delivers its discard. Once the discard rests independently and is released, and the opponent finishes retreating into its waiting posture, identify the three actual matching row tiles by marking count, arrangement and color. Retain each identified tile's location and upright/flat state through tipping. Match the discard's actual suit and marking count, not just green backing or approximate face color. Do not substitute adjacent non-matching characters for the identified matching tiles.

Bind first, second and third to the three matching tiles in left-to-right spatial order before choosing Push. Prefer the left arm for a matched tile in the left workspace and the right arm for one in the right workspace; for a central tile use its actual unobstructed supported approach. A group spanning both workspaces may therefore use left, left, right; a group wholly on one side may stay with that side. The first/second/third binding retains that physical tile, not the arm's nearest row tile. Keep the current tile pending until its flat state is established or its failed approach is repaired, preserving non-matching tiles upright. Count completed tile states rather than Push calls. After all three are flat, left Grasp the extra stack tile, Handover left-to-right, then right place_precise on the rightmost side, leaving it upright and released. A displaced tile without an applicable acquisition binding remains a capability gap.

### Arm coordination

Default to the left arm for the first and second matched-tile Push, following the dominant expert route when those bound tiles are accessible. Choose the third arm from that tile's actual position and supported approach. A clearly right-side group or an obstructed left approach can use the applicable right route; an uncertain outcome or a failed chunk alone does not change the selected arm. Retain the same physical tile through retries; Push calls do not advance its ordinal. Keep policy arms passive during the opponent discard and preserve non-matching tiles upright.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / on the rightmost side:**

Left arm alone supports Grasp "a mahjong tile on the stack".

Right arm alone supports place_precise "the mahjong tile" (reference "on the rightmost side").

Both arms jointly support Handover "the mahjong tile" (giver_arm="left"; receiver_arm="right"); these use one dual_arm entry.

**push objects / over so they lie flat:**

Left arm alone supports Push "the first matched tile", "the second matched tile", "the third matched tile" (reference "over so it lies flat").

Right arm alone supports Push "the first matched tile", "the second matched tile", "the third matched tile" (reference "over so it lies flat").
