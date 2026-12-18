---
id: task-family_robodojo_prior_tinsert_key
scope: task-family
suite: robodojo
regime: prior
task_id: insert_key
task_language: Pick up the key, hand it over to the other hand, insert it into the
  keyhole, then turn it.
confidence: probable
---

# Task family memory

## Task definition

Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.

### Completion conditions

The key is inserted deep enough into the slot, aligned closely in x/y, kept upright, and successfully turned after insertion.

## Task roles

The key is the controlled item; the key hole is the insertion reference and subsequent turning axis. Acquisition and receiving arms are temporary ownership roles for the same key.

## Strategy

### Object order preference

Keep the same key as the pending item through acquisition, any transfer, insertion and turning at the current key hole.

### Conditional route experience

Choose the acquisition-to-insertion route from both key and hole positions. For reachable key-left/hole-right geometry, use left acquisition, left-to-right transfer, then right Insert and Twist; use the supported mirrored route for mirrored geometry. Preserve the key and ownership through transfer, assessing the receiver’s insertion pose before proceeding. Insert supplies its own approach; do not invent Carry. Once the key is seated upright and aligned, Twist with the supported direction and fixed schedule. Insertion alone does not finish turning.

### Arm coordination

Prefer the right arm for the first required manipulation after its target is identified and within reach. The receiver controls the same key through insertion and turning; closing or presenting the key does not complete the turn.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**acquire objects:**

Left arm alone supports Grasp "the key on the table".

Right arm alone supports Grasp "the key on the table".

**handover:**

Both arms jointly support Handover "the key" (giver_arm="left"; receiver_arm="right"); Handover "the key" (giver_arm="right"; receiver_arm="left"); these use one dual_arm entry.

**use tool:**

Left arm alone supports Insert "the key" (reference "the key hole"); Twist "the key" (reference "the key hole"; direction="clockwise").

Right arm alone supports Insert "the key" (reference "the key hole"); Twist "the key" (reference "the key hole"; direction="clockwise").
