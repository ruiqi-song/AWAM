---
id: task-family_robodojo_prior_tput_bottles_into_dustbin
scope: task-family
suite: robodojo
regime: prior
task_id: put_bottles_into_dustbin
task_language: Pick up the bottles and throw them into the dustbin, using handover
  when needed.
confidence: probable
---

# Task family memory

## Task definition

Pick up the bottles and throw them into the dustbin, using handover when needed.

### Completion conditions

Place and release all four distinct bottles inside the dustbin.

## Task roles

The bottles are distinct source items and the dustbin is the shared destination. A bottle at the rim or outside the bin remains unresolved; transfer does not create another bottle.

## Strategy

### Object order preference

Handle each of the four actual bottles through release into the bin before another bottle. Preserve deposited bottles and keep rim/off-bin items pending.

### Conditional route experience

For a reachable left-side bottle, use left Grasp → left Place into the dustbin. For a source requiring the right arm, use right Grasp → right-to-left Handover → left Place; no right-arm deposit is published. Choose the complete delivery route before acquiring a bottle.

Grasp establishes control; Place supplies lifting and transport into the bin. A bottle still standing on the table is not by itself evidence that Grasp failed, and a large bottle silhouette is not proof that it cannot be held. Use actual finger/object contact and motion evidence under Global Strategy to continue Grasp, advance provisionally to Place, or repair a visibly missing relation. Do not abandon a bottle solely because Grasp did not lift it. If Place reveals lost control, restore that bottle's acquisition relation. Account for all four bottles through actual release inside the bin; a rim contact, outside release or deferred acquisition remains pending.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. Keep each bottle controlled until released into the bin, preserving already deposited bottles.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / into the dustbin:**

Left arm alone supports Grasp "a bottle on the table"; Place "the bottle" (reference "into the dustbin").

Right arm alone supports Grasp "a bottle on the table".

Both arms jointly support Handover "the bottle" (giver_arm="right"; receiver_arm="left"); these use one dual_arm entry.
