---
id: task-family_robodojo_prior_tinsert_tubes
scope: task-family
suite: robodojo
regime: prior
task_id: insert_tubes
task_language: Insert the three tubes into the rack one by one.
confidence: probable
---

# Task family memory

## Task definition

Insert the three tubes into the rack one by one.

### Completion conditions

All three tubes must be upright, seated to the required depth in their holes and released.

## Task roles

Individual tubes are source items; rack holes are receiving locations. A tube lying across the rack is distinct from a tube seated in a hole, and one seated tube does not account for the remaining tubes.

## Strategy

### Task requirements

Place the three tubes into rack holes strictly in this order: middle, right, left. This user-specified execution order is distinct from the official insertion-success conditions. Keep the current tube and hole pending through repair. A mislaid tube remains associated with that hole; acquiring another source tube does not make the earlier insertion complete or assign the mislaid tube to a later hole. Mark it occupied only by an independently seated, released tube; a tube lying on the rack or newly held above it leaves that hole pending. Preserve this occupancy across callbacks and restore a failed insertion at that hole before proceeding to the next hole.

### Object order preference

Use the middle, right, then left rack hole. Keep the current tube associated with the pending hole through handling. Expert starts are nearly balanced between arms; hole order does not prescribe a fixed starting hand.

### Conditional route experience

Plan each tube acquisition from its source position and the required destination hole, using a supported single-arm Grasp/place_precise route. Use the exact references "into the rack hole in the middle", then "into the rack hole on the right", then "into the rack hole on the left". The final left-hole placement uses the supported left-arm route. Seat and release each tube while preserving earlier insertions. Reacquire a tube released leaning or across the rack and repair its pending hole relation. Use this task's place_precise capability for seating and release.

A later view may correct a mistaken seating judgment, but cite the new upright/depth/support evidence rather than replaying an earlier release as proof. Keep a tube leaning across the rack and its intended hole pending until that relation is restored.

### Arm coordination

Keep each tube controlled until seating and release are established, preserving earlier inserted tubes.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / into the rack:**

Left arm alone supports Grasp "a tube on the table"; place_precise "the tube" (reference "into the rack hole in the middle"); place_precise "the tube" (reference "into the rack hole on the left").

Right arm alone supports Grasp "a tube on the table"; place_precise "the tube" (reference "into the rack hole in the middle"); place_precise "the tube" (reference "into the rack hole on the right").
