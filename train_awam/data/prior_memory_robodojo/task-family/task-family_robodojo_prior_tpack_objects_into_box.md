---
id: task-family_robodojo_prior_tpack_objects_into_box
scope: task-family
suite: robodojo
regime: prior
task_id: pack_objects_into_box
task_language: Place all the objects into the box with their front sides facing left.
confidence: probable
---

# Task family memory

## Task definition

Place all the objects into the box with their front sides facing left.

### Completion conditions

All four items, including staged items, must be released inside the aligned box with their front sides facing left.

## Task roles

All packing items remain individual responsibilities. The box is the final container; table-edge locations are temporary staging sites. Staging preserves object identity and does not count as packing.

## Strategy

### Object order preference

Prefer clearing actual obstructions and positioning an upright, aligned receiver before packing. Direct packing remains applicable when its receiving relations and loading access are already established. Keep all four items, including staged ones, pending until correctly contained and released; choose item order from current access and complete supported routes.

### Conditional route experience

Prefer preparing the receiver before packing: stage actual items obstructing box relocation or loading at a supported table edge, then Grasp the box and Place it upright and aligned in the middle working area. Keep every staged item pending for later packing. This is the preferred handling route, not an extra task-success requirement that every episode must contain a box move.

Judge the actual receiving setup separately from prior calls: box uprightness, required orientation and an unobstructed path into its opening. An open box alone does not prove those relations; conversely, an already suitable receiver need not be moved solely to satisfy a step count. Prefer relocation when the source arrangement or repeated near-rim misses leave usable delivery access unresolved. Retain a selected box-positioning operation until it has actually established its intended receiving pose; a failed Grasp does not perform that move.

For each pending item choose source acquisition and delivery together from actual access and a supported complete route. Release it inside the box with its front side facing left. Rim contact, an off-target release or a table-edge staging placement does not complete packing. Preserve contents and all four item identities while restoring a visibly displaced receiver or reacquiring an outside item; changing handling order does not settle deferred items.

### Arm coordination

Select arms for the actual operation and route rather than a fixed starting hand. Box acquisition and middle-table placement support either arm. The currently published table-edge staging route uses the right arm; final packing supports either arm. Keep the selected object controlled through placement and release.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / at the edge of the table:**

Right arm alone supports Grasp "a car", "a hammer", "a shoe", "a toothbrush"; Place "the car", "the hammer", "the shoe", "the toothbrush" (reference "at the edge of the table").

**place objects / in the middle of the table:**

Left arm alone supports Grasp "a box"; Place "the box" (reference "in the middle of the table").

Right arm alone supports Grasp "a box"; Place "the box" (reference "in the middle of the table").

**place objects / into the box:**

Left arm alone supports Grasp "a car", "a hammer", "a shoe", "a toothbrush"; place_precise "the car", "the hammer", "the shoe", "the toothbrush" (reference "into the box with its front side facing left").

Right arm alone supports Grasp "a car", "a hammer", "a shoe", "a toothbrush"; place_precise "the car", "the hammer", "the shoe", "the toothbrush" (reference "into the box with its front side facing left").
