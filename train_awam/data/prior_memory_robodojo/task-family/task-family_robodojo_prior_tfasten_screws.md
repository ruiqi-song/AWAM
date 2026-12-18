---
id: task-family_robodojo_prior_tfasten_screws
scope: task-family
suite: robodojo
regime: prior
task_id: fasten_screws
task_language: Insert and tighten each screw into the nut of the same color.
confidence: probable
---

# Task family memory

## Task definition

Insert and tighten each screw into the nut of the same color.

### Completion conditions

All three nuts must be upright, aligned with their same-color screws, threaded to the required depth and released.

Task clarification: The overview describes screws entering nuts, but the scoring table and training annotations describe nuts being threaded onto bolts. Ground the actual manipulated part from the current observations and preserve the released Primitive target/axis roles.

## Task roles

Each nut is the manipulated item and its same-color screw is the matching fastening reference. A staging location is temporary; the screw and nut roles must not be reversed.

## Strategy

### Object order preference

Select an unfinished nut and its same-color screw using source access and screw-side delivery. Experts use left-arm tightening for the first pair and right-arm tightening for the final pair; apply this complete-route preference when the actual screw access fits. The middle pair can use either delivery arm. Acquisition can begin on either side and may need tabletop staging; no fixed color order or first acquisition hand is established.

### Conditional route experience

Keep one physical nut and its same-color screw paired through acquisition, seating, tightening and release. Identify the hollow nut separately from the protruding screw. Choose acquisition from nut access and delivery from screw access; color does not assign a fixed arm. For opposite-side geometry use source-side Grasp, Place at the table middle with release, screw-side Grasp of that same nut, then place_precise and Twist. Regrasping with the original source hand is not the cross-side transfer. Preserve deferred pairs as unfinished and already fastened pairs as completed.

| Observed relation of the pending pair | Applicable continuation |
| --- | --- |
| Nut is visibly uncontrolled or lost | Grasp that nut; Twist cannot acquire it. |
| Nut remains controlled but is not seated on its screw | Use the applicable staging/transfer or place_precise route; do not Twist while the nut is visibly separate. |
| Nut was released beside the screw or at a staging location | Re-establish control with the required handling arm before transport or seating. |
| Nut is engaged on its screw with control/support established | Execute the fixed Twist schedule while engagement remains valid. |
| Twist schedule ended but a required seating/release relation is visibly unmet | Repair that relation using the operation appropriate to actual control; do not repeat a completed Twist schedule as a test. |

Read each operation's own exact reference from Capabilities; seating and turning do not share an interchangeable reference string. During Twist, cyclic finger opening/regripping and a visible bore alone do not prove loss; a nut outside the hand and separate from its screw does require control/seating repair. Continue while operation_schedule_complete is false and engagement is retained; true ends the fixed Twist attempt but proves neither seating nor fastening. Retain the pair as unfinished when the nut is still held separately from its screw, even after all scheduled chunks. Repair that same pair's actual seating relation; do not record it as fastened from the schedule or an earlier reason alone. Uncertain evidence follows Global Strategy rather than inventing completion or switching unrelated pairs.

### Arm coordination

Keep the nut engaged through seating and turning, preserving completed nut-screw pairs while changing sides.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / onto the blue screw:**

Left arm alone supports Grasp "the blue nut"; Place "the blue nut" (reference "in the middle of the table"); place_precise "the blue nut" (reference "onto the blue screw").

Right arm alone supports Grasp "the blue nut"; Place "the blue nut" (reference "in the middle of the table"); place_precise "the blue nut" (reference "onto the blue screw").

**place objects / onto the pink screw:**

Left arm alone supports Grasp "the pink nut"; Place "the pink nut" (reference "in the middle of the table"); place_precise "the pink nut" (reference "onto the pink screw").

Right arm alone supports Grasp "the pink nut"; Place "the pink nut" (reference "in the middle of the table"); place_precise "the pink nut" (reference "onto the pink screw").

**place objects / onto the red screw:**

Left arm alone supports Grasp "the red nut"; Place "the red nut" (reference "in the middle of the table"); place_precise "the red nut" (reference "onto the red screw").

Right arm alone supports Grasp "the red nut"; Place "the red nut" (reference "in the middle of the table"); place_precise "the red nut" (reference "onto the red screw").

**place objects / onto the white screw:**

Left arm alone supports Grasp "the white nut"; Place "the white nut" (reference "in the middle of the table"); place_precise "the white nut" (reference "onto the white screw").

Right arm alone supports Grasp "the white nut"; Place "the white nut" (reference "in the middle of the table"); place_precise "the white nut" (reference "onto the white screw").

**place objects / onto the yellow screw:**

Left arm alone supports Grasp "the yellow nut"; Place "the yellow nut" (reference "in the middle of the table"); place_precise "the yellow nut" (reference "onto the yellow screw").

Right arm alone supports Grasp "the yellow nut"; Place "the yellow nut" (reference "in the middle of the table"); place_precise "the yellow nut" (reference "onto the yellow screw").

**twist objects:**

Left arm alone supports Twist "the blue nut" (reference "the blue screw"; direction="clockwise"); Twist "the pink nut" (reference "the pink screw"; direction="clockwise"); Twist "the red nut" (reference "the red screw"; direction="clockwise"); Twist "the white nut" (reference "the white screw"; direction="clockwise"); Twist "the yellow nut" (reference "the yellow screw"; direction="clockwise").

Right arm alone supports Twist "the blue nut" (reference "the blue screw"; direction="clockwise"); Twist "the pink nut" (reference "the pink screw"; direction="clockwise"); Twist "the red nut" (reference "the red screw"; direction="clockwise"); Twist "the white nut" (reference "the white screw"; direction="clockwise"); Twist "the yellow nut" (reference "the yellow screw"; direction="clockwise").
