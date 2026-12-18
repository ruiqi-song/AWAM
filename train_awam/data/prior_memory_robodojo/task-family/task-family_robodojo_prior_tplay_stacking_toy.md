---
id: task-family_robodojo_prior_tplay_stacking_toy
scope: task-family
suite: robodojo
regime: prior
task_id: play_stacking_toy
task_language: Place all stacking toy pieces onto the correct pegs.
confidence: probable
---

# Task family memory

## Task definition

Place all stacking toy pieces onto the correct pegs.

### Completion conditions

Complete all four actual shape-to-peg groups, with every member aligned, seated into the base and released.

## Task roles

Match each observed piece shape/type to its compatible peg in the current scene, then retain that assignment while handling every member. Color names identify callable pieces; peg names identify callable destinations. Their occurrence together in a capability is an available action, not evidence that this episode assigns that color to that peg.

## Strategy

### Object order preference

Identify the current shape groups, their initial members and matching pegs. Prefer completing the initial four-member group, then the three-member, two-member and one-member groups; finish the current group before changing groups. Bind colors from this scene.

### Conditional route experience

Before acquiring a piece, establish the initial physical shape groups, their members and each group's compatible peg from the actual scene. Use initial group size for the object-order preference; seated or hidden members do not change it. Identify the peg by shape compatibility, not proximity, available color/peg compositions or a trial placement. The selected work is one member of one group going to that group's peg.

Continue Grasp → place_precise → seating/release for that member before selecting the next member of the same group. Failed acquisition or seating changes the relation to repair, not the group's peg. Correct a mistaken count, color or peg only from specific new shape evidence, retaining the controlled piece and unaffected mappings. If another group is actually acquired, use a safe supported placement/staging route as appropriate without rewriting either group. Retain seated and unfinished members; do not cycle one group across pegs merely because previous placement failed.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. Preserve ring-to-peg identity and independently seated rings while handling the remaining pieces.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / onto the first peg:**

Left arm alone supports Grasp "a blue toy", "a purple toy", "a yellow toy", "an orange toy"; place_precise "the blue toy", "the orange toy", "the purple toy", "the yellow toy" (reference "onto the first peg").

Right arm alone supports Grasp "a blue toy", "a purple toy", "a yellow toy", "an orange toy"; place_precise "the blue toy", "the orange toy", "the purple toy", "the yellow toy" (reference "onto the first peg").

**place objects / onto the second peg:**

Left arm alone supports Grasp "a blue toy", "a purple toy", "a yellow toy", "an orange toy"; place_precise "the blue toy", "the orange toy", "the purple toy", "the yellow toy" (reference "onto the second peg").

Right arm alone supports Grasp "a blue toy", "a purple toy", "a yellow toy", "an orange toy"; place_precise "the blue toy", "the orange toy", "the purple toy", "the yellow toy" (reference "onto the second peg").

**place objects / onto the third peg:**

Left arm alone supports Grasp "a blue toy", "a purple toy", "a yellow toy", "an orange toy"; place_precise "the blue toy", "the orange toy", "the purple toy", "the yellow toy" (reference "onto the third peg").

Right arm alone supports Grasp "a blue toy", "a purple toy", "a yellow toy", "an orange toy"; place_precise "the blue toy", "the orange toy", "the purple toy", "the yellow toy" (reference "onto the third peg").

**place objects / onto the fourth peg:**

Left arm alone supports Grasp "a blue toy", "a purple toy", "an orange toy"; place_precise "the blue toy", "the orange toy", "the purple toy" (reference "onto the fourth peg").

Right arm alone supports Grasp "a blue toy", "a purple toy", "an orange toy"; place_precise "the blue toy", "the orange toy", "the purple toy" (reference "onto the fourth peg").
