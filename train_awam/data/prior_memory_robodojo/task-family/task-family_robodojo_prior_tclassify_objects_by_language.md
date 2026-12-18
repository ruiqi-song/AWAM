---
id: task-family_robodojo_prior_tclassify_objects_by_language
scope: task-family
suite: robodojo
regime: prior
task_id: classify_objects_by_language
task_language: Put category₁ objects into the left basket, category₂ objects into
  the middle basket, and category₃ objects into the right basket, then reset the robot
  arm.
confidence: probable
---

# Task family memory

## Task definition

Put category₁ objects into the left basket, category₂ objects into the middle basket, and category₃ objects into the right basket, then reset the robot arm.

### Completion conditions

Each instructed category is complete in its assigned basket, without extra categories; release the objects.

## Task roles

The current language assigns object categories to destination containers. Ground each category and destination from that instruction rather than copying the example allocation. Use CURRENT EPISODE CAPABILITIES for the actual category and basket call names, including supported staging; the colored-box entries below are prior examples.

## Strategy

### Object order preference

Use the current instruction to assign categories to the three baskets. Prefer completing one assigned category before the next in instruction order, preserving all unfinished members.

### Conditional route experience

Read the instruction and bind its first, second and third categories to the left, middle and right baskets. Collect every member into its assigned basket using supported direct or tabletop-transfer routes. Keep category identity through any arm change and retain staged items as unfinished. Do not copy example categories into a different instruction. For a new category member, use only available bindings and a physically applicable approach; do not manufacture an exact binding.

Retain every observed category member and its instructed basket through transfer or repair; an unseen member is not an established deposit. Instruction order is the handling preference unless the instruction explicitly requires chronology. If a different unfinished category is actually acquired, supported delivery to its own assigned basket may be used when safe and no required order is violated; otherwise stage or release it safely. Preserve deferred members and wrong-basket contamination separately from correct deposits.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

Left arm alone supports Grasp "a doll on the table", "a vegetable on the table", "a watch on the table"; Place "the watch" (reference "in the middle of the table"); Place "the vegetable" (reference "into the blue box in the middle"); Place "the doll" (reference "into the white box on the left").

Right arm alone supports Grasp "a doll on the table", "a vegetable on the table", "a watch on the table"; Place "the doll" (reference "in the middle of the table"); Place "the vegetable" (reference "into the blue box in the middle"); Place "the watch" (reference "into the red box on the right").
