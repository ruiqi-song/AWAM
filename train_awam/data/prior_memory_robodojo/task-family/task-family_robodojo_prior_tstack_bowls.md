---
id: task-family_robodojo_prior_tstack_bowls
scope: task-family
suite: robodojo
regime: prior
task_id: stack_bowls
task_language: Stack the three bowls together.
confidence: probable
---

# Task family memory

## Task definition

Stack the three bowls together.

### Completion conditions

All three bowls are stacked together, all bowls are upright, the bottom bowl is strictly and stably placed on the table.

Task clarification: The central-table bowl is the base in the training routes, not a mandatory coordinate in the official goal. This RoboDojo task has three bowls; the BiCoord task with the same name has four and belongs to a separate Memory corpus.

## Task roles

One bowl or existing bowl stack is the recipient/base. Other bowls are remaining source items. The table supports the bottom bowl; a recipient bowl is not interchangeable with its table coordinates.

## Strategy

### Object order preference

Use a stable actual recipient bowl or current stack, then handle the remaining source bowls one at a time. Preserve the same recipient and established lower support.

### Conditional route experience

Select each pending source bowl by its current position: left-side bowls use the left arm and right-side bowls use the right arm when the listed route applies. Keep that arm through placement; retain the actual recipient bowl/stack across changes of source arm. Identify the recipient bowl or current stack and all remaining bowls. Establish an upright base on the table when needed, then acquire each remaining bowl through a supported route and place it onto that same recipient/stack. Either arm has base and upper-placement routes; use the selected source-side route for the current bowl through release. Preserve the bottom support and already stacked bowls while adding the last one. For control inspect the rim at the finger interfaces; the interior filling a Wrist image is not retention.

### Arm coordination

Choose the handling arm from the pending source bowl and supported approach. Preserve the upright bottom bowl and completed stack while adding remaining bowls.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**arrange objects:**

Left arm alone supports Grasp "a bowl", "another uncaught bowl", "the last uncaught bowl"; Place "the bowl" (reference "in the middle of the table"); place_precise "the bowl" (reference "on top of the first bowl in the middle of the table"); place_precise "the bowl" (reference "on top of the stack in the middle of the table").

Right arm alone supports Grasp "a bowl", "another uncaught bowl", "the last uncaught bowl"; Place "the bowl" (reference "in the middle of the table"); place_precise "the bowl" (reference "on top of the first bowl in the middle of the table"); place_precise "the bowl" (reference "on top of the stack in the middle of the table").
