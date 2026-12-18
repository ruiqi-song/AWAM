---
id: task-family_robodojo_prior_tstore_tools_in_toolbox
scope: task-family
suite: robodojo
regime: prior
task_id: store_tools_in_toolbox
task_language: Place each tool into its matching position in the toolbox, then reset
  the robot arm.
confidence: probable
---

# Task family memory

## Task definition

Place each tool into its matching position in the toolbox, then reset the robot arm.

### Completion conditions

All four tools are placed in their matching slots, covered by the toolbox.

Task clarification: All annotated placements name a generic right slot; the official task requires matching slots and its full-score row mentions coverage by the toolbox. No separate covering operation is annotated.

## Task roles

Each tool has its matching toolbox slot. The common toolbox is not a generic interchangeable placement area; preserve tool identity and tool-to-slot geometry.

## Strategy

### Object order preference

Determine each actual tool's matching slot first. Handle tools individually while retaining seated tools and the remaining tool-slot pairs; the single example does not establish a universal tool order.

### Conditional route experience

Identify all four tools and match each shape to its correct toolbox slot. Acquire and place them individually with supported routes, preserving seated tools while handling the rest. Establish each tool-to-slot match from shape and current toolbox layout before choosing a published placement binding. Use a slot binding only when its named location matches that established destination. The released right-slot wording does not authorize renaming every matching slot as right or inventing other slot bindings. Retain unsupported slot-specific or cover-closing work as an explicit capability gap rather than inventing calls.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

Left arm alone supports Grasp "a tool on the table"; place_precise "the tool" (reference "into the right slot in the tool box").

Right arm alone supports Grasp "a tool on the table"; place_precise "the tool" (reference "into the right slot in the tool box").
