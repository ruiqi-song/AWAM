---
id: task-family_robodojo_prior_tbuild_tower
scope: task-family
suite: robodojo
regime: prior
task_id: build_tower
task_language: Build a tower using the wooden blocks and wooden boards.
confidence: probable
---

# Task family memory

## Task definition

Build a stable multi-layer tower with the wooden blocks and boards.

### Completion conditions

Keep all eight pieces upright, each board centered on its supports and all layers stable; release the completed tower.

## Task roles

Pieces have support roles in the tower: lower supports, spanning boards and upper pieces. Distinguish the intended support structure from current loose-piece locations; placed supports remain prerequisites for later layers. "A white block" selects the current unfinished support; "the white block" retains that instance. Each board's "two white blocks" reference identifies its own completed support pair.

## Strategy

### Object order preference

Prefer the expert construction order: lower support pair, long board, upper support pair, short board, brown block, then green triangular prism. Identify each piece by its structural role; establish the supporting layer before selecting the next layer.

### Conditional route experience

Build in this dependency order: left lower white support, right lower white support, shared long board, left upper white support, right upper white support, shared short board, brown block, green triangular prism. Use the listed left/right support references and dual_arm board compositions; select final-piece acquisition arms from actual access.

For each stage distinguish controlled piece, placement attempt, and released supported relation. A board spanning a pair needs both ends resting on that pair; a board on the tabletop or between jaws is not the span. Upper white blocks must stand on the supported long board, not on the floor beside a failed board. If the piece is visibly uncontrolled, restore its acquisition; if controlled but misplaced, continue its placement. If a lower support or board is displaced, restore the earliest failed support before work depending on it. Independent visibility uncertainty follows Global Strategy, but an earlier reason or completed call cannot override visible failed support. Retain already valid relations while repairing the affected stage.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. Both hands control each shared board until it is independently supported. Preserve completed tower layers during later work.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**arrange objects:**

Left arm alone supports Grasp "a white block", "the brown block", "the green triangular prism"; Place "the white block" (reference "in the middle left of the table"); place_precise "the green triangular prism" (reference "on top of the brown block"); place_precise "the white block" (reference "on top of the long wooden board left of the middle"); place_precise "the brown block" (reference "on top of the short wooden board").

Right arm alone supports Grasp "a white block", "the brown block", "the green triangular prism"; Place "the white block" (reference "in the middle right of the table"); place_precise "the green triangular prism" (reference "on top of the brown block"); place_precise "the white block" (reference "on top of the long wooden board right of the middle"); place_precise "the brown block" (reference "on top of the short wooden board").

Both arms jointly support Grasp "the long wooden board"; Grasp "the short wooden board"; place_precise "the long wooden board" (reference "on top of the two white blocks"); place_precise "the short wooden board" (reference "on top of the two white blocks"); these use one dual_arm entry.
