---
id: task-family_robodojo_prior_tdlc
scope: task-family
suite: robodojo
regime: prior
task_id: dlc
task_language: Arrange the letters to spell "RoboDojo" in a row.
confidence: probable
---

# Task family memory

## Task definition

Arrange the letters to spell "RoboDojo" in a row.

### Completion conditions

Arrange the letters to spell "RoboDojo" in a row.

## Task roles

The target row spells RoboDojo: R, O, B, O, D, O, J, O. Repeated O letters are distinct instances. Each established letter anchors the next relation to its right; initial scattered positions are source locations. Numerical scoring is unavailable.

## Strategy

### Object order preference

Process the required R, O1, B, O2, D, O3, J, O4 row in that order. Each O is a different physical instance; the predecessor letter anchors the next destination.

### Conditional route experience

The complete target is eight letters: R, O1, B, O2, D, O3, J, O4. O1 through O4 denote distinct physical O instances, not callable aliases. Establish all eight relations in order: R at the leftmost anchor; O1 right of R; B right of O1; O2 right of B; D right of O2; O3 right of D; J right of O3; O4 right of J. In particular O2 is the required predecessor of D. For each unfinished relation, acquire that letter and place it through its published object/reference binding. A scattered letter is not already part of the row. Preserve established letters and object identity through occlusion; an uncertain current operation follows Global Strategy while preserving the letter identity.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. Preserve all aligned letters and the remaining letter identities.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**arrange objects:**

Left arm alone supports Grasp "a letter O", "the letter B", "the letter R"; place_precise "the letter R" (reference "on the leftmost side"); place_precise "the letter O" (reference "to the right of the letter B"); place_precise "the letter B" (reference "to the right of the letter O next to the letter R"); place_precise "the letter O" (reference "to the right of the letter R").

Right arm alone supports Grasp "a letter O", "the letter D", "the letter J"; place_precise "the letter O" (reference "to the right of the letter D"); place_precise "the letter O" (reference "to the right of the letter J"); place_precise "the letter D" (reference "to the right of the letter O next to the letter B"); place_precise "the letter J" (reference "to the right of the letter O next to the letter D").
