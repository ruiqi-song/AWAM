---
id: task-family_robodojo_prior_tsort_nesting_dolls_by_size
scope: task-family
suite: robodojo
regime: prior
task_id: sort_nesting_dolls_by_size
task_language: Arrange the five nesting dolls in a row from left to right, from smallest
  to largest.
confidence: probable
---

# Task family memory

## Task definition

Arrange the five nesting dolls in a row from left to right, from smallest to largest.

### Completion conditions

All five nesting dolls stand in a one horizontal straight row, are ordered from left to right from smallest to largest.

## Task roles

Each doll has an intrinsic size rank distinct from apparent perspective size and workspace position. Ordered destinations express the requested smallest-to-largest arrangement. Among five dolls, "middle-sized" and "third-smallest" name the same third-ranked instance; "a middle-sized nesting doll" continues that same item during placement.

## Strategy

### Object order preference

Prefer the smallest, second-smallest, middle-sized, second-largest and largest doll in that order, with their ranked row destinations established before acquisition.

### Conditional route experience

Compare the five actual dolls by intrinsic size, accounting for perspective, and retain their ranked row destinations. Acquisition uses the doll's current source position; the row destination selects delivery, not acquisition. For a smallest or second-smallest doll accessible on the right, use right Grasp → right Place in the middle of the table → left Grasp of that same doll → left place_precise at its ranked destination. A directly reachable left source can use left Grasp → left place_precise. Conversely, a second-largest doll acquired on the left can use its supported middle-table staging before right acquisition and delivery. Use the listed route for the middle doll and right delivery for the largest. Do not infer left acquisition merely because the doll belongs at the left end.

Keep each doll's identity through staging and release it upright in the horizontal row. Repair a displaced doll by its retained rank. Only new size evidence can correct a rank; moving or occluding a doll does not re-rank it or its neighbors.

### Arm coordination

Staging changes the handling hand, not doll rank or destination. Preserve the completed upright row.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**arrange objects:**

Left arm alone supports Grasp "the middle-sized nesting doll", "the second-largest nesting doll", "the second-smallest nesting doll", "the smallest nesting doll"; Place "the second-largest nesting doll" (reference "in the middle of the table"); place_precise "the smallest nesting doll" (reference "at the leftmost position of the sorting row"); place_precise "a middle-sized nesting doll" (reference "to the right of the second-smallest nesting doll"); place_precise "the second-smallest nesting doll" (reference "to the right of the smallest nesting doll").

Right arm alone supports Grasp "the largest nesting doll", "the middle-sized nesting doll", "the second-largest nesting doll", "the second-smallest nesting doll", "the smallest nesting doll"; Place "the second-smallest nesting doll", "the smallest nesting doll" (reference "in the middle of the table"); place_precise "the largest nesting doll" (reference "at the rightmost position of the sorting row"); place_precise "a middle-sized nesting doll" (reference "to the right of the second-smallest nesting doll"); place_precise "the second-largest nesting doll" (reference "to the right of the third-smallest nesting doll").
