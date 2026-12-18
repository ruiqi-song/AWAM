---
id: task-family_robodojo_prior_tpour_by_language
scope: task-family
suite: robodojo
regime: prior
task_id: pour_by_language
task_language: Pour the liquid from the first color₁ bottle into the first color₂
  bowl, from the second color₃ bottle into the second color₄ bowl, and from the third
  color₅ bottle into the third color₆ bowl. Then reset the robot arm.
confidence: probable
---

# Task family memory

## Task definition

Pour the liquid from the first color₁ bottle into the first color₂ bowl, from the second color₃ bottle into the second color₄ bowl, and from the third color₅ bottle into the third color₆ bowl. Then reset the robot arm.

### Completion conditions

All three specified liquids are poured into their corresponding bowls.

## Task roles

The current language supplies ordered source-bottle/receiver-bowl pairs. Map each requested color to its current spatial bottle or bowl name in the supported bindings; "the bottle" retains the current acquired bottle through Pour and Place. Keep each pairing through handling.

## Strategy

### Object order preference

Follow the current instruction's ordered bottle-bowl pairs. Finish the active pair and its bottle put-down before the next pair, retaining the actual source and receiver identities.

### Conditional route experience

Resolve the instruction’s three ordered source-bottle/receiver-bowl pairs before acting. For each pair, choose a supported acquisition and pouring approach, retain that bottle’s identity, Pour into its specified bowl and put the bottle upright before proceeding to the next pair. Preserve the completed source-to-receiver pairings through subsequent work. Do not copy example colors or pairings into another instruction, or infer a new arm/transfer binding beyond the available capabilities.

The current instruction establishes each bottle-to-bowl pairing before the capability lookup supplies its spatial call names. A completed Pour schedule ends that attempt; retain a visibly untransferred contents goal and a bottle not independently upright before advancing to the next instructed pair.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

Left arm alone supports Grasp "the bottle on the left"; Place "the bottle" (reference "on the table"); Pour "the bottle" (reference "the bowl in the middle").

Right arm alone supports Grasp "the bottle in the middle", "the bottle on the right"; Place "the bottle" (reference "on the table"); Pour "the bottle" (reference "the bowl on the left"); Pour "the bottle" (reference "the bowl on the right").
