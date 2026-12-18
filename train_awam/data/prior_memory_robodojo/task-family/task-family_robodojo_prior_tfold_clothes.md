---
id: task-family_robodojo_prior_tfold_clothes
scope: task-family
suite: robodojo
regime: prior
task_id: fold_clothes
task_language: Fold the clothes neatly.
confidence: probable
---

# Task family memory

## Task definition

Fold the clothes neatly.

### Completion conditions

Fold sleeves inward near the opposite chest points; align the hems with the shoulder points and shoulder line.

## Task roles

The garment is one deformable object whose selected regions participate in the fold. Distinguish the current grasp regions from the desired folded arrangement; two hands acting on the garment do not imply two separate garments.

## Strategy

### Object order preference

Prefer left sleeve, right sleeve, then bottom edge. Their respective destination relations are over the right side, over the left side, and over the upper half.

### Conditional route experience

Fold both sleeves inward: use the left arm for the left sleeve toward the right side, and the right arm for the right sleeve toward the left side. Preserve each completed fold while handling the other. After both sleeves are folded, use the supported dual_arm Grasp of the garment bottom. Establish control of both required bottom regions before dual_arm Place over the upper half; one hand closing while the peer has not acquired its region does not establish shared control. Repair the missing side without pulling open completed folds. Assess each sleeve position and hem-to-shoulder alignment separately after placement. A compact crumpled bundle does not establish those fold relations. Repair an exposed or displaced sleeve through its supported sleeve route; repeat bottom acquisition/folding only for an observed unmet bottom-hem relation. The environment remaining nonterminal does not identify which garment region needs another fold. Release the completed folds without pulling them open.

### Arm coordination

Begin with left-arm Grasp of the left sleeve and its inward fold, then handle the right sleeve with the right arm. Both hands act on one garment during shared bottom acquisition and folding. Preserve completed sleeve folds.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / over the left side:**

Right arm alone supports Grasp "the right sleeve"; Place "the right sleeve" (reference "over the left side").

**place objects / over the right side:**

Left arm alone supports Grasp "the left sleeve"; Place "the left sleeve" (reference "over the right side").

**place objects / over the upper half:**

Both arms jointly support Grasp "the bottom of the clothes"; Place "the bottom of the clothes" (reference "over the upper half"); these use one dual_arm entry.
