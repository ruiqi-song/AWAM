---
id: task-family_robodojo_prior_tmatch_and_pick_from_conveyor
scope: task-family
suite: robodojo
regime: prior
task_id: match_and_pick_from_conveyor
task_language: Remember the first object on the conveyor, then pick the matching object
  when it appears again.
confidence: probable
---

# Task family memory

## Task definition

Remember the first object on the conveyor, then pick the matching object when it appears again.

### Completion conditions

The matching target object is lifted at least 10 cm.

## Task roles

The first displayed conveyor object specifies the reference identity/category. A later matching appearance is the pickup target; it is not the continuously tracked first appearance. Other conveyor items are distractors.

## Strategy

### Object order preference

The first displayed object defines the reference identity. The work item is a later matching instance; retain that match through interception and lift.

### Conditional route experience

Observe the first displayed object and retain its identity as it leaves. Intercept a later matching instance, preserving that reference identity across distractors and callbacks. Choose an acquisition arm whose published object binding and current approach apply to the moving target; the demonstrated center/right interception is an available route, not a universal right-arm requirement. Begin approaching while the target is reachable rather than waiting for finger overlap, conveyor stoppage or all distractors to pass. Once controlled, use the supported Carry to lift the matching target at least 10 cm. Preserve control during the lift. A target already out of reach is a missed interception, not a pending arrival that further waiting can restore.

### Arm coordination

Prefer the right arm for the first required manipulation after its target is identified and within reach. Preserve the moving-target interception window and target control through the required lift.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**acquire objects:**

Right arm alone supports Carry "the phone", "the plate" (reference "to a position suspended in the air"); Grasp "the phone", "the plate".
