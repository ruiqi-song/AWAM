---
id: task-family_robodojo_prior_tpick_from_conveyor_by_image
scope: task-family
suite: robodojo
regime: prior
task_id: pick_from_conveyor_by_image
task_language: Lift the basket more than 8 cm, identify the target object on the conveyor
  according to the image on the board, pick it up, and place it into the basket.
confidence: probable
---

# Task family memory

## Task definition

Lift the basket more than 8 cm, identify the target object on the conveyor according to the image on the board, pick it up, and place it into the basket.

### Completion conditions

The image-specified target object is in the basket and lifted at least 8 cm.

## Task roles

The board image identifies the target category; the matching conveyor instance is the pickup target. The basket is the receiving container and requires maintained support while lifted. This is image matching, not remembering the first conveyor item.

## Strategy

### Object order preference

The board image determines the target category. Establish the basket support first, then intercept and deposit a matching instance while preserving that support.

### Conditional route experience

Identify the category in the board image independently of the callable object names. Retain that visual target while the conveyor moves. Correct an initially mistaken picture reading only from board-image evidence, not from a distractor, the actual acquired object or the available object names. Only then check whether a matching pickup composition is published. A cup binding applies only to a pictured cup; it must not relabel a different pictured object. If its matching composition is absent, retain the actual target and the capability limitation rather than substituting a callable category.

Acquire and raise the basket with the supported right-arm route before interception. Carry requires actual basket control; jaws holding a different object or a basket visibly remaining on the table calls for control repair, not Carry to test possession. Maintain right Hold while the matching target approaches the left pickup workspace. Use the applicable supported left Grasp and left place_precise into the basket with right Hold throughout. Preserve basket support through containment and the required 8 cm lift. Observe opens both hands and cannot maintain a held basket. If support is lost, restore basket control and height before resuming.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

Right arm alone supports Carry "the basket" (reference "up in the air"); Grasp "the basket"; Hold "the basket" (reference "get ready for the placement").

Independent left/right entries in one complete call support left Grasp "the cup" with right Hold "the basket" (reference "get ready for the placement"); left place_precise "the cup" (reference "into the basket") with right Hold "the basket" (reference "get ready for the placement").
