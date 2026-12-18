---
id: task-family_robodojo_prior_torganize_table
scope: task-family
suite: robodojo
regime: prior
task_id: organize_table
task_language: Place the alarm clock on the drawer, put the figurine on the stand,
  place the mouse on the mouse pad, and push the keyboard into the frame.
confidence: probable
---

# Task family memory

## Task definition

Place the alarm clock on the drawer, put the figurine on the stand, place the mouse on the mouse pad, and push the keyboard into the frame.

### Completion conditions

Establish all four item-destination relations: mouse on mouse pad, keyboard in frame, figurine on stand and alarm clock on drawer; release the items.

## Task roles

Keep each item and its assigned destination distinct: clock/drawer-top, figurine/stand, mouse/mouse-pad and keyboard/frame. A destination object is not automatically an acquisition target.

## Strategy

### Object order preference

Prefer figurine, alarm clock, mouse, then keyboard when access permits. The clock-first alternative remains applicable; keep all four actual item-destination goals through repair.

### Conditional route experience

The native success test checks final object relations rather than execution order. Apply the supported handling route to the selected pending item. For the selected figurine, use left Grasp followed by left place_precise on its stand. For the clock, use left Grasp and supported Place on the drawer. For the mouse, use right Grasp followed by right place_precise on its pad; the keyboard uses supported dual_arm Push into the frame. If access or repair requires the supported clock-first variant, retain all four object-destination goals. Ground the clock independently in the current scene. Its rounded pale casing can fill the Wrist view during handling; identify it from the dial/body and track the same object in Head rather than assuming that large pale surface is robot housing. A camera-facing back hides the dial without changing object identity. Track destination support and release as the placement goal; judge completion through Primitive evidence and handle uncertainty through Global Strategy. Preserve completed placements through repair. An unusable figurine support needs an applicable published repair capability. Prefer the earliest unfinished item in the selected figurine, clock, mouse, keyboard route; safe independent work may be replanned while retaining all four item-destination goals. If execution acquires a different item, account for its actual control and safe release while retaining the requested item as pending; acquiring either left-side item does not complete the other item's relation. Restore a lost relation before work that depends on it; retain independent completed placements and deferred items. Keyboard alignment does not settle pending clock or figurine placement.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. Keep both arms available for the shared keyboard Push. Preserve completed item placements while repairing the earliest unfinished item.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / at their designated locations on the table:**

Left arm alone supports Grasp "the alarm clock", "the figurine"; Place "the alarm clock" (reference "on the drawer"); place_precise "the alarm clock" (reference "on the drawer"); place_precise "the figurine" (reference "on the stand").

Right arm alone supports Grasp "the mouse"; Place "the mouse" (reference "on the mouse pad"); place_precise "the mouse" (reference "on the mouse pad").

**push objects / into the frame:**

Both arms jointly support Push "the keyboard" (reference "into the frame"); these use one dual_arm entry.
