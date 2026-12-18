---
id: task-family_robodojo_prior_tstore_laptop_and_headphones
scope: task-family
suite: robodojo
regime: prior
task_id: store_laptop_and_headphones
task_language: Hang the headphones on the headphone stand, close the laptop, then
  place it into the vertical laptop stand.
confidence: probable
---

# Task family memory

## Task definition

Hang the headphones on the headphone stand, close the laptop, then place it into the vertical laptop stand.

### Completion conditions

Release the headphones with their headband bridge aligned to the support cradle; close the laptop and seat it vertically within its rack.

## Task roles

The laptop has a closing responsibility before its closed-object acquisition role. Headphones are a separate item. Preserve each item and its designated storage relation rather than treating one stored item as completion of both.

## Strategy

### Object order preference

Prefer storing the headphones first, closing the laptop next, then acquiring and storing that closed laptop; closing and possession are distinct responsibilities.

### Conditional route experience

For the centered-laptop/right-rack layout, use this complete route: left Grasp headphones, left place_precise on the headphone stand; right Close laptop; left Grasp the closed laptop; Handover left-to-right; right place_precise the closed laptop vertically in its stand. Each placement includes transport and release. Confirm headphone-band support before treating it as stored. Evaluate actual source access within this published route. Preserve object ownership through Handover: once the receiver controls the laptop and the giver releases, continue with receiver placement; uncertain transfer follows Global Strategy continuation and provisional advancement. Preserve stored items through both storage relations and safe release. Closing establishes the lid relation, not laptop possession. In this centered-laptop layout, evaluate the left acquisition before the left-to-right transfer; the right closing hand is not thereby the pickup owner. If this route is inapplicable, retain the unmet relation and actual capability gap; the current catalog has no alternative pickup arm.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach. Headphone support and laptop storage are separate obligations. Preserve the stored headphones through laptop closing, transfer and vertical placement.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**close object:**

Right arm alone supports Close "the laptop".

**place objects / into the vertical laptop stand:**

Left arm alone supports Grasp "the closed laptop".

Right arm alone supports place_precise "the closed laptop" (reference "into the vertical laptop stand").

Both arms jointly support Handover "the closed laptop" (giver_arm="left"; receiver_arm="right"); these use one dual_arm entry.

**place objects / on the headphone stand:**

Left arm alone supports Grasp "the headphones"; place_precise "the headphones" (reference "on the headphone stand").
