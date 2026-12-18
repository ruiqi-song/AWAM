---
id: task-family_robodojo_prior_tfill_egg_holder
scope: task-family
suite: robodojo
regime: prior
task_id: fill_egg_holder
task_language: Place the four eggs from the basket into the egg holder, then close
  the lid.
confidence: probable
---

# Task family memory

## Task definition

Place the four eggs from the basket into the egg holder, then close the lid.

### Completion conditions

Place four distinct eggs near the holder bottom, release them, then fully close the lid.

## Task roles

The basket contains source eggs; individual eggs remain distinct until placed in the egg holder. The holder is the destination, and its lid has a separate closing responsibility.

## Strategy

### Object order preference

Prefer filling the first, second, third and fourth holes in order, using a distinct pending egg for each, then Close after four eggs are placed. Left-only and right-only complete routes are both common. Select a side from basket-to-holder access and prefer retaining that arm through all four transfers and closure. A failed transfer first needs repair of its egg/location relation; change arms for an observed access limitation or ineffective repair, preserving filled locations and unresolved eggs.

### Conditional route experience

Locate the basket, holder and four distinct eggs. Choose the supported acquisition/precise-placement arm from the current basket-to-holder geometry; either side can be the starting route. Move eggs individually into available holder locations, retaining which physical egg is independently inside each location. Keep an empty hole or off-target egg pending through retries; attempted placements are not filled locations. Close the lid after four distinct eggs are inside and released. Treat filling and lid closure as separate obligations. Keep the lid open and holder locations accessible while eggs remain pending. If the lid closes early, restore that opening through an applicable supported operation before further insertion; when no such operation exists, retain the missing capability rather than using egg placement to test entry through the closed lid.

### Arm coordination

Each egg needs independent support in its holder location; preserve filled locations during later insertions and lid closure.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**close object:**

Left arm alone supports Close "the egg holder".

Right arm alone supports Close "the egg holder".

**place objects / into the egg holder:**

Left arm alone supports Grasp "an egg in the basket"; place_precise "the egg" (reference "into the first hole in the egg holder"); place_precise "the egg" (reference "into the fourth hole in the egg holder"); place_precise "the egg" (reference "into the second hole in the egg holder"); place_precise "the egg" (reference "into the third hole in the egg holder").

Right arm alone supports Grasp "an egg in the basket"; place_precise "the egg" (reference "into the first hole in the egg holder"); place_precise "the egg" (reference "into the fourth hole in the egg holder"); place_precise "the egg" (reference "into the second hole in the egg holder"); place_precise "the egg" (reference "into the third hole in the egg holder").
