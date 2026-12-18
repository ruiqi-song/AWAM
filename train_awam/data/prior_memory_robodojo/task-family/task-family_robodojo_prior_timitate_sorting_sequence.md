---
id: task-family_robodojo_prior_timitate_sorting_sequence
scope: task-family
suite: robodojo
regime: prior
task_id: imitate_sorting_sequence
task_language: Observe the object placement order, remember it, then place the corresponding
  objects into the basket in the same order.
confidence: probable
---

# Task family memory

## Task definition

Observe the object placement order, remember it, then place the corresponding objects into the basket in the same order.

### Completion conditions

Begin policy manipulation only after the opposite arm finishes the demonstration. Deposit all five counterparts in the demonstrated order, leaving demo objects in their own basket; release each deposit.

## Task roles

Far-side demonstration objects and near-side policy counterparts are separate instances. Each completed demonstration deposit defines an ordered target event. Policy counterparts must match those event identities; the policy basket and demonstration basket have different owners. Table staging is temporary, not another deposit event.

## Strategy

### Object order preference

The observed demonstration deposits determine this episode's object order. Finish the next counterpart's policy-basket deposit before advancing that recorded order; staging does not advance it.

### Conditional route experience

#### Demonstration and ordered events

Observe passively while the opponent deposits five objects. Match far-side demonstration objects to separate near-side counterparts by category: car, camera, phone, watch and doll; colors and positions may differ. Retain the complete five-position demonstration sequence as it becomes observed, marking unresolved identities at their event positions. A new deposit extends that sequence rather than replacing its earlier prefix with the latest object. Resolve or correct an event from its chronological demonstration evidence, identifying the affected sequence position and the new identity evidence while retaining unaffected events. Later policy handling is evidence about policy objects; a nearby or currently held object cannot reorder the recorded demonstration. Additional Observe cannot replay a finished demonstration. Begin reproduction after all five deposits and release, with the opponent arm finished retreating into its waiting posture.

#### Reproduction and repair

Retain that demonstration sequence separately from actual policy-basket deposits and the next pending counterpart. The actual reproduction record advances on observed basket deposits, not on acquisition, staging or requested Place calls. Acquire that counterpart from its actual source side. Reachable left-side objects use left Grasp then left Place; right-side objects outside left reach use right Grasp, right Place in the middle with release, then left Grasp and left Place. Reference "the box" is the policy basket; "in the middle of the table" is staging.

Keep the same counterpart pending through acquisition, transfer and released basket deposit. If another category is actually acquired, safely stage it using a supported binding and resume the pending counterpart. Staging and arm changes preserve the sequence position. A wrong basket deposit remains in the actual event sequence and requires an applicable correction; it neither completes the missing earlier deposit nor rewrites the demonstration. Preserve demo objects in their own basket and already established policy deposits. In reason carry forward the confirmed demonstration sequence, actual policy-deposit prefix and pending counterpart concisely. Update that prefix only for an observed policy-basket deposit with release, retaining wrong deposits as actual events. A failed acquisition, staging or posture return does not erase earlier deposits or restart the demonstrated sequence.

### Arm coordination

Keep policy arms passive during the demonstration. Preserve demonstration/policy-instance identity and earlier policy deposits during reproduction.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / into the box:**

Left arm alone supports Grasp "the camera on the table", "the car on the table", "the doll on the table", "the phone on the table", "the watch on the table"; Place "the camera", "the car", "the doll", "the phone", "the watch" (reference "the box").

Right arm alone supports Grasp "the camera on the table", "the car on the table", "the doll on the table", "the phone on the table", "the watch on the table"; Place "the camera", "the car", "the doll", "the phone", "the watch" (reference "in the middle of the table").
