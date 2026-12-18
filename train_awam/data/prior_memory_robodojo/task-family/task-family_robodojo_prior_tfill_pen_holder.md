---
id: task-family_robodojo_prior_tfill_pen_holder
scope: task-family
suite: robodojo
regime: prior
task_id: fill_pen_holder
task_language: Hold the pen holder with one hand, place all pens into it with the
  other hand, then put it back down.
confidence: probable
---

# Task family memory

## Task definition

Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down.

### Completion conditions

Insert all four pens tip-up into the upright holder; retain its upright final placement.

## Task roles

The holder is both the destination container and an object one hand supports. Individual pens are inserted by the peer hand. Holder support, pen handling and final holder put-down are distinct responsibilities.

## Strategy

### Task requirements

One hand holds the holder upright while the other inserts all four pens tip-up. Put the filled holder upright on the table and release it.

### Object order preference

Establish holder control and an upright working position first, then handle individual pens while that support remains valid. Put down the filled holder after all required pens are inserted.

### Conditional route experience

Select the missing relation in order: holder control → upright accessible opening → pen control → tip-up insertion and release. Choose holder and pen hands from actual source layout and supported complete pairings. Grasp the holder and Carry its opening to the upright working position before choosing Hold with the peer's pen operation. Hold maintains existing holder control; a holder still on the table, in the other hand, or replaced by a pen is not held support.

Preserve actual holder control and opening alignment throughout pen acquisition/insertion. If holder control is lost, restore its acquisition before attempting dependent insertion; if only its working pose is wrong, restore that pose. A tilted holder or pen released outside leaves the receiving relation unfinished. Account for four distinct pens by actual tip-up containment; failed, hidden or outside pens remain pending. Reassign hands or use supported staging when needed while retaining the holder/pen responsibilities. Finally place the filled holder upright on the table and release it.

### Arm coordination

The holder hand supports the holder throughout pen insertion. The peer handles individual pens; preserve both roles until the filled holder stands independently upright.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**acquire objects:**

Left arm alone supports Carry "the pen holder" (reference "to the air above the table center"); Grasp "the pen holder".

Right arm alone supports Carry "the pen holder" (reference "to the air above the table center"); Grasp "the pen holder".

**place objects / in the middle of the table:**

Left arm alone supports Place "the pen holder" (reference "on the table").

Right arm alone supports Place "the pen holder" (reference "on the table").

**place objects / into the pen holder:**

Independent left/right entries in one complete call support left Grasp "a pen on the table" with right Hold "the pen holder" (reference "steady"); left Hold "the pen holder" (reference "steady") with right Grasp "a pen on the table"; left Hold "the pen holder" (reference "steady") with right Place "the pen" (reference "into the pen holder"); left Place "the pen" (reference "into the pen holder") with right Hold "the pen holder" (reference "steady").
