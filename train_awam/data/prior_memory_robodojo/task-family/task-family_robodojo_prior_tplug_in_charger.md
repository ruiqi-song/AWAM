---
id: task-family_robodojo_prior_tplug_in_charger
scope: task-family
suite: robodojo
regime: prior
task_id: plug_in_charger
task_language: Plug the charger into the power strip.
confidence: probable
---

# Task family memory

## Task definition

Plug the charger into the power strip.

### Completion conditions

The charger is inside the socket, inserted to the required depth, upright.

## Task roles

The charger is the manipulated item and the socket is its destination. A transfer or tabletop staging step changes the approach/ownership, not the required charger-to-socket connection.

## Strategy

### Object order preference

Keep the actual charger and power-strip connection as the same pending responsibility through acquisition, any needed transfer and insertion. Experts use both single and round-trip transfers; no universal transfer direction or count is established.

### Conditional route experience

Choose acquisition from the charger source side and insertion from the socket-side access and plug approach. For charger-left/socket-right geometry, use left Grasp, left-to-right Handover and right Insert when the receiver grasp gives the required socket approach; mirror for charger-right/socket-left. A callable Insert by the acquiring arm does not establish a usable reach across the table. Some supported routes transfer outward and back to change grasp orientation; use that variant only when the resulting plug pose requires it, preserving charger identity and control through each transfer. Seat the plug upright to the required depth. If the approach remains misaligned, reassess pose and route rather than repeating unrelated transfers.

### Arm coordination

Maintain plug control through independent upright seating at the required depth; withdrawal must not pull the plug out.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**handover:**

Both arms jointly support Handover "the charger" (giver_arm="left"; receiver_arm="right"); Handover "the charger" (giver_arm="right"; receiver_arm="left"); these use one dual_arm entry.

**acquire objects:**

Left arm alone supports Grasp "the charger".

Right arm alone supports Grasp "the charger".

**place objects / into the power strip:**

Left arm alone supports Insert "the charger" (reference "the power strip").

Right arm alone supports Insert "the charger" (reference "the power strip").
