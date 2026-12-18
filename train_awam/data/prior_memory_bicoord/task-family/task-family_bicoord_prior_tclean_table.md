---
id: task-family_bicoord_prior_tclean_table
scope: task-family
suite: bicoord
regime: prior
task_id: clean_table
task_language: Place all items on the table into the trash can.
confidence: verified
status: verified
---

# Task family memory

## Task definition

Place all items on the table into the trash can.

### Completion conditions

All four original objects must reach the dustbin target region, and both grippers must be open. Three objects collected or an object still controlled by a closed gripper is incomplete.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the dustbin` — usage: reference; reference arm(s): reference-only.
- `the object on the left` — usage: object; reference arm(s): left; Primitive use: Grasp, Hold, Place.
- `the object on the right` — usage: object; reference arm(s): right; Primitive use: Grasp, Hold, Place.
- `the remaining object on the left` — usage: object; reference arm(s): left; Primitive use: Carry, Grasp, Hold, Place.
- `the remaining object on the right` — usage: object; reference arm(s): right; Primitive use: Carry, Grasp, Hold, Place.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Place all items on the table into the trash can.

### Object order preference

The expert randomizes collection order. Preserve each original instance and complete all destination obligations; choose the currently feasible coordinated collection branch rather than imposing one reference episode’s side or object order.

### Conditional route experience

Use a scene-applicable reviewed expert-prior route below as solution guidance
while its roles and relations remain applicable to the current scene. It records
one representative backbone plus the complete set of supported Primitive
compositions from the released expert corpus; their left/right assignments are
not current-scene facts. Ground roles from the current Head observation before acting, and
preserve the resulting episode-local object identities after execution begins.
Retain the demonstrated arm assignment whenever it
is geometrically applicable. Change it only when another task-local section in
this Task Family explicitly defines an observable remapping rule, or when
current evidence makes the demonstrated assignment inapplicable.
Current observable evidence determines whether to repeat, advance or locally
repair a demonstrated action. This policy is guidance rather than a phase
cursor, transition gate or completion claim.

Identify the pending goal, original object identities, destinations and current arm owners first. Prefer the applicable complete expert route described below, retaining its acquisition, transfer, delivery and coupled support responsibilities. A callable Primitive or standalone binding is not evidence that a complete alternative route can reach the current destination. Catalog closure proves dispatchability, not current physical applicability or checkpoint competence. Do not choose a route merely because its Primitive is frequent.

Use the reference backbone as a conditional method when its layout and ownership apply, not a fixed sequence cursor. Where this Family documents layout alternatives or randomized object orders, select that applicable alternative rather than imposing the example's order. Maintain a useful coupled composition while both responsibilities remain pending. Omit a lane only after its physical responsibility is fulfilled or no longer needed and the remaining complete binding is published. An empty peer alone does not prove the active hand controls the object.

Departure from the selected route needs specific observed changed ownership, access, support, containment or destination geometry and an applicable published alternative that addresses that change. A failed or rejected call alone does not establish such an alternative. Keep original identities and unfinished destinations through local repair; re-enter the same route when its inputs are restored. Do not use transport, delivery or handover as a possession test or posture-only maneuver. Route completion is assessed from actual relations, never source row order or call count.

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

The native expert randomizes which side deposits first and the order of the two objects on each side. Those random choices are not observable scene requirements; neither side is the default.

Acquire one grounded object on each side, then deposit into the dustbin with one arm while preserving the other arm's current control or continuing its unresolved acquisition. The depositing arm can acquire its remaining object while the peer deposits its held object. Continue the coordinated collection until all four original instances reach the destination and both jaws are open.

Both left-Place/right-Grasp-or-Hold and left-Grasp-or-Hold/right-Place occur in the reviewed corpus. Select an actually observed complete object/reference pairing from current control and reach geometry. Do not mirror or split an established useful composition merely to follow an example's ordering. If the peer has not acquired its object, preserve its Grasp responsibility rather than asserting Hold.

Bind each side's initial selected instance by its visible identity and location; 'remaining' means the other original instance on that side. Keep this binding after movement. Do not rename an uncollected first object as remaining, or switch to another look-alike after a failed grasp. A historical random object order does not identify the currently grasped instance.

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the reviewed expert corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Place:** right Place: the remaining object on the right relative to the dustbin.
- **left Carry + right Grasp:** left Carry: the remaining object on the left relative to the dustbin / right Grasp: the remaining object on the right.
- **left Grasp:** left Grasp: the remaining object on the left.
- **left Grasp + right Carry:** left Grasp: the remaining object on the left / right Carry: the remaining object on the right relative to the dustbin.
- **left Grasp + right Grasp:** left Grasp: the object on the left / right Grasp: the object on the right; left Grasp: the remaining object on the left / right Grasp: the remaining object on the right.
- **left Grasp + right Hold:** left Grasp: the object on the left / right Hold: the object on the right relative to maintain control of the object; left Grasp: the remaining object on the left / right Hold: the object on the right relative to maintain control of the object; left Grasp: the remaining object on the left / right Hold: the remaining object on the right relative to maintain control of the object.
- **left Grasp + right Place:** left Grasp: the object on the left / right Place: the object on the right relative to the dustbin; left Grasp: the remaining object on the left / right Place: the object on the right relative to the dustbin; left Grasp: the remaining object on the left / right Place: the remaining object on the right relative to the dustbin.
- **left Hold + right Grasp:** left Hold: the object on the left relative to maintain control of the object / right Grasp: the object on the right; left Hold: the object on the left relative to maintain control of the object / right Grasp: the remaining object on the right; left Hold: the remaining object on the left relative to maintain control of the object / right Grasp: the remaining object on the right.
- **left Hold + right Place:** left Hold: the object on the left relative to maintain control of the object / right Place: the object on the right relative to the dustbin; left Hold: the remaining object on the left relative to maintain control of the object / right Place: the object on the right relative to the dustbin; left Hold: the remaining object on the left relative to maintain control of the object / right Place: the remaining object on the right relative to the dustbin.
- **left Place:** left Place: the remaining object on the left relative to the dustbin.
- **left Place + right Grasp:** left Place: the object on the left relative to the dustbin / right Grasp: the object on the right; left Place: the object on the left relative to the dustbin / right Grasp: the remaining object on the right; left Place: the remaining object on the left relative to the dustbin / right Grasp: the remaining object on the right.
- **left Place + right Hold:** left Place: the object on the left relative to the dustbin / right Hold: the object on the right relative to maintain control of the object.
- **left Place + right Place:** left Place: the object on the left relative to the dustbin / right Place: the object on the right relative to the dustbin.

## Primitive use preferences

### Carry

#### Expert use preference

- Use this operation in the scene-applicable conditional route and complete compositions above; the source evidence does not establish one universal first arm or object order. Preserve the currently controlled instance and any coupled peer responsibility.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the remaining object on the left relative to the dustbin.
- right arm: the remaining object on the right relative to the dustbin.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Carry only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Grasp

#### Expert use preference

- Prefer acquisition of one grounded original instance per side; keep an unresolved peer acquisition active while the controlled object is deposited, using a published full pairing. After a deposit, acquire that side’s other original instance without renaming an unsuccessfully acquired object as remaining.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the object on the left.
- left arm: the remaining object on the left.
- right arm: the object on the right.
- right arm: the remaining object on the right.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Grasp only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Hold

#### Expert use preference

- Prefer the published Hold pairing when that arm actually retains its acquired instance while the peer deposits or acquires. If its acquisition remains unfinished, retain the Grasp responsibility instead of assigning Hold.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the object on the left relative to maintain control of the object.
- left arm: the remaining object on the left relative to maintain control of the object.
- right arm: the object on the right relative to maintain control of the object.
- right arm: the remaining object on the right relative to maintain control of the object.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Hold only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Place

#### Expert use preference

- Prefer the applicable coordinated deposit: place the currently controlled instance into the task destination while the peer retains its object or continues its unresolved Grasp. The depositing side may next acquire its remaining instance while the peer deposits. Neither side is universally first.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the object on the left relative to the dustbin.
- left arm: the remaining object on the left relative to the dustbin.
- right arm: the object on the right relative to the dustbin.
- right arm: the remaining object on the right relative to the dustbin.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Place only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.
