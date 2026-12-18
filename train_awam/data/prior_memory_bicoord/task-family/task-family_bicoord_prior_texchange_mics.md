---
id: task-family_bicoord_prior_texchange_mics
scope: task-family
suite: bicoord
regime: prior
task_id: exchange_mics
task_language: Swap the positions of the two target microphones, making sure each
  ends up exactly where the other was originally.
confidence: verified
status: verified
---

# Task family memory

## Task definition

Swap the positions of the two target microphones, making sure each ends up exactly where the other was originally.

### Completion conditions

Each original microphone must reach the opposite microphone's designated target position. Preserve the two identities; placing both near one target does not exchange them.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the area above the center` — usage: reference; reference arm(s): reference-only.
- `the left sign` — usage: reference; reference arm(s): reference-only.
- `the microphone` — usage: object, reference; reference arm(s): left, right; Primitive use: Carry, Handover, Place.
- `the microphone in the middle` — usage: object; reference arm(s): left; Primitive use: Grasp.
- `the microphone on the left` — usage: object; reference arm(s): left; Primitive use: Grasp.
- `the microphone on the right` — usage: object; reference arm(s): right; Primitive use: Grasp.
- `the right gripper` — usage: object; reference arm(s): right; Primitive use: Align.
- `the right sign` — usage: reference; reference arm(s): reference-only.
- `the two signs` — usage: reference; reference arm(s): reference-only.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Swap the positions of the two target microphones, making sure each ends up exactly where the other was originally.

### Object order preference

Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal.

### Conditional route experience

Before Handover, confirm that the giver controls the intended original microphone and the receiver is empty and at that same microphone, not closing on the microphone staged on the table. Handover completion requires retained receiver control and giver release. Keep original-left and original-right identities through the middle staging and actual current ownership; Place references denote fixed published targets, not an implicit instruction to swap whichever microphones are currently in the hands. If either ownership prerequisite is lost, re-establish it before a dependent Place; Reset does not accomplish exchange.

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

#### Task route and departure conditions

For microphones on the two signs, prefer the coordinated exchange: acquire both originals; left Carry of original-left with right Place of original-right between signs; left Carry with right Align to prepare transfer of original-left; paired Handover to the right; left Grasp of staged original-right with right Place of original-left to the right sign; complete left delivery to the left sign while preserving any unfinished right placement. Choose continuations from actual owners. Do not replace Carry/Align or Handover with a single-arm delivery merely because a Place binding exists. A released original-right microphone at staging is the later middle pickup, not the microphone just received by the right hand.

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

1. **Intent:** Pick up the microphone on the left with the left arm and pick up the microphone on the right with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the microphone on the left"},"right":{"primitive":"Grasp","object":"the microphone on the right"}}`
2. **Intent:** Move the microphone toward the area above the center with the left arm and place the microphone between the two signs with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Carry","object":"the microphone","reference":"the area above the center"},"right":{"primitive":"Place","object":"the microphone","reference":"the two signs"}}`
3. **Intent:** Move the microphone toward the area above the center with the left arm while you align the right gripper with the microphone using the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Carry","object":"the microphone","reference":"the area above the center"},"right":{"primitive":"Align","object":"the right gripper","reference":"the microphone"}}`
4. **Intent:** Pass the microphone from the left arm to the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Handover","object":"the microphone"},"right":{"primitive":"Handover","object":"the microphone"}}`
5. **Intent:** Pick up the microphone in the middle with the left arm and place the microphone on the right sign with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the microphone in the middle"},"right":{"primitive":"Place","object":"the microphone","reference":"the right sign"}}`
6. **Intent:** Place the microphone on the left sign with the left arm and place the microphone on the right sign with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the microphone","reference":"the left sign"},"right":{"primitive":"Place","object":"the microphone","reference":"the right sign"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Task identity and dependency check

Track original-left and original-right separately from current owners and the staged middle pickup. A successful swap requires original-left at the original-right region and original-right at the original-left region. Do not infer these assignments from two microphones being near two signs. If Handover receiver identity/control is unresolved, do not Place it as a guessed original and do not Reset a potentially holding giver as a test.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the reviewed expert corpus. They summarize available solution building blocks rather than prescribe their order:

- **left Carry + right Align:** left Carry: the microphone relative to the area above the center / right Align: the right gripper relative to the microphone.
- **left Carry + right Place:** left Carry: the microphone relative to the area above the center / right Place: the microphone relative to the two signs.
- **left Grasp + right Grasp:** left Grasp: the microphone on the left / right Grasp: the microphone on the right.
- **left Grasp + right Place:** left Grasp: the microphone in the middle / right Place: the microphone relative to the right sign.
- **left Handover + right Handover:** left Handover: the microphone / right Handover: the microphone.
- **left Place + right Place:** left Place: the microphone relative to the left sign / right Place: the microphone relative to the right sign.

## Primitive use preferences

### Align

#### Expert use preference

- For the source-method intent “Move the microphone toward the area above the center with the left arm while you align the right gripper with the microphone using the right arm.”, prefer the supported complete composition: left Carry the microphone relative to the area above the center; right Align the right gripper relative to the microphone. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- right arm: the right gripper relative to the microphone.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Align only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Carry

#### Expert use preference

- For the source-method intent “Move the microphone toward the area above the center with the left arm and place the microphone between the two signs with the right arm.”, prefer the supported complete composition: left Carry the microphone relative to the area above the center; right Place the microphone relative to the two signs. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Move the microphone toward the area above the center with the left arm while you align the right gripper with the microphone using the right arm.”, prefer the supported complete composition: left Carry the microphone relative to the area above the center; right Align the right gripper relative to the microphone. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the microphone relative to the area above the center.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Carry only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the microphone on the left with the left arm and pick up the microphone on the right with the right arm.”, prefer the supported complete composition: left Grasp the microphone on the left; right Grasp the microphone on the right. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the microphone in the middle with the left arm and place the microphone on the right sign with the right arm.”, prefer the supported complete composition: left Grasp the microphone in the middle; right Place the microphone relative to the right sign. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the microphone in the middle.
- left arm: the microphone on the left.
- right arm: the microphone on the right.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Grasp only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Handover

#### Expert use preference

- For the source-method intent “Pass the microphone from the left arm to the right arm.”, prefer the supported complete composition: left Handover the microphone; right Handover the microphone. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the microphone.
- right arm: the microphone.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Handover only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Place

#### Expert use preference

- For the source-method intent “Move the microphone toward the area above the center with the left arm and place the microphone between the two signs with the right arm.”, prefer the supported complete composition: left Carry the microphone relative to the area above the center; right Place the microphone relative to the two signs. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the microphone in the middle with the left arm and place the microphone on the right sign with the right arm.”, prefer the supported complete composition: left Grasp the microphone in the middle; right Place the microphone relative to the right sign. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the microphone on the left sign with the left arm and place the microphone on the right sign with the right arm.”, prefer the supported complete composition: left Place the microphone relative to the left sign; right Place the microphone relative to the right sign. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the microphone relative to the left sign.
- right arm: the microphone relative to the right sign.
- right arm: the microphone relative to the two signs.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Place only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.
