---
id: task-family_bicoord_prior_tmatch_blocks_with_signs
scope: task-family
suite: bicoord
regime: prior
task_id: match_blocks_with_signs
task_language: Place the cuboid on the corresponding target area based on the size
  of its bottom face.
confidence: verified
status: verified
---
# Task family memory

## Task definition

Place the cuboid on the corresponding target area based on the size of its bottom face.

### Completion conditions

Each of the three original blocks must be aligned over its own corresponding gray sign at the required height. Block and sign are paired by their matching size; initial block positions and colors do not define sign order. Ground each block-to-sign match before transfer and preserve it through Handover. A permutation with one block on each wrong sign is not success. If size or correspondence is occluded, keep the match unknown.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the block in the middle` — usage: object, reference; reference arm(s): left, right; Primitive use: Carry, Grasp, Handover, Place.
- `the block on the left` — usage: object, reference; reference arm(s): left, right; Primitive use: Carry, Grasp, Handover, Place.
- `the block on the right` — usage: object, reference; reference arm(s): left, right; Primitive use: Carry, Grasp, Handover, Place.
- `the grey pad in the middle` — usage: reference; reference arm(s): reference-only.
- `the grey pad on the bottom` — usage: reference; reference arm(s): reference-only.
- `the grey pad on the top` — usage: reference; reference arm(s): reference-only.
- `the middle area` — usage: reference; reference arm(s): reference-only.
- `the right gripper` — usage: object; reference arm(s): right; Primitive use: Align.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Place the cuboid on the corresponding target area based on the size of its bottom face.

### Object order preference

Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal.

### Conditional route experience

Preserve a revisable correspondence between each original block instance, its actual bottom-face size and the matching sign. A Grasp intended for the right block that actually obtains the middle block changes current ownership, not the identity or size of either original block. Carry and Handover preserve the acquired instance. Before Place, reconcile its bottom-size evidence with the specific sign; apparent size in a close Wrist view does not by itself change the initial mapping. A corrected mapping must identify counter-evidence and keep affected placements pending, rather than treating an earlier release on a different sign as confirmed matching.

Use a scene-applicable corrected source-trajectory prior route below as solution guidance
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

Resolve each original block's bottom-face size and matching sign before delivery; the example's right/top, middle/middle, left/bottom correspondence is not universal size truth. Prefer the source transfer route for each selected block: left Grasp, left Carry with right Align of that same instance, paired Handover, then right Place to its grounded size-matched sign. The source may pipeline left acquisition of the next block with right delivery of the current block when that exact complete binding and both physical inputs apply. Preserve that useful coordination rather than forcing serial idle arms. Receiver control and giver release are required before delivery; an empty-hand Handover is not a way to recover posture. Choose object order from the applicable source branch and current access, not a histogram of callable Grasp roles.

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

1. **Intent:** Pick up the block on the right with the left arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the block on the right"}}`
2. **Intent:** Move the block on the right toward the middle area with the left arm while you align the right gripper with the block on the right using the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Carry","object":"the block on the right","reference":"the middle area"},"right":{"primitive":"Align","object":"the right gripper","reference":"the block on the right"}}`
3. **Intent:** Pass the block on the right from the left arm to the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Handover","object":"the block on the right"},"right":{"primitive":"Handover","object":"the block on the right"}}`
4. **Intent:** Pick up the block in the middle with the left arm and place the block on the right onto the grey pad on the top with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the block in the middle"},"right":{"primitive":"Place","object":"the block on the right","reference":"the grey pad on the top"}}`
5. **Intent:** Move the block in the middle toward the middle area with the left arm while you align the right gripper with the block in the middle using the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Carry","object":"the block in the middle","reference":"the middle area"},"right":{"primitive":"Align","object":"the right gripper","reference":"the block in the middle"}}`
6. **Intent:** Pass the block in the middle from the left arm to the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Handover","object":"the block in the middle"},"right":{"primitive":"Handover","object":"the block in the middle"}}`
7. **Intent:** Pick up the block on the left with the left arm and place the block in the middle onto the grey pad in the middle with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the block on the left"},"right":{"primitive":"Place","object":"the block in the middle","reference":"the grey pad in the middle"}}`
8. **Intent:** Move the block on the left toward the middle area with the left arm while you align the right gripper with the block on the left using the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Carry","object":"the block on the left","reference":"the middle area"},"right":{"primitive":"Align","object":"the right gripper","reference":"the block on the left"}}`
9. **Intent:** Pass the block on the left from the left arm to the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Handover","object":"the block on the left"},"right":{"primitive":"Handover","object":"the block on the left"}}`
10. **Intent:** Place the block on the left onto the grey pad on the bottom with the right arm.
   **Source action:** `{"action":"execute_primitive","right":{"primitive":"Place","object":"the block on the left","reference":"the grey pad on the bottom"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Coordinated preparation for Handover

The reviewed `left Carry / right Align` composition prepares both sides of
the same transfer: the left arm brings its controlled block to the middle
area while the right gripper aligns with that actual block for receiving.
Prefer this complete pair, preserving the same block identity in both lanes.
Left Carry alone does not establish receiver readiness. Omit right Align only
when current Head and right Wrist evidence already show the receiving gripper
aligned with the held block at a usable receiving interface; proximity or
right-arm motion alone is insufficient. Otherwise continue the paired
preparation before Handover. This is task-local coordination guidance, not a
fixed call count or mandatory recipe cursor.

### Block-sign identity through transfer

Ground each block's size and color together with its own size-matched sign;
the initial left-to-right order is shuffled. The ordinal first/second/third
names belong to the reviewed acquisition roles, not to a fresh ordering after
each placement. Preserve the same block and destination through Carry, Align
and Handover. Generic right-lane 'the block' means the object actually received,
not a different released block near that sign. An empty right gripper cannot
correct a sign placement by repeating Place. After a failed transfer, recover
the same lost instance through its grounded supported role; never rename it
to an accepted ordinal just to bypass a rejected call.

Before placing a received block, identify the instance actually controlled by
the right arm and its originally size-matched sign. Jaw closure alone does not
identify that instance. If the received object differs from the intended one,
keep that discrepancy explicit and reassess a supported local repair; do not
redirect Place by proximity or silently exchange the block-to-sign matches.
An upright block near a sign is not enough to establish the matching relation
when its size correspondence or support remains unclear.

The backbone's uppermost/middle/lowermost destinations belong to its acquired
instances, not to transfer counts. If a Grasp acquires a different instance,
do not copy the next backbone destination merely because Handover succeeded.
Reassess that actual block's bottom-face size against the signs before selecting
a supported placement. Color tracks identity but does not determine the match;
apparent left-to-right order or perspective size alone is insufficient. Preserve
already matched blocks rather than permuting them to fit the historical order.
Do not call a sign relation established merely because an upright block is
near the historical destination. If the size match is uncertain, keep that
uncertainty instead of transferring the intended block's destination to the
actual held block. Select the loaded, supported destination for the actual
instance only when its correspondence is observable.

Recover restores the actual composition-start posture, including its gripper
state; it need not reopen a jaw that was already closed at that anchor. Check
that state in the preceding tool history before selecting it as a retry.

### Label provenance and limitations

Acquisition descriptions such as block on the left, in the middle, or on the right name source-grounded original instances. Preserve that acquired instance through Carry, Align, Handover and Place even when it moves. Match the actual block bottom size to its sign before transfer; a historical top/middle/bottom route is not proof of the current size match. If acquisition reaches a different block, re-evaluate the sign association rather than inheriting the intended target.

Only train sources are included in this Family. Known native-failed recaptures are excluded from its historical route examples. Remaining routes may have unknown physical outcomes; source actions, labels and endpoints do not certify task success. Current observations override the historical route.

### Task identity and dependency check

Keep each original left/middle/right instance bound to its original descriptor even after transport. Its size-matched pad is determined from comparable base/target evidence, not top/bottom screen order or source example. Never alternate top/middle/bottom merely because a Place did not complete. An actually acquired different instance must use that instance's bindings; current table position does not rename it.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the released train-source corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Place:** right Place: the block in the middle relative to the grey pad on the bottom; right Place: the block on the left relative to the grey pad on the bottom; right Place: the block on the right relative to the grey pad on the bottom.
- **left Carry + right Align:** left Carry: the block in the middle relative to the middle area / right Align: the right gripper relative to the block in the middle; left Carry: the block on the left relative to the middle area / right Align: the right gripper relative to the block on the left; left Carry: the block on the right relative to the middle area / right Align: the right gripper relative to the block on the right.
- **left Grasp:** left Grasp: the block in the middle; left Grasp: the block on the left; left Grasp: the block on the right.
- **left Grasp + right Place:** left Grasp: the block in the middle / right Place: the block on the left relative to the grey pad in the middle; left Grasp: the block in the middle / right Place: the block on the left relative to the grey pad on the top; left Grasp: the block in the middle / right Place: the block on the right relative to the grey pad in the middle; left Grasp: the block in the middle / right Place: the block on the right relative to the grey pad on the top; left Grasp: the block on the left / right Place: the block in the middle relative to the grey pad in the middle; left Grasp: the block on the left / right Place: the block in the middle relative to the grey pad on the top; left Grasp: the block on the left / right Place: the block on the right relative to the grey pad in the middle; left Grasp: the block on the left / right Place: the block on the right relative to the grey pad on the top; left Grasp: the block on the right / right Place: the block in the middle relative to the grey pad in the middle; left Grasp: the block on the right / right Place: the block in the middle relative to the grey pad on the top; left Grasp: the block on the right / right Place: the block on the left relative to the grey pad in the middle; left Grasp: the block on the right / right Place: the block on the left relative to the grey pad on the top.
- **left Handover + right Handover:** left Handover: the block in the middle / right Handover: the block in the middle; left Handover: the block on the left / right Handover: the block on the left; left Handover: the block on the right / right Handover: the block on the right.

## Primitive use preferences

### Align

#### Expert use preference

- For the source-method intent “Move the block on the right toward the middle area with the left arm while you align the right gripper with the block on the right using the right arm.”, prefer the supported complete composition: left Carry the block on the right relative to the middle area; right Align the right gripper relative to the block on the right. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Move the block in the middle toward the middle area with the left arm while you align the right gripper with the block in the middle using the right arm.”, prefer the supported complete composition: left Carry the block in the middle relative to the middle area; right Align the right gripper relative to the block in the middle. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Move the block on the left toward the middle area with the left arm while you align the right gripper with the block on the left using the right arm.”, prefer the supported complete composition: left Carry the block on the left relative to the middle area; right Align the right gripper relative to the block on the left. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- right arm: the right gripper relative to the block in the middle.
- right arm: the right gripper relative to the block on the left.
- right arm: the right gripper relative to the block on the right.

Acquisition descriptions such as block on the left, in the middle, or on the right name source-grounded original instances. Preserve that acquired instance through Carry, Align, Handover and Place even when it moves. Match the actual block bottom size to its sign before transfer; a historical top/middle/bottom route is not proof of the current size match. If acquisition reaches a different block, re-evaluate the sign association rather than inheriting the intended target. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Carry

#### Expert use preference

- For the source-method intent “Move the block on the right toward the middle area with the left arm while you align the right gripper with the block on the right using the right arm.”, prefer the supported complete composition: left Carry the block on the right relative to the middle area; right Align the right gripper relative to the block on the right. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Move the block in the middle toward the middle area with the left arm while you align the right gripper with the block in the middle using the right arm.”, prefer the supported complete composition: left Carry the block in the middle relative to the middle area; right Align the right gripper relative to the block in the middle. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Move the block on the left toward the middle area with the left arm while you align the right gripper with the block on the left using the right arm.”, prefer the supported complete composition: left Carry the block on the left relative to the middle area; right Align the right gripper relative to the block on the left. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the block in the middle relative to the middle area.
- left arm: the block on the left relative to the middle area.
- left arm: the block on the right relative to the middle area.

Acquisition descriptions such as block on the left, in the middle, or on the right name source-grounded original instances. Preserve that acquired instance through Carry, Align, Handover and Place even when it moves. Match the actual block bottom size to its sign before transfer; a historical top/middle/bottom route is not proof of the current size match. If acquisition reaches a different block, re-evaluate the sign association rather than inheriting the intended target. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the block on the right with the left arm.”, prefer the supported complete composition: left Grasp the block on the right. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the block in the middle with the left arm and place the block on the right onto the grey pad on the top with the right arm.”, prefer the supported complete composition: left Grasp the block in the middle; right Place the block on the right relative to the grey pad on the top. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the block on the left with the left arm and place the block in the middle onto the grey pad in the middle with the right arm.”, prefer the supported complete composition: left Grasp the block on the left; right Place the block in the middle relative to the grey pad in the middle. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the block in the middle.
- left arm: the block on the left.
- left arm: the block on the right.

Acquisition descriptions such as block on the left, in the middle, or on the right name source-grounded original instances. Preserve that acquired instance through Carry, Align, Handover and Place even when it moves. Match the actual block bottom size to its sign before transfer; a historical top/middle/bottom route is not proof of the current size match. If acquisition reaches a different block, re-evaluate the sign association rather than inheriting the intended target. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Handover

#### Expert use preference

- For the source-method intent “Pass the block on the right from the left arm to the right arm.”, prefer the supported complete composition: left Handover the block on the right; right Handover the block on the right. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pass the block in the middle from the left arm to the right arm.”, prefer the supported complete composition: left Handover the block in the middle; right Handover the block in the middle. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pass the block on the left from the left arm to the right arm.”, prefer the supported complete composition: left Handover the block on the left; right Handover the block on the left. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the block in the middle.
- left arm: the block on the left.
- left arm: the block on the right.
- right arm: the block in the middle.
- right arm: the block on the left.
- right arm: the block on the right.

Acquisition descriptions such as block on the left, in the middle, or on the right name source-grounded original instances. Preserve that acquired instance through Carry, Align, Handover and Place even when it moves. Match the actual block bottom size to its sign before transfer; a historical top/middle/bottom route is not proof of the current size match. If acquisition reaches a different block, re-evaluate the sign association rather than inheriting the intended target. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Place

#### Expert use preference

- For the source-method intent “Pick up the block in the middle with the left arm and place the block on the right onto the grey pad on the top with the right arm.”, prefer the supported complete composition: left Grasp the block in the middle; right Place the block on the right relative to the grey pad on the top. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the block on the left with the left arm and place the block in the middle onto the grey pad in the middle with the right arm.”, prefer the supported complete composition: left Grasp the block on the left; right Place the block in the middle relative to the grey pad in the middle. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the block on the left onto the grey pad on the bottom with the right arm.”, prefer the supported complete composition: right Place the block on the left relative to the grey pad on the bottom. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- right arm: the block in the middle relative to the grey pad in the middle.
- right arm: the block in the middle relative to the grey pad on the bottom.
- right arm: the block in the middle relative to the grey pad on the top.
- right arm: the block on the left relative to the grey pad in the middle.
- right arm: the block on the left relative to the grey pad on the bottom.
- right arm: the block on the left relative to the grey pad on the top.
- right arm: the block on the right relative to the grey pad in the middle.
- right arm: the block on the right relative to the grey pad on the bottom.
- right arm: the block on the right relative to the grey pad on the top.

Acquisition descriptions such as block on the left, in the middle, or on the right name source-grounded original instances. Preserve that acquired instance through Carry, Align, Handover and Place even when it moves. Match the actual block bottom size to its sign before transfer; a historical top/middle/bottom route is not proof of the current size match. If acquisition reaches a different block, re-evaluate the sign association rather than inheriting the intended target. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.
