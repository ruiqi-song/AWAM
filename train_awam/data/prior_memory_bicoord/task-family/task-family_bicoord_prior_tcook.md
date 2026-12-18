---
id: task-family_bicoord_prior_tcook
scope: task-family
suite: bicoord
regime: prior
task_id: cook
task_language: Put the bread in the skillet to heat it, then pour the warmed bread
  onto the plate.
confidence: verified
status: verified
---
# Task family memory

## Task definition

Put the bread in the skillet to heat it, then pour the warmed bread onto the plate.

### Completion conditions

Both original pieces of bread must end at the plate. The skillet transfer and shaking are historical preparation, not proof that either piece reached the plate. Track both pieces separately.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `keep still` — usage: reference; reference arm(s): reference-only.
- `the first piece of bread` — usage: object; reference arm(s): left; Primitive use: Grasp, Place.
- `the plate` — usage: reference; reference arm(s): reference-only.
- `the red square` — usage: reference; reference arm(s): reference-only.
- `the second piece of bread` — usage: object; reference arm(s): left; Primitive use: Grasp, Place.
- `the skillet` — usage: object, reference; reference arm(s): right; Primitive use: Carry, Grasp, Hold, Pour, Shake.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Put the bread in the skillet to heat it, then pour the warmed bread onto the plate.

### Object order preference

Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal.

### Conditional route experience

Use a scene-applicable source-released expert-prior route below as solution guidance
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

1. **Intent:** Pick up the first piece of bread with the left arm and pick up the skillet with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the first piece of bread"},"right":{"primitive":"Grasp","object":"the skillet"}}`
2. **Intent:** Place the first piece of bread into the skillet with the left arm and move the skillet above the red square with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the first piece of bread","reference":"the skillet"},"right":{"primitive":"Carry","object":"the skillet","reference":"the red square"}}`
3. **Intent:** Pick up the second piece of bread with the left arm while you hold the skillet with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the second piece of bread"},"right":{"primitive":"Hold","object":"the skillet","reference":"keep still"}}`
4. **Intent:** Place the second piece of bread into the skillet with the left arm while you hold the skillet with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the second piece of bread","reference":"the skillet"},"right":{"primitive":"Hold","object":"the skillet","reference":"keep still"}}`
5. **Intent:** Hold the skillet with the right arm.
   **Source action:** `{"action":"execute_primitive","right":{"primitive":"Hold","object":"the skillet","reference":"keep still"}}`
6. **Intent:** Shake the skillet with the right arm and oscillate it up and down while retaining control.
   **Source action:** `{"action":"execute_primitive","right":{"primitive":"Shake","object":"the skillet"}}`
7. **Intent:** Pour the breads from the skillet into the plate with the right arm.
   **Source action:** `{"action":"execute_primitive","right":{"primitive":"Pour","object":"the skillet","reference":"the plate"}}`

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

These are task-level lane compositions observed in the released train-source corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Hold:** right Hold: the skillet relative to keep still.
- **right Pour:** right Pour: the skillet relative to the plate.
- **right Shake:** right Shake: the skillet.
- **left Grasp + right Grasp:** left Grasp: the first piece of bread / right Grasp: the skillet.
- **left Grasp + right Hold:** left Grasp: the second piece of bread / right Hold: the skillet relative to keep still.
- **left Place + right Carry:** left Place: the first piece of bread relative to the skillet / right Carry: the skillet relative to the red square.
- **left Place + right Hold:** left Place: the second piece of bread relative to the skillet / right Hold: the skillet relative to keep still.

## Primitive use preferences

### Carry

#### Expert use preference

- For the source-method intent “Place the first piece of bread into the skillet with the left arm and move the skillet above the red square with the right arm.”, prefer the supported complete composition: left Place the first piece of bread relative to the skillet; right Carry the skillet relative to the red square. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- right arm: the skillet relative to the red square.

For the skillet, the red square is the source-described intermediate heating region, not the final bread destination. Preserve its orientation and containment while the food lane performs its supported action. Arrival near that region does not establish that either bread piece is inside. Continue the paired preparation only while both lanes' object ownership and clearance remain applicable.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the first piece of bread with the left arm and pick up the skillet with the right arm.”, prefer the supported complete composition: left Grasp the first piece of bread; right Grasp the skillet. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the second piece of bread with the left arm while you hold the skillet with the right arm.”, prefer the supported complete composition: left Grasp the second piece of bread; right Hold the skillet relative to keep still. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- left arm: the first piece of bread.
- left arm: the second piece of bread.
- right arm: the skillet.

Acquire the currently grounded bread piece with the supported food-handling lane and the skillet with its supported handling lane. The first and second bread roles identify distinct original pieces. Inspect each matching Wrist separately; skillet control does not establish bread control. After releasing a piece into the skillet, preserve that piece's identity instead of renumbering the remaining bread by proximity. A lost piece needs supported reacquisition before another Place of that piece.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Hold

#### Expert use preference

- For the source-method intent “Pick up the second piece of bread with the left arm while you hold the skillet with the right arm.”, prefer the supported complete composition: left Grasp the second piece of bread; right Hold the skillet relative to keep still. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the second piece of bread into the skillet with the left arm while you hold the skillet with the right arm.”, prefer the supported complete composition: left Place the second piece of bread relative to the skillet; right Hold the skillet relative to keep still. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Hold the skillet with the right arm.”, prefer the supported complete composition: right Hold the skillet relative to keep still. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- right arm: the skillet relative to keep still.

The skillet-holding lane maintains its current useful support while the other lane acquires or places bread. The role keep still describes maintenance, not a new target location. End or replace this maintenance when the concurrent requirement is resolved and a supported next operation applies; neither a fixed number of chunks nor a stationary skillet proves heating or task success.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Place

#### Expert use preference

- For the source-method intent “Place the first piece of bread into the skillet with the left arm and move the skillet above the red square with the right arm.”, prefer the supported complete composition: left Place the first piece of bread relative to the skillet; right Carry the skillet relative to the red square. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the second piece of bread into the skillet with the left arm while you hold the skillet with the right arm.”, prefer the supported complete composition: left Place the second piece of bread relative to the skillet; right Hold the skillet relative to keep still. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- left arm: the first piece of bread relative to the skillet.
- left arm: the second piece of bread relative to the skillet.

The requested receiver for each bread piece is the skillet, not the plate. The supported left Place / right Carry or Hold pair coordinates bread insertion with skillet positioning or support; do not discard the skillet lane just because the food lane is moving. Inspect whether the same bread piece entered and remained in the skillet after food-gripper release. A closed food gripper over the skillet is not a completed placement. Judge each piece separately and avoid counting the first piece twice.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Pour

#### Expert use preference

- For the source-method intent “Pour the breads from the skillet into the plate with the right arm.”, prefer the supported complete composition: right Pour the skillet relative to the plate. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- right arm: the skillet relative to the plate.

The skillet is the source and the plate is the receiver; the transferred contents are the same two original bread pieces. Keep the plate under the actual transfer path while retaining skillet control. Judge transfer from the bread locations, not skillet tilt alone. A piece still in the skillet or outside the plate remains unresolved; do not repeat Grasp/Place of an already transferred piece or mark the second piece complete from the first one's motion.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Shake

#### Expert use preference

- For the source-method intent “Shake the skillet with the right arm and oscillate it up and down while retaining control.”, prefer the supported complete composition: right Shake the skillet. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- right arm: the skillet.

Apply to the controlled skillet, preserving both bread identities and containment. Look for actual controlled up-and-down oscillation and the resulting scene state, not merely one directional movement or a successful dispatch. The source gives no independently observable temperature threshold: do not infer measured heating from a fixed shake count. If control is lost or bread spills, repair that discrepancy before treating further shaking as progress.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.
