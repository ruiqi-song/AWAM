---
id: task-family_bicoord_prior_tput_objects_cabinet
scope: task-family
suite: bicoord
regime: prior
task_id: put_objects_cabinet
task_language: Open the cabinet, put all specified objects into it, then close the
  cabinet.
confidence: verified
status: verified
---
# Task family memory

## Task definition

Open the cabinet, put all specified objects into it, then close the cabinet.

### Completion conditions

Both original objects must reach the interior target region of the cabinet and the cabinet must be returned to its original closed position. Opening the cabinet or placing only one object is incomplete.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `keep still` — usage: reference; reference arm(s): reference-only.
- `the cabinet` — usage: reference; reference arm(s): reference-only.
- `the cabinet handle` — usage: object; reference arm(s): right; Primitive use: Grasp, Hold, Pull, Push.
- `the first object` — usage: object; reference arm(s): left; Primitive use: Grasp, Place.
- `the second object` — usage: object; reference arm(s): left; Primitive use: Grasp, Place.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Open the cabinet, put all specified objects into it, then close the cabinet.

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

1. **Intent:** Pick up the first object with the left arm and pick up the cabinet handle with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the first object"},"right":{"primitive":"Grasp","object":"the cabinet handle"}}`
2. **Intent:** Place the first object into the cabinet with the left arm and pull the cabinet handle to open the cabinet with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the first object","reference":"the cabinet"},"right":{"primitive":"Pull","object":"the cabinet handle"}}`
3. **Intent:** Place the first object into the cabinet with the left arm while you hold the cabinet handle with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the first object","reference":"the cabinet"},"right":{"primitive":"Hold","object":"the cabinet handle","reference":"keep still"}}`
4. **Intent:** Pick up the second object with the left arm while you hold the cabinet handle with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the second object"},"right":{"primitive":"Hold","object":"the cabinet handle","reference":"keep still"}}`
5. **Intent:** Place the second object into the cabinet with the left arm while you hold the cabinet handle with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the second object","reference":"the cabinet"},"right":{"primitive":"Hold","object":"the cabinet handle","reference":"keep still"}}`
6. **Intent:** Hold the cabinet handle with the right arm.
   **Source action:** `{"action":"execute_primitive","right":{"primitive":"Hold","object":"the cabinet handle","reference":"keep still"}}`
7. **Intent:** Push the cabinet handle to close the cabinet with the right arm.
   **Source action:** `{"action":"execute_primitive","right":{"primitive":"Push","object":"the cabinet handle"}}`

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

- **right Hold:** right Hold: the cabinet handle relative to keep still.
- **right Push:** right Push: the cabinet handle.
- **left Grasp + right Grasp:** left Grasp: the first object / right Grasp: the cabinet handle.
- **left Grasp + right Hold:** left Grasp: the second object / right Hold: the cabinet handle relative to keep still.
- **left Place + right Hold:** left Place: the first object relative to the cabinet / right Hold: the cabinet handle relative to keep still; left Place: the second object relative to the cabinet / right Hold: the cabinet handle relative to keep still.
- **left Place + right Pull:** left Place: the first object relative to the cabinet / right Pull: the cabinet handle.

## Primitive use preferences

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the first object with the left arm and pick up the cabinet handle with the right arm.”, prefer the supported complete composition: left Grasp the first object; right Grasp the cabinet handle. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the second object with the left arm while you hold the cabinet handle with the right arm.”, prefer the supported complete composition: left Grasp the second object; right Hold the cabinet handle relative to keep still. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- left arm: the first object.
- left arm: the second object.
- right arm: the cabinet handle.

Ground the two original objects and the cabinet handle separately. The supported pair assigns one lane to the current object and the peer to the handle; the second object must remain distinct after the first is inserted. Check object control and handle control independently. An open cabinet alone does not establish a grasp of its handle or of an object.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Hold

#### Expert use preference

- For the source-method intent “Place the first object into the cabinet with the left arm while you hold the cabinet handle with the right arm.”, prefer the supported complete composition: left Place the first object relative to the cabinet; right Hold the cabinet handle relative to keep still. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the second object with the left arm while you hold the cabinet handle with the right arm.”, prefer the supported complete composition: left Grasp the second object; right Hold the cabinet handle relative to keep still. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the second object into the cabinet with the left arm while you hold the cabinet handle with the right arm.”, prefer the supported complete composition: left Place the second object relative to the cabinet; right Hold the cabinet handle relative to keep still. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Hold the cabinet handle with the right arm.”, prefer the supported complete composition: right Hold the cabinet handle relative to keep still. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- right arm: the cabinet handle relative to keep still.

Maintain the handle and the useful open access while the object-handling lane acquires or places an object. keep still is a maintenance relation, not an instruction to reclose the cabinet. Reassess visible access after each concurrent action; if the cabinet drifts closed, repeating object Place without restoring supported access is not a repair.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Place

#### Expert use preference

- For the source-method intent “Place the first object into the cabinet with the left arm and pull the cabinet handle to open the cabinet with the right arm.”, prefer the supported complete composition: left Place the first object relative to the cabinet; right Pull the cabinet handle. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the first object into the cabinet with the left arm while you hold the cabinet handle with the right arm.”, prefer the supported complete composition: left Place the first object relative to the cabinet; right Hold the cabinet handle relative to keep still. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the second object into the cabinet with the left arm while you hold the cabinet handle with the right arm.”, prefer the supported complete composition: left Place the second object relative to the cabinet; right Hold the cabinet handle relative to keep still. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- left arm: the first object relative to the cabinet.
- left arm: the second object relative to the cabinet.

Use the same controlled object and the cabinet interior as receiver. Preserve the supported peer Pull/Hold responsibility when it provides access. Check entry clearance, actual containment and release of that object; contact with the cabinet front or a gripper near the opening is insufficient. Account for both original objects separately. After losing object control outside the interior, reacquire through a supported role rather than repeating placement with an empty gripper.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Pull

#### Expert use preference

- For the source-method intent “Place the first object into the cabinet with the left arm and pull the cabinet handle to open the cabinet with the right arm.”, prefer the supported complete composition: left Place the first object relative to the cabinet; right Pull the cabinet handle. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- right arm: the cabinet handle.

The cabinet-handle lane opens the actual cabinet while retaining the required interface. In a supported object Place / handle Pull pair, the object lane may perform coordinated approach or clearance as opening progresses; do not replace the pair with an invented action sequence. Judge opening from visible cabinet displacement and usable access to its interior, not arm travel alone. Object insertion must not be assumed while the entry remains occluded or obstructed.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.

### Push

#### Expert use preference

- For the source-method intent “Push the cabinet handle to close the cabinet with the right arm.”, prefer the supported complete composition: right Push the cabinet handle. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The released train-source reference uses this Primitive with these task roles:

- right arm: the cabinet handle.

The handle lane returns the cabinet toward its original closed relation. Before closing, inspect that both objects are inside and the inserting hand is clear of the moving cabinet. Judge closure from the cabinet's visible relation to its initial state, not a push count or gripper release. If an object obstructs closure, preserve its identity and repair the obstruction rather than pushing repeatedly. The native environment alone reports final acceptance.

Apply the Global Primitive boundary; these are task-specific use and repair conditions, not additional callable actions or a fixed transition count.
