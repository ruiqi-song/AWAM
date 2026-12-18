---
id: task-family_bicoord_prior_tbuild_tower_with_blocks
scope: task-family
suite: bicoord
regime: prior
task_id: build_tower_with_blocks
task_language: Build a tower using three blocks, with the smaller blocks positioned
  above the larger ones.
confidence: verified
status: verified
---

# Task family memory

## Task definition

Build a tower using three blocks, with the smaller blocks positioned above the larger ones.

### Completion conditions

Build the size-ordered tower: large at the bottom, middle above large, small above middle. Both adjacent pairs must be horizontally aligned and vertically separated as stacked blocks. Both grippers must be open. Preserve the original size identities even when viewpoint changes.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the large block` — usage: object, reference; reference arm(s): left, right; Primitive use: Grasp, Place.
- `the middle block` — usage: object, reference; reference arm(s): left, right; Primitive use: Grasp, Hold, Place.
- `the small block` — usage: object; reference arm(s): left, right; Primitive use: Grasp, Hold, Place.
- `the tower base` — usage: reference; reference arm(s): reference-only.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Build a tower using three blocks, with the smaller blocks positioned above the larger ones.

### Object order preference

Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal.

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

#### Layout-conditioned expert solution

First identify large, middle and small by size in Head, and locate the single block on one side versus the two on the other. The native expert uses different coordinated solutions for these layouts; the generic backbone below is only one of them:

- **Middle block alone on one side:** acquire large and middle together with their same-side arms. Place large while maintaining middle; then the large-block arm acquires small while the other places middle on large. Finally place small on middle. For large and small on the left and middle on the right, this is left Grasp large + right Grasp middle, left Place large + right Hold middle, then left Grasp small + right Place middle.
- **Large block alone on one side:** acquire large and middle together with same-side arms; place large while maintaining middle, then place middle on large and acquire/place small using the arm on the two-block side.
- **Small block alone on one side:** acquire and place large with the two-block-side arm, then acquire middle and small together with their same-side arms; place middle while preserving small, then place small on middle.

Select by currently grounded layout, not by which branch is listed first. Retain useful demonstrated bimanual responsibilities instead of dropping an available lane merely because only one object is needed for the next placement. Continue and repair according to observed control; these descriptions are task experience, not an enforced runtime successor chain.

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

1. **Intent:** Pick up the large block with the left arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the large block"}}`
2. **Intent:** Place the large block on the tower base with the left arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the large block","reference":"the tower base"}}`
3. **Intent:** Pick up the middle block with the left arm and pick up the small block with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the middle block"},"right":{"primitive":"Grasp","object":"the small block"}}`
4. **Intent:** Pick up the middle block with the left arm and hold the small block with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the middle block"},"right":{"primitive":"Hold","object":"the small block","reference":"maintain the required hold"}}`
5. **Intent:** Place the middle block on the large block with the left arm and hold the small block with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the middle block","reference":"the large block"},"right":{"primitive":"Hold","object":"the small block","reference":"maintain the required hold"}}`
6. **Intent:** Place the small block on the middle block with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","right":{"primitive":"Place","object":"the small block","reference":"the middle block"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Scene-grounded arm assignment

The reference episode's left/right labels are examples, not the arm assignment
for the current layout. At episode bootstrap, use Head to locate the large,
middle and small blocks and choose a reviewed bimanual composition whose arms
are geometrically applicable to those current locations. Same-side reach is a
useful preference when it is clear, but not a universal rule: current arm
occupancy, the paired lane and the adjacent reviewed composition may justify a
cross-arm assignment. Once selected, preserve each role-object identity unless
direct observation shows that the assignment is inapplicable or control was
lost.

After every call, compare the new Head view with the preceding Head view for
each active lane. Evidence of execution includes the requested gripper moving
toward the same grounded block, the block moving with that gripper, or the
requested placement relation visibly improving. If one requested arm has no
task-relevant response while the other lane progresses or remains established,
do not mechanically repeat the unchanged assignment. Keep the intended block
relation fixed and use the smallest reviewed composition that transfers that
responsibility to the other applicable arm, or another expert-supported
Primitive that restores progress. This is an observation-triggered local
repair, not a fixed left/right rule, recipe cursor or permission to invent a
new route.

### Tower completion and release

Task completion requires both adjacent support relations: the middle block is
stably above the large block and the small block is stably above the middle
block. It also requires both grippers to be open and clear of the tower. A
visually complete stack with either gripper still closed is not complete.

If the two support relations appear established but one lane remains closed,
preserve the tower and use the smallest applicable reviewed Place composition
for that lane to finish release and clearance. Do not append Reset as a routine
final action: it moves both arms and can disturb established support relations.
This is a task-specific goal condition, not a Global Place redefinition or a
mandatory final recipe state.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the reviewed expert corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Grasp:** right Grasp: the large block; right Grasp: the small block.
- **right Place:** right Place: the large block relative to the tower base; right Place: the middle block relative to the large block; right Place: the small block relative to the middle block.
- **left Grasp:** left Grasp: the large block; left Grasp: the small block.
- **left Grasp + right Grasp:** left Grasp: the large block / right Grasp: the middle block; left Grasp: the middle block / right Grasp: the large block; left Grasp: the middle block / right Grasp: the small block; left Grasp: the small block / right Grasp: the middle block.
- **left Grasp + right Hold:** left Grasp: the large block / right Hold: the middle block relative to maintain the required hold; left Grasp: the middle block / right Hold: the small block relative to maintain the required hold.
- **left Grasp + right Place:** left Grasp: the middle block / right Place: the large block relative to the tower base; left Grasp: the small block / right Place: the middle block relative to the large block.
- **left Hold + right Grasp:** left Hold: the middle block relative to maintain the required hold / right Grasp: the large block.
- **left Hold + right Place:** left Hold: the middle block relative to maintain the required hold / right Place: the large block relative to the tower base; left Hold: the small block relative to maintain the required hold / right Place: the middle block relative to the large block.
- **left Place:** left Place: the large block relative to the tower base; left Place: the middle block relative to the large block; left Place: the small block relative to the middle block.
- **left Place + right Grasp:** left Place: the middle block relative to the large block / right Grasp: the small block.
- **left Place + right Hold:** left Place: the large block relative to the tower base / right Hold: the middle block relative to maintain the required hold; left Place: the middle block relative to the large block / right Hold: the small block relative to maintain the required hold.

## Primitive use preferences

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the large block with the left arm.”, prefer the supported complete composition: left Grasp the large block. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the middle block with the left arm and pick up the small block with the right arm.”, prefer the supported complete composition: left Grasp the middle block; right Grasp the small block. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the middle block with the left arm and hold the small block with the right arm.”, prefer the supported complete composition: left Grasp the middle block; right Hold the small block relative to maintain the required hold. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the large block.
- left arm: the middle block.
- left arm: the small block.
- right arm: the large block.
- right arm: the middle block.
- right arm: the small block.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Grasp only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Hold

#### Expert use preference

- For the source-method intent “Pick up the middle block with the left arm and hold the small block with the right arm.”, prefer the supported complete composition: left Grasp the middle block; right Hold the small block relative to maintain the required hold. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the middle block on the large block with the left arm and hold the small block with the right arm.”, prefer the supported complete composition: left Place the middle block relative to the large block; right Hold the small block relative to maintain the required hold. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the middle block relative to maintain the required hold.
- left arm: the small block relative to maintain the required hold.
- right arm: the middle block relative to maintain the required hold.
- right arm: the small block relative to maintain the required hold.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Hold only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Place

#### Expert use preference

- For the source-method intent “Place the large block on the tower base with the left arm.”, prefer the supported complete composition: left Place the large block relative to the tower base. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the middle block on the large block with the left arm and hold the small block with the right arm.”, prefer the supported complete composition: left Place the middle block relative to the large block; right Hold the small block relative to maintain the required hold. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the small block on the middle block with the right arm.”, prefer the supported complete composition: right Place the small block relative to the middle block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the large block relative to the tower base.
- left arm: the middle block relative to the large block.
- left arm: the small block relative to the middle block.
- right arm: the large block relative to the tower base.
- right arm: the middle block relative to the large block.
- right arm: the small block relative to the middle block.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Place only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.
