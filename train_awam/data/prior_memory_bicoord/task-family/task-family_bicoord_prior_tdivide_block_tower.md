---
id: task-family_bicoord_prior_tdivide_block_tower
scope: task-family
suite: bicoord
regime: prior
task_id: divide_block_tower
task_language: Divide the existing block tower into two smaller towers by color, without
  any tower collapsing.
confidence: verified
status: verified
---
# Task family memory

## Task definition

Divide the existing block tower into two smaller towers by color, without any tower collapsing.

### Completion conditions

All four blocks must be divided into their two matching-color target regions and form two two-block towers, each aligned above its same-color base. Both grippers must be open.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the block` — usage: object; reference arm(s): left, right; Primitive use: Place.
- `the first block` — usage: object, reference; reference arm(s): left, right; Primitive use: Grasp.
- `the fourth block` — usage: object; reference arm(s): left, right; Primitive use: Grasp.
- `the left outlined square` — usage: reference; reference arm(s): reference-only.
- `the right outlined square` — usage: reference; reference arm(s): reference-only.
- `the second block` — usage: object, reference; reference arm(s): left, right; Primitive use: Grasp.
- `the third block` — usage: object; reference arm(s): left, right; Primitive use: Grasp.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Divide the existing block tower into two smaller towers by color, without any tower collapsing.

### Object order preference

Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal.

### Conditional route experience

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

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

1. **Intent:** Pick up the second block with the left arm and pick up the first block with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the second block"},"right":{"primitive":"Grasp","object":"the first block"}}`
2. **Intent:** Place the block inside the left outlined square with the left arm and place the block inside the right outlined square with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the block","reference":"the left outlined square"},"right":{"primitive":"Place","object":"the block","reference":"the right outlined square"}}`
3. **Intent:** Pick up the fourth block with the left arm and pick up the third block with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the fourth block"},"right":{"primitive":"Grasp","object":"the third block"}}`
4. **Intent:** Place the block on top of the second block with the left arm and place the block on top of the first block with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the block","reference":"the second block"},"right":{"primitive":"Place","object":"the block","reference":"the first block"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Observable role grounding

At episode bootstrap, number the four tower blocks by their initial vertical
order: `the first block` is topmost, followed downward by `the second block`,
`the third block`, and the bottommost `the fourth block`. Record each block's
visible color and the visible outline color of each target square. Do not infer
a block-to-arm assignment from its historical number alone.

### Color-matched division strategy

The required invariant is two stable single-color towers. Match blocks to the
outlined square with the same visible color. First place one block of each
color in its matching square as the base; then place the remaining block of
that color on its same-color base. Assign the arm for a color from the current
left/right position of that color's target square and use the reviewed callable
composition that realizes that mapping. Preserve the resulting color-object-arm
binding through the episode. Task Family supplies the demonstrated
grasp/place structure, but any episode-specific arm assignment must not
override the current color correspondence.

### Label provenance and limitations

Preserve the original identities acquired in each round and the identity of each base deposited in its color-matched sign. Mirrored arm assignments do not rename first and second blocks. The second-round Place must target the actual same-color base, including corrected source references; do not swap references back to a fixed first-left/second-right template. Inspect the two stack/support relations and releases separately.

Only train sources are included in this Family. Known native-failed recaptures are excluded from its historical route examples. Remaining routes may have unknown physical outcomes; source actions, labels and endpoints do not certify task success. Current observations override the historical route.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the released train-source corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Grasp:** right Grasp: the first block; right Grasp: the fourth block.
- **right Place:** right Place: the block relative to the right outlined square; right Place: the block relative to the second block.
- **left Grasp:** left Grasp: the first block; left Grasp: the fourth block.
- **left Grasp + right Grasp:** left Grasp: the first block / right Grasp: the second block; left Grasp: the fourth block / right Grasp: the third block; left Grasp: the second block / right Grasp: the first block; left Grasp: the second block / right Grasp: the third block; left Grasp: the third block / right Grasp: the fourth block; left Grasp: the third block / right Grasp: the second block.
- **left Place:** left Place: the block relative to the first block; left Place: the block relative to the left outlined square.
- **left Place + right Place:** left Place: the block relative to the first block / right Place: the block relative to the second block; left Place: the block relative to the left outlined square / right Place: the block relative to the right outlined square; left Place: the block relative to the second block / right Place: the block relative to the first block.

## Primitive use preferences

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the second block with the left arm and pick up the first block with the right arm.”, prefer the supported complete composition: left Grasp the second block; right Grasp the first block. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the fourth block with the left arm and pick up the third block with the right arm.”, prefer the supported complete composition: left Grasp the fourth block; right Grasp the third block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the first block.
- left arm: the fourth block.
- left arm: the second block.
- left arm: the third block.
- right arm: the first block.
- right arm: the fourth block.
- right arm: the second block.
- right arm: the third block.

Preserve the original identities acquired in each round and the identity of each base deposited in its color-matched sign. Mirrored arm assignments do not rename first and second blocks. The second-round Place must target the actual same-color base, including corrected source references; do not swap references back to a fixed first-left/second-right template. Inspect the two stack/support relations and releases separately. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Place

#### Expert use preference

- For the source-method intent “Place the block inside the left outlined square with the left arm and place the block inside the right outlined square with the right arm.”, prefer the supported complete composition: left Place the block relative to the left outlined square; right Place the block relative to the right outlined square. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the block on top of the second block with the left arm and place the block on top of the first block with the right arm.”, prefer the supported complete composition: left Place the block relative to the second block; right Place the block relative to the first block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the block relative to the first block.
- left arm: the block relative to the left outlined square.
- left arm: the block relative to the second block.
- right arm: the block relative to the first block.
- right arm: the block relative to the right outlined square.
- right arm: the block relative to the second block.

Preserve the original identities acquired in each round and the identity of each base deposited in its color-matched sign. Mirrored arm assignments do not rename first and second blocks. The second-round Place must target the actual same-color base, including corrected source references; do not swap references back to a fixed first-left/second-right template. Inspect the two stack/support relations and releases separately. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.
