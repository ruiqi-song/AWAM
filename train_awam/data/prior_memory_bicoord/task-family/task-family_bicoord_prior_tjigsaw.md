---
id: task-family_bicoord_prior_tjigsaw
scope: task-family
suite: bicoord
regime: prior
task_id: jigsaw
task_language: Pick up the blocks that are outside the middle shape and put them into
  the middle shape, making sure the blocks inside form a complete 3x3 matrix.
confidence: verified
status: verified
---

# Task family memory

## Task definition

Pick up the blocks that are outside the middle shape and put them into the middle shape, making sure the blocks inside form a complete 3x3 matrix.

### Completion conditions

All nine pieces must occupy valid puzzle target positions at the target height. Inspect remaining displaced pieces rather than treating the last demonstrated placement as completion.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the block` — usage: object; reference arm(s): left, right; Primitive use: Hold, Place.
- `the central grid cell` — usage: reference; reference arm(s): reference-only.
- `the lower-middle grid cell` — usage: reference; reference arm(s): reference-only.
- `the middle-left grid cell` — usage: reference; reference arm(s): reference-only.
- `the outside block on the left` — usage: object; reference arm(s): left; Primitive use: Grasp.
- `the outside block on the right` — usage: object; reference arm(s): right; Primitive use: Grasp.
- `the upper-right grid cell` — usage: reference; reference arm(s): reference-only.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Pick up the blocks that are outside the middle shape and put them into the middle shape, making sure the blocks inside form a complete 3x3 matrix.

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

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

1. **Intent:** Pick up the outside block on the left with the left arm and pick up the outside block on the right with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the outside block on the left"},"right":{"primitive":"Grasp","object":"the outside block on the right"}}`
2. **Intent:** Place the block on the middle-left grid cell with the left arm and hold the block with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the block","reference":"the middle-left grid cell"},"right":{"primitive":"Hold","object":"the block","reference":"maintain control of the object"}}`
3. **Intent:** Pick up the outside block on the left with the left arm and hold the block with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the outside block on the left"},"right":{"primitive":"Hold","object":"the block","reference":"maintain control of the object"}}`
4. **Intent:** Pick up the outside block on the left with the left arm and place the block on the upper-right grid cell with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the outside block on the left"},"right":{"primitive":"Place","object":"the block","reference":"the upper-right grid cell"}}`
5. **Intent:** Place the block on the central grid cell with the left arm and pick up the outside block on the right with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the block","reference":"the central grid cell"},"right":{"primitive":"Grasp","object":"the outside block on the right"}}`
6. **Intent:** Place the block on the lower-middle grid cell with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","right":{"primitive":"Place","object":"the block","reference":"the lower-middle grid cell"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Preserve block and cell correspondence

Generic 'the block' refers to the instance currently controlled by that arm,
not a newly selected outside block or one already released into a cell. Keep
each observed block-to-cell placement separate from the pending cells. A later
occluded view does not by itself undo previously observed progress; direct
counter-evidence revises the affected placement rather than every earlier cell.
The named middle-left, central, upper-right and lower-middle destinations are
distinct reviewed references, not interchangeable aliases. Select an actual
supported object/reference composition. If a current Grasp is uncertain, retain
its responsibility instead of dropping that lane and assuming the peer's Place
will resolve it. A reset opens the selected hand and cannot restore a block or
repair an unfilled cell; reassess actual possession and the pending cell after
any necessary posture repair.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the reviewed expert corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Place:** right Place: the block relative to the lower-middle grid cell.
- **left Grasp + right Grasp:** left Grasp: the outside block on the left / right Grasp: the outside block on the right.
- **left Grasp + right Hold:** left Grasp: the outside block on the left / right Hold: the block relative to maintain control of the object.
- **left Grasp + right Place:** left Grasp: the outside block on the left / right Place: the block relative to the upper-right grid cell.
- **left Place + right Grasp:** left Place: the block relative to the central grid cell / right Grasp: the outside block on the right; left Place: the block relative to the middle-left grid cell / right Grasp: the outside block on the right.
- **left Place + right Hold:** left Place: the block relative to the middle-left grid cell / right Hold: the block relative to maintain control of the object.

## Primitive use preferences

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the outside block on the left with the left arm and pick up the outside block on the right with the right arm.”, prefer the supported complete composition: left Grasp the outside block on the left; right Grasp the outside block on the right. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the outside block on the left with the left arm and hold the block with the right arm.”, prefer the supported complete composition: left Grasp the outside block on the left; right Hold the block relative to maintain control of the object. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the outside block on the left with the left arm and place the block on the upper-right grid cell with the right arm.”, prefer the supported complete composition: left Grasp the outside block on the left; right Place the block relative to the upper-right grid cell. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the block on the central grid cell with the left arm and pick up the outside block on the right with the right arm.”, prefer the supported complete composition: left Place the block relative to the central grid cell; right Grasp the outside block on the right. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the outside block on the left.
- right arm: the outside block on the right.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Grasp only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Hold

#### Expert use preference

- For the source-method intent “Place the block on the middle-left grid cell with the left arm and hold the block with the right arm.”, prefer the supported complete composition: left Place the block relative to the middle-left grid cell; right Hold the block relative to maintain control of the object. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the outside block on the left with the left arm and hold the block with the right arm.”, prefer the supported complete composition: left Grasp the outside block on the left; right Hold the block relative to maintain control of the object. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- right arm: the block relative to maintain control of the object.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Hold only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Place

#### Expert use preference

- For the source-method intent “Place the block on the middle-left grid cell with the left arm and hold the block with the right arm.”, prefer the supported complete composition: left Place the block relative to the middle-left grid cell; right Hold the block relative to maintain control of the object. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the outside block on the left with the left arm and place the block on the upper-right grid cell with the right arm.”, prefer the supported complete composition: left Grasp the outside block on the left; right Place the block relative to the upper-right grid cell. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the block on the central grid cell with the left arm and pick up the outside block on the right with the right arm.”, prefer the supported complete composition: left Place the block relative to the central grid cell; right Grasp the outside block on the right. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the block on the lower-middle grid cell with the right arm.”, prefer the supported complete composition: right Place the block relative to the lower-middle grid cell. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the block relative to the central grid cell.
- left arm: the block relative to the middle-left grid cell.
- right arm: the block relative to the lower-middle grid cell.
- right arm: the block relative to the upper-right grid cell.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Place only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.
