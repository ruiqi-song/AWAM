---
id: task-family_bicoord_prior_thandover_block_with_bowls
scope: task-family
suite: bicoord
regime: prior
task_id: handover_block_with_bowls
task_language: Move the block from the current bowl into another bowl, then take the
  bowl with the block to the designated grey area.
confidence: verified
status: verified
---
# Task family memory

## Task definition

Move the block from the current bowl into another bowl, then take the bowl with the block to the designated grey area.

### Completion conditions

The receiving bowl must be at its designated gray target, and the block must be at that receiving bowl. A correctly placed empty bowl or a block left loose on the table is incomplete.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the bowl` — usage: object; reference arm(s): right; Primitive use: Place.
- `the bowl on the left` — usage: object; reference arm(s): left; Primitive use: Grasp.
- `the bowl on the right` — usage: object; reference arm(s): right; Primitive use: Grasp.
- `the designated gray area` — usage: reference; reference arm(s): reference-only.
- `the left bowl` — usage: object; reference arm(s): left; Primitive use: Pour.
- `the middle in the air` — usage: reference; reference arm(s): reference-only.
- `the right bowl` — usage: object, reference; reference arm(s): right; Primitive use: Carry.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Move the block from the current bowl into another bowl, then take the bowl with the block to the designated grey area.

### Object order preference

Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal.

### Conditional route experience

Before the transfer composition, ground the same red block in the source bowl and the actual receiving bowl opening in its transfer path. If the block is visibly on the table outside both bowls, that source no longer contains it: do not repeat Pour to transfer an absent block, nor place the empty receiving bowl as if transfer were done. Only select a repair with published ability and a physical effect that can re-establish containment. If none exists, report this concrete gap without inventing Grasp(block), calling unchanged Pour while explaining that it cannot work.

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

While the red block remains in the source left bowl, prefer the complete two-bowl route: paired bowl Grasp, left Pour together with right Carry of the receiving bowl into the middle air, then right Place of the block-containing receiving bowl at the designated gray area. Before transfer establish bowl control and a receiving approach that can catch the block. Keep both lanes during the coupled transfer. Source emptiness does not prove receiver containment. If the block spills onto the table, this route's prerequisite is lost and the published bowl bindings do not supply a loose-block recovery route; neither Recover nor empty-source Pour restores it.

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

1. **Intent:** Pick up the bowl on the left with the left arm and pick up the bowl on the right with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the bowl on the left"},"right":{"primitive":"Grasp","object":"the bowl on the right"}}`
2. **Intent:** Pour the block from the left bowl into the right bowl with the left arm while you move the right bowl to the middle in the air with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Pour","object":"the left bowl","reference":"the right bowl"},"right":{"primitive":"Carry","object":"the right bowl","reference":"the middle in the air"}}`
3. **Intent:** Place the bowl in the designated gray area with the right arm.
   **Source action:** `{"action":"execute_primitive","right":{"primitive":"Place","object":"the bowl","reference":"the designated gray area"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Label provenance and limitations

The receiving bowl must establish a useful catch position during the supported Pour/Carry composition; Hold maintains a relation that already exists and does not prove receipt. Track the original red block as contents separately from either bowl. A dropped block on the table is not a completed transfer, and placing an empty receiver does not repair it. Never invent Grasp(block) when only bowl roles are released.

Only train sources are included in this Family. Known native-failed recaptures are excluded from its historical route examples. Remaining routes may have unknown physical outcomes; source actions, labels and endpoints do not certify task success. Current observations override the historical route.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the released train-source corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Place:** right Place: the bowl relative to the designated gray area.
- **left Grasp + right Grasp:** left Grasp: the bowl on the left / right Grasp: the bowl on the right.
- **left Pour + right Carry:** left Pour: the left bowl relative to the right bowl / right Carry: the right bowl relative to the middle in the air.

## Primitive use preferences

### Carry

#### Expert use preference

- For the source-method intent “Pour the block from the left bowl into the right bowl with the left arm while you move the right bowl to the middle in the air with the right arm.”, prefer the supported complete composition: left Pour the left bowl relative to the right bowl; right Carry the right bowl relative to the middle in the air. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- right arm: the right bowl relative to the middle in the air.

The receiving bowl must establish a useful catch position during the supported Pour/Carry composition; Hold maintains a relation that already exists and does not prove receipt. Track the original red block as contents separately from either bowl. A dropped block on the table is not a completed transfer, and placing an empty receiver does not repair it. Never invent Grasp(block) when only bowl roles are released. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the bowl on the left with the left arm and pick up the bowl on the right with the right arm.”, prefer the supported complete composition: left Grasp the bowl on the left; right Grasp the bowl on the right. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the bowl on the left.
- right arm: the bowl on the right.

The receiving bowl must establish a useful catch position during the supported Pour/Carry composition; Hold maintains a relation that already exists and does not prove receipt. Track the original red block as contents separately from either bowl. A dropped block on the table is not a completed transfer, and placing an empty receiver does not repair it. Never invent Grasp(block) when only bowl roles are released. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Place

#### Expert use preference

- For the source-method intent “Place the bowl in the designated gray area with the right arm.”, prefer the supported complete composition: right Place the bowl relative to the designated gray area. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- right arm: the bowl relative to the designated gray area.

The receiving bowl must establish a useful catch position during the supported Pour/Carry composition; Hold maintains a relation that already exists and does not prove receipt. Track the original red block as contents separately from either bowl. A dropped block on the table is not a completed transfer, and placing an empty receiver does not repair it. Never invent Grasp(block) when only bowl roles are released. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Pour

#### Expert use preference

- For the source-method intent “Pour the block from the left bowl into the right bowl with the left arm while you move the right bowl to the middle in the air with the right arm.”, prefer the supported complete composition: left Pour the left bowl relative to the right bowl; right Carry the right bowl relative to the middle in the air. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the left bowl relative to the right bowl.

The receiving bowl must establish a useful catch position during the supported Pour/Carry composition; Hold maintains a relation that already exists and does not prove receipt. Track the original red block as contents separately from either bowl. A dropped block on the table is not a completed transfer, and placing an empty receiver does not repair it. Never invent Grasp(block) when only bowl roles are released. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.
