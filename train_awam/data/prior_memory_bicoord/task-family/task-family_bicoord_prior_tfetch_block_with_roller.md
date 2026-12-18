---
id: task-family_bicoord_prior_tfetch_block_with_roller
scope: task-family
suite: bicoord
regime: prior
task_id: fetch_block_with_roller
task_language: Use a stick to push the block under the table out of the under-table
  area, then pick up the block and place it stably on the table surface.
confidence: verified
status: verified
---

# Task family memory

## Task definition

Use a stick to push the block under the table out of the under-table area, then pick up the block and place it stably on the table surface.

### Completion conditions

The fetched block must reach the designated target on the elevated table surface, centered at that target rather than merely touching an edge of the tabletop. Extraction from beneath the table is progress, not the final goal.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `a clearance position away from the block` — usage: reference; reference arm(s): reference-only.
- `the block` — usage: object; reference arm(s): left, right; Primitive use: Grasp, Place, Push.
- `the roller` — usage: object; reference arm(s): right; Primitive use: Carry, Grasp.
- `the table surface` — usage: reference; reference arm(s): reference-only.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Use a stick to push the block under the table out of the under-table area, then pick up the block and place it stably on the table surface.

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

1. **Intent:** Pick up the roller with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","right":{"primitive":"Grasp","object":"the roller"}}`
2. **Intent:** Push the block out from under the table using the roller with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","right":{"primitive":"Push","object":"the block"}}`
3. **Intent:** Pick up the block with the left arm and move the roller toward a clearance position away from the block with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the block"},"right":{"primitive":"Carry","object":"the roller","reference":"a clearance position away from the block"}}`
4. **Intent:** Pick up the block with the left arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the block"}}`
5. **Intent:** Place the block on the table surface with the left arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the block","reference":"the table surface"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Identity through extraction and pickup

The target is the movable block initially beneath the elevated table. The
large table structure is the supporting scene structure and final destination,
not another instance of the block to acquire. Track the block as the roller
exposes it and the left arm acquires it; a newly visible color or its movement
out of the shadow does not make it an unrelated distractor. Generic 'the block'
continues to mean that same extracted object. Use the actual Head-grounded
instance and matching Wrist evidence, without replacing the target by the
table structure after a successful acquisition. Extraction and placement are
different relations: push only while extraction remains unmet and applicable;
placing the controlled extracted block on the tabletop resolves the final goal.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the reviewed expert corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Grasp:** right Grasp: the roller.
- **right Push:** right Push: the block.
- **left Grasp:** left Grasp: the block.
- **left Grasp + right Carry:** left Grasp: the block / right Carry: the roller relative to a clearance position away from the block.
- **left Place:** left Place: the block relative to the table surface.

## Primitive use preferences

### Carry

#### Expert use preference

- For the source-method intent “Pick up the block with the left arm and move the roller toward a clearance position away from the block with the right arm.”, prefer the supported complete composition: left Grasp the block; right Carry the roller relative to a clearance position away from the block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- right arm: the roller relative to a clearance position away from the block.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Carry only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the roller with the right arm.”, prefer the supported complete composition: right Grasp the roller. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the block with the left arm and move the roller toward a clearance position away from the block with the right arm.”, prefer the supported complete composition: left Grasp the block; right Carry the roller relative to a clearance position away from the block. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the block with the left arm.”, prefer the supported complete composition: left Grasp the block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the block.
- right arm: the roller.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Grasp only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Place

#### Expert use preference

- For the source-method intent “Place the block on the table surface with the left arm.”, prefer the supported complete composition: left Place the block relative to the table surface. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the block relative to the table surface.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Place only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Push

#### Expert use preference

- For the source-method intent “Push the block out from under the table using the roller with the right arm.”, prefer the supported complete composition: right Push the block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- right arm: the block.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Push only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.
