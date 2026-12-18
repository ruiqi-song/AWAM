---
id: task-family_bicoord_prior_tbuild_bridge
scope: task-family
suite: bicoord
regime: prior
task_id: build_bridge
task_language: Build a bridge using the given blocks, with two blue blocks exactly
  under both ends of the red rectangular prism.
confidence: verified
status: verified
---

# Task family memory

## Task definition

Build a bridge using the given blocks, with two blue blocks exactly under both ends of the red rectangular prism.

### Completion conditions

The red bridge block must span both blue supports at the required height, with the supports spaced beneath its two ends. One-sided support or a prism lying between the supports is insufficient.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the left blue block` — usage: object; reference arm(s): left; Primitive use: Grasp, Place.
- `the left support position` — usage: reference; reference arm(s): reference-only.
- `the red bridge block` — usage: object; reference arm(s): left, right; Primitive use: Grasp, Place.
- `the right blue block` — usage: object; reference arm(s): right; Primitive use: Grasp, Place.
- `the right support position` — usage: reference; reference arm(s): reference-only.
- `the two blue support blocks` — usage: reference; reference arm(s): reference-only.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Build a bridge using the given blocks, with two blue blocks exactly under both ends of the red rectangular prism.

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

1. **Intent:** Pick up the left blue block with the left arm and pick up the right blue block with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the left blue block"},"right":{"primitive":"Grasp","object":"the right blue block"}}`
2. **Intent:** Place the left blue block on the left support position with the left arm and place the right blue block on the right support position with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the left blue block","reference":"the left support position"},"right":{"primitive":"Place","object":"the right blue block","reference":"the right support position"}}`
3. **Intent:** Use both arms to pick up the red bridge block.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the red bridge block"},"right":{"primitive":"Grasp","object":"the red bridge block"}}`
4. **Intent:** Use both arms to place the red bridge block across the two blue support blocks, with one support under each end.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the red bridge block","reference":"the two blue support blocks"},"right":{"primitive":"Place","object":"the red bridge block","reference":"the two blue support blocks"}}`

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

- **left Grasp + right Grasp:** left Grasp: the left blue block / right Grasp: the right blue block; left Grasp: the red bridge block / right Grasp: the red bridge block.
- **left Place + right Place:** left Place: the left blue block relative to the left support position / right Place: the right blue block relative to the right support position; left Place: the red bridge block relative to the two blue support blocks / right Place: the red bridge block relative to the two blue support blocks.

## Primitive use preferences

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the left blue block with the left arm and pick up the right blue block with the right arm.”, prefer the supported complete composition: left Grasp the left blue block; right Grasp the right blue block. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Use both arms to pick up the red bridge block.”, prefer the supported complete composition: left Grasp the red bridge block; right Grasp the red bridge block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the left blue block.
- left arm: the red bridge block.
- right arm: the red bridge block.
- right arm: the right blue block.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Grasp only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Place

#### Expert use preference

- For the source-method intent “Place the left blue block on the left support position with the left arm and place the right blue block on the right support position with the right arm.”, prefer the supported complete composition: left Place the left blue block relative to the left support position; right Place the right blue block relative to the right support position. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Use both arms to place the red bridge block across the two blue support blocks, with one support under each end.”, prefer the supported complete composition: left Place the red bridge block relative to the two blue support blocks; right Place the red bridge block relative to the two blue support blocks. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the left blue block relative to the left support position.
- left arm: the red bridge block relative to the two blue support blocks.
- right arm: the red bridge block relative to the two blue support blocks.
- right arm: the right blue block relative to the right support position.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Place only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.
