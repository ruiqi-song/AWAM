---
id: task-family_bicoord_prior_tplace_plate_and_cup
scope: task-family
suite: bicoord
regime: prior
task_id: place_plate_and_cup
task_language: Transfer the plates and cups to the specified grey region, placing
  the cups atop the plates.
confidence: verified
status: verified
---

# Task family memory

## Task definition

Transfer the plates and cups to the specified grey region, placing the cups atop the plates.

### Completion conditions

Both original plate/cup pairs must reach their respective gray target regions, and both grippers must be open. Preserve each pair and its target identity across the second pair's generic plate/cup wording; one completed pair is insufficient. The native check uses each object's horizontal position, so a plausible overlap alone does not establish acceptance.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the cup` — usage: object; reference arm(s): right; Primitive use: Grasp, Place.
- `the gray area` — usage: reference; reference arm(s): reference-only.
- `the lower-left plate` — usage: reference; reference arm(s): reference-only.
- `the other cup` — usage: object; reference arm(s): right; Primitive use: Grasp.
- `the other plate` — usage: object; reference arm(s): left; Primitive use: Grasp.
- `the plate` — usage: object; reference arm(s): left; Primitive use: Grasp, Place.
- `the upper-left plate` — usage: reference; reference arm(s): reference-only.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Transfer the plates and cups to the specified grey region, placing the cups atop the plates.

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

1. **Intent:** Pick up the plate with the left arm and pick up the cup with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the plate"},"right":{"primitive":"Grasp","object":"the cup"}}`
2. **Intent:** Place the plate on the gray area with the left arm and place the cup on the plate with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the plate","reference":"the gray area"},"right":{"primitive":"Place","object":"the cup","reference":"the lower-left plate"}}`
3. **Intent:** Place the plate on the gray area with the left arm while you place the cup on the plate with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the plate","reference":"the gray area"},"right":{"primitive":"Place","object":"the cup","reference":"the lower-left plate"}}`
4. **Intent:** Pick up the other plate with the left arm and pick up the other cup with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the other plate"},"right":{"primitive":"Grasp","object":"the other cup"}}`
5. **Intent:** Place the plate on the gray area with the left arm and place the cup on the plate with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the plate","reference":"the gray area"},"right":{"primitive":"Place","object":"the cup","reference":"the upper-left plate"}}`
   **Role continuity:** `{"the plate":"the other plate acquired in the immediately preceding demonstrated Grasp","the cup":"the other cup acquired in the immediately preceding demonstrated Grasp"}`
6. **Intent:** Place the plate on the gray area with the left arm while you place the cup on the plate with the right arm.
   **Reviewed action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the plate","reference":"the gray area"},"right":{"primitive":"Place","object":"the cup","reference":"the upper-left plate"}}`
   **Role continuity:** `{"the plate":"the other plate acquired in the immediately preceding demonstrated Grasp","the cup":"the other cup acquired in the immediately preceding demonstrated Grasp"}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Pair identity and repair

The native score is gated by both grippers being open; a zero score alone does
not locate which pair is wrong. Keep the two pair-target identities grounded
from their initial locations and observed manipulation history. Check each
plate and its own cup against that pair's designated gray region, rather than
renaming the nearest cup as the remaining cup. A released first pair can remain
protected while acquiring the second; do not direct the second-pair lane back
to a first-pair object merely because it is easier to reach.

Treat each plate and its cup as one episode-local pair. The first demonstrated
pair remains current until both visible relations hold: its plate is settled in
the grey region and its cup is settled on that same plate. If one lane loses
control, preserve or continue the other lane's current demonstrated action and
reacquire the lost member of the same pair with the adjacent reviewed Grasp.
Reset or a changed image position does not rename the current plate/cup as the
`other` pair and does not justify entering the next pair.

Ground `the other plate` and `the other cup` only after the first pair's two
relations are established. In the later demonstrated Place phases, generic
catalog arguments `the plate` and `the cup` retain the identities of the other
plate and other cup acquired by the immediately preceding demonstrated Grasp;
they do not refer back to the first pair or to whichever same-class object is
currently most salient.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the reviewed expert corpus. They summarize available solution building blocks rather than prescribe their order:

- **left Grasp + right Grasp:** left Grasp: the other plate / right Grasp: the other cup; left Grasp: the plate / right Grasp: the cup.
- **left Place + right Place:** left Place: the plate relative to the gray area / right Place: the cup relative to the lower-left plate; left Place: the plate relative to the gray area / right Place: the cup relative to the upper-left plate.

## Primitive use preferences

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the plate with the left arm and pick up the cup with the right arm.”, prefer the supported complete composition: left Grasp the plate; right Grasp the cup. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Pick up the other plate with the left arm and pick up the other cup with the right arm.”, prefer the supported complete composition: left Grasp the other plate; right Grasp the other cup. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the other plate.
- left arm: the plate.
- right arm: the cup.
- right arm: the other cup.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Grasp only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.

### Place

#### Expert use preference

- For the source-method intent “Place the plate on the gray area with the left arm and place the cup on the plate with the right arm.”, prefer the supported complete composition: left Place the plate relative to the gray area; right Place the cup relative to the lower-left plate. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the plate on the gray area with the left arm while you place the cup on the plate with the right arm.”, prefer the supported complete composition: left Place the plate relative to the gray area; right Place the cup relative to the lower-left plate. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the plate on the gray area with the left arm and place the cup on the plate with the right arm.”, prefer the supported complete composition: left Place the plate relative to the gray area; right Place the cup relative to the upper-left plate. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the plate on the gray area with the left arm while you place the cup on the plate with the right arm.”, prefer the supported complete composition: left Place the plate relative to the gray area; right Place the cup relative to the upper-left plate. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the plate relative to the gray area.
- right arm: the cup relative to the lower-left plate.
- right arm: the cup relative to the upper-left plate.

These roles describe reviewed task applicability, not current completion. Ground the same roles in the current Head view and judge Place only with its Global Primitive definition. Preserve each active arm's role independently when evidence is asymmetric.
