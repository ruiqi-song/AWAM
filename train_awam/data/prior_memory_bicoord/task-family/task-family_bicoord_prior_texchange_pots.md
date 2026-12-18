---
id: task-family_bicoord_prior_texchange_pots
scope: task-family
suite: bicoord
regime: prior
task_id: exchange_pots
task_language: Swap the placement locations of the two target pots, making sure each
  ends up exactly at the other's original position without damage.
confidence: verified
status: verified
---
# Task family memory

## Task definition

Swap the placement locations of the two target pots, making sure each ends up exactly at the other's original position without damage.

### Completion conditions

Both original pots must reach the other original pot's initial occupied XY region; preserve identities through temporary relocation.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the initial place of the first pot` — usage: reference; reference arm(s): reference-only.
- `the initial place of the other pot` — usage: reference; reference arm(s): reference-only.
- `the pot above` — usage: object; reference arm(s): left, right; Primitive use: Grasp, Place.
- `the pot on the left` — usage: object; reference arm(s): left, right; Primitive use: Grasp, Place.
- `the pot on the right` — usage: object; reference arm(s): left, right; Primitive use: Grasp, Place.
- `the temporary area on the right` — usage: reference; reference arm(s): reference-only.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Swap the placement locations of the two target pots, making sure each ends up exactly at the other's original position without damage.

### Object order preference

Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal.

### Conditional route experience

Keep each original pot and original occupied region separate from current location aliases. During the selected paired-pot route, a switch to a standalone lane requires current evidence that the same pot no longer depends on paired support. Do not treat an empty idle arm as proof the remaining hand has the pot. A temporary deposit does not discharge either final exchanged destination. After contradictory observations, revise only the specific pot/region relation with stated evidence; do not alternate original identities to fit the next source row.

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

For the source two-pot layout, prefer the complete paired-pot swap: both hands acquire original pot A, deposit A in the right temporary region, acquire original pot B, deliver B to A's original region, reacquire A at the temporary region and deliver A to B's original region. Keep the paired support responsibility through each shared-pot transport. A standalone Grasp/Place in the catalog does not establish that one hand can safely perform this shared-pot route. Departure needs actual one-hand control and a physically applicable published full alternative. Keep both initial regions anchored; release in a temporary region never completes the final swap.

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

1. **Intent:** Use both arms to pick up the pot on the left.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the pot on the left"},"right":{"primitive":"Grasp","object":"the pot on the left"}}`
2. **Intent:** Use both arms to place the pot on the left at the temporary area on the right.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the pot on the left","reference":"the temporary area on the right"},"right":{"primitive":"Place","object":"the pot on the left","reference":"the temporary area on the right"}}`
3. **Intent:** Use both arms to pick up the pot above.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the pot above"},"right":{"primitive":"Grasp","object":"the pot above"}}`
4. **Intent:** Use both arms to place the pot above at the initial place of the first pot.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the pot above","reference":"the initial place of the first pot"},"right":{"primitive":"Place","object":"the pot above","reference":"the initial place of the first pot"}}`
5. **Intent:** Use both arms to pick up the pot on the right.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the pot on the right"},"right":{"primitive":"Grasp","object":"the pot on the right"}}`
6. **Intent:** Use both arms to place the pot on the right at the initial place of the other pot.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the pot on the right","reference":"the initial place of the other pot"},"right":{"primitive":"Place","object":"the pot on the right","reference":"the initial place of the other pot"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Label provenance and limitations

Anchor both original occupied regions in the initial Head observation. The pot originally on the left, temporarily placed to the right and later reacquired there is one original instance; pot above denotes the other original pot. Current left/right descriptions do not redefine original identity or the initial target regions. Preserve the paired lanes for a shared pot, and check actual control before transport. A source trajectory with unverified or failed recapture is not current success evidence.

Only train sources are included in this Family. Known native-failed recaptures are excluded from its historical route examples. Remaining routes may have unknown physical outcomes; source actions, labels and endpoints do not certify task success. Current observations override the historical route.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the released train-source corpus. They summarize available solution building blocks rather than prescribe their order:

- **left Grasp + right Grasp:** left Grasp: the pot above / right Grasp: the pot above; left Grasp: the pot on the left / right Grasp: the pot on the left; left Grasp: the pot on the right / right Grasp: the pot on the right.
- **left Place + right Place:** left Place: the pot above relative to the initial place of the first pot / right Place: the pot above relative to the initial place of the first pot; left Place: the pot on the left relative to the temporary area on the right / right Place: the pot on the left relative to the temporary area on the right; left Place: the pot on the right relative to the initial place of the other pot / right Place: the pot on the right relative to the initial place of the other pot.

## Primitive use preferences

### Grasp

#### Expert use preference

- For the source-method intent “Use both arms to pick up the pot on the left.”, prefer the supported complete composition: left Grasp the pot on the left; right Grasp the pot on the left. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Use both arms to pick up the pot above.”, prefer the supported complete composition: left Grasp the pot above; right Grasp the pot above. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Use both arms to pick up the pot on the right.”, prefer the supported complete composition: left Grasp the pot on the right; right Grasp the pot on the right. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the pot above.
- left arm: the pot on the left.
- left arm: the pot on the right.
- right arm: the pot above.
- right arm: the pot on the left.
- right arm: the pot on the right.

Anchor both original occupied regions in the initial Head observation. The pot originally on the left, temporarily placed to the right and later reacquired there is one original instance; pot above denotes the other original pot. Current left/right descriptions do not redefine original identity or the initial target regions. Preserve the paired lanes for a shared pot, and check actual control before transport. A source trajectory with unverified or failed recapture is not current success evidence. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Place

#### Expert use preference

- For the source-method intent “Use both arms to place the pot on the left at the temporary area on the right.”, prefer the supported complete composition: left Place the pot on the left relative to the temporary area on the right; right Place the pot on the left relative to the temporary area on the right. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Use both arms to place the pot above at the initial place of the first pot.”, prefer the supported complete composition: left Place the pot above relative to the initial place of the first pot; right Place the pot above relative to the initial place of the first pot. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Use both arms to place the pot on the right at the initial place of the other pot.”, prefer the supported complete composition: left Place the pot on the right relative to the initial place of the other pot; right Place the pot on the right relative to the initial place of the other pot. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the pot above relative to the initial place of the first pot.
- left arm: the pot on the left relative to the temporary area on the right.
- left arm: the pot on the right relative to the initial place of the other pot.
- right arm: the pot above relative to the initial place of the first pot.
- right arm: the pot on the left relative to the temporary area on the right.
- right arm: the pot on the right relative to the initial place of the other pot.

Anchor both original occupied regions in the initial Head observation. The pot originally on the left, temporarily placed to the right and later reacquired there is one original instance; pot above denotes the other original pot. Current left/right descriptions do not redefine original identity or the initial target regions. Preserve the paired lanes for a shared pot, and check actual control before transport. A source trajectory with unverified or failed recapture is not current success evidence. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.
