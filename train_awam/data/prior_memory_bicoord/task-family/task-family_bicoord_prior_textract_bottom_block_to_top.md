---
id: task-family_bicoord_prior_textract_bottom_block_to_top
scope: task-family
suite: bicoord
regime: prior
task_id: extract_bottom_block_to_top
task_language: Relocate the lowest block to the uppermost position on the black stand,
  ensuring that the relative arrangement of the other two blocks remains consistent.
confidence: verified
status: verified
---
# Task family memory

## Task definition

Relocate the lowest block to the uppermost position on the black stand, ensuring that the relative arrangement of the other two blocks remains consistent.

### Completion conditions

The original middle block must be aligned over the black platform, the original upper block above that middle block, and the original bottom block above the original upper block. Preserve the original identities after extraction. Both grippers must be open.

Use current observations to assess these relations; hidden positions and exact simulator tolerances remain unavailable. Only the native environment reports success. An unfinished goal does not justify repeating a tool whose required object control is absent.

## Task roles

- `the black platform` — usage: reference; reference arm(s): reference-only.
- `the bottom block` — usage: object; reference arm(s): left, right; Primitive use: Grasp, Hold, Place.
- `the middle block` — usage: object; reference arm(s): left, right; Primitive use: Grasp, Place.
- `the upper block` — usage: reference; reference arm(s): reference-only.

Choose a reviewed solution from current layout, occupied arms and required support or containment relations. Frequency and display order do not establish applicability. Preserve observed object/reference pairs and bimanual responsibilities together; role lists are not a Cartesian product. A mirrored solution needs geometric evidence for its arm assignment. Unknown applicability remains unknown.

A generic name in a later manipulation denotes the same instance acquired by that lane or received through Handover. 'Other' and 'remaining' refer to distinct grounded objects, not whichever is now closest. Preserve size and color identity across movement and occlusion. Motion toward a different object does not rename it.

## Strategy

### Task requirements

Relocate the lowest block to the uppermost position on the black stand, ensuring that the relative arrangement of the other two blocks remains consistent.

### Object order preference

Prefer the object and responsibility order of the applicable source method below, preserving each acquired instance through transfer and delivery. The displayed example does not define current completion, a mandatory phase cursor or universal color/position-to-destination mapping. Change order only for an observable access or ownership reason supported by an applicable alternative; retain every deferred goal.

### Conditional route experience

For the initial benchmark stack, prefer the source branch left=middle-block support and right=bottom-block extraction when both branches are geometrically applicable; it matches the task-local readiness and adjacent-lane guidance below. A mirrored branch needs current geometric evidence and mirrors the complete responsibility chain, not just initial Grasp. Before bottom Place, establish the upper target's identity, orientation and actual support: the left hand may still stably support the original middle/upper pair while placing it onto the platform. Independent platform support is required for final completion, not necessarily before the supported paired Place begins. Do not omit its active lane merely because the stack looks stationary. Preserve the middle-on-platform responsibility and bottom control through the applicable intermediate Place/Grasp composition; neither closure nor starting a placement proves that prerequisite.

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

For the applicable original stack, prefer the complete support/extraction route: left Grasp middle with right Grasp bottom, left Place middle to platform with right Grasp retaining bottom, then paired Place while the left continues seating and supporting middle/upper and the right delivers bottom above upper; finish the published right Place only when the left responsibility is physically fulfilled. Independent platform support need not precede the paired Place while active stable left support remains. Do not omit that support lane merely because standalone right Place is callable. Visible tilt or loss of support invalidates dependent placement until repaired; the catalog supplies no new upper-block grasp.

#### Source-method example

The following preserves source intents and complete actions as a conditional method, not an execution counter or current-state assertion.

1. **Intent:** Pick up the bottom block with the left arm and pick up the middle block with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Grasp","object":"the bottom block"},"right":{"primitive":"Grasp","object":"the middle block"}}`
2. **Intent:** Place the bottom block on top of the upper block with the left arm and place the middle block on top of the black platform with the right arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the bottom block","reference":"the upper block"},"right":{"primitive":"Place","object":"the middle block","reference":"the black platform"}}`
3. **Intent:** Place the bottom block on top of the upper block with the left arm.
   **Source action:** `{"action":"execute_primitive","left":{"primitive":"Place","object":"the bottom block","reference":"the upper block"}}`

### Arm coordination

Select acquisition, support, transfer and destination-side arm responsibilities together from the complete source compositions below. Keep a coupled peer lane while its support, containment or handling responsibility remains active. Physical fulfillment of that responsibility and a published remaining binding are both required before omitting it. Do not infer a mirrored route or same-arm full solution from separate lane capabilities.

### Local route repair

Prefer the smallest current or adjacent reviewed action that restores a
missing task relation and permits re-entry to the reference solution. Do not
invent a new task solution merely because a historical action is temporarily
inapplicable.

### Task-local Grasp readiness

Before changing either lane from the demonstrated initial bimanual Grasp to
the adjacent `left Place / right Grasp` composition, require both task-bound
blocks to be stably controlled. In this task, a block visible between the jaws
while measured opening is still changing substantially is only an in-progress
acquisition. Continue the same bimanual Grasp while another chunk remains
useful; advance only after both lane closures have settled with the same
middle/bottom identities still enclosed. This is task-local readiness for the
next expert composition, not a new Global Grasp definition, a fixed call count
or a lift requirement.

### Adjacent lane progression

After both actual acquisitions are established, the intermediate left Place / right Grasp begins reseating the original middle/upper pair while retaining the original bottom block. Judge useful response and actual interfaces, not a fixed chunk count or source timestamp.

For the next supported left Place / right Place, the bottom block must remain controlled by the right hand and its upper-block destination must be identified, upright and stably supported. That support may be the left hand controlling the middle block beneath the upper block. The middle block need not already be independently released on the platform: the left Place continues that same support-and-placement responsibility while the right Place approaches the supported upper block. Do not omit the left lane while its support is still needed. Independent platform support and final release are completion conditions of this coordinated placement, not extra prerequisites that indefinitely delay its start.

Keep the intermediate composition while either acquisition is unfinished or a required approach is still usefully developing. A stationary endpoint alone is not proof of completion or failure; reassess whether the next complete composition has supported inputs and a useful physical effect. Do not repeat the intermediate solely to demand independent release before the following paired operation can produce it.

If the upper block visibly tilts, falls, or loses stable support, do not place the bottom block toward its old location. Reassess the affected relation and select only a published repair that can restore it; a reference-only upper role is not a new Grasp capability. Preserve unaffected object identities and current owners.

### Label provenance and limitations

The original middle/upper support and original bottom-block identities persist through extraction and relocation, including mirrored arm choices. Source acquisition/extraction boundaries remain uncertain, not a fixed number of chunks or a physical completion certificate. Check control, actual support, alignment and release from current observations. Repetition at an unchanged Place endpoint does not by itself establish support or justify indefinite continuation.

Only train sources are included in this Family. Known native-failed recaptures are excluded from its historical route examples. Remaining routes may have unknown physical outcomes; source actions, labels and endpoints do not certify task success. Current observations override the historical route.

### Task identity and dependency check

Before every dependent bottom Place, reassess that the original upper block is upright and actually supported by the middle/left-hand chain or the platform stack. Visible tilt invalidates the dependent Place even if a prior paired Place was selected. Do not Place first and check target support afterward. Do not confuse independent platform support with valid active left support, which can still justify paired Place. If the reference-only upper has fallen and no published repair restores it, report that concrete gap.

## Capabilities

Establish the scene-applicable route and physical prerequisites first. The supported compositions below describe published dispatchability, not guaranteed execution skill; the per-Primitive expert preferences explain their use within a method. Do not form a Cartesian product of roles, arms or destinations.

### Supported Primitive compositions

These are task-level lane compositions observed in the released train-source corpus. They summarize available solution building blocks rather than prescribe their order:

- **right Place:** right Place: the bottom block relative to the upper block.
- **left Grasp + right Grasp:** left Grasp: the bottom block / right Grasp: the middle block; left Grasp: the middle block / right Grasp: the bottom block.
- **left Grasp + right Place:** left Grasp: the bottom block / right Place: the middle block relative to the black platform.
- **left Hold + right Grasp:** left Hold: the bottom block relative to maintain control of the object / right Grasp: the middle block.
- **left Place:** left Place: the bottom block relative to the upper block.
- **left Place + right Grasp:** left Place: the middle block relative to the black platform / right Grasp: the bottom block.
- **left Place + right Place:** left Place: the bottom block relative to the upper block / right Place: the middle block relative to the black platform; left Place: the middle block relative to the black platform / right Place: the bottom block relative to the upper block.

## Primitive use preferences

### Grasp

#### Expert use preference

- For the source-method intent “Pick up the bottom block with the left arm and pick up the middle block with the right arm.”, prefer the supported complete composition: left Grasp the bottom block; right Grasp the middle block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the bottom block.
- left arm: the middle block.
- right arm: the bottom block.
- right arm: the middle block.

The original middle/upper support and original bottom-block identities persist through extraction and relocation, including mirrored arm choices. Source acquisition/extraction boundaries remain uncertain, not a fixed number of chunks or a physical completion certificate. Check control, actual support, alignment and release from current observations. Repetition at an unchanged Place endpoint does not by itself establish support or justify indefinite continuation. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Hold

#### Expert use preference

- Use this operation in the scene-applicable conditional route and complete compositions above; the source evidence does not establish one universal first arm or object order. Preserve the currently controlled instance and any coupled peer responsibility.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the bottom block relative to maintain control of the object.

The original middle/upper support and original bottom-block identities persist through extraction and relocation, including mirrored arm choices. Source acquisition/extraction boundaries remain uncertain, not a fixed number of chunks or a physical completion certificate. Check control, actual support, alignment and release from current observations. Repetition at an unchanged Place endpoint does not by itself establish support or justify indefinite continuation. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.

### Place

#### Expert use preference

- For the source-method intent “Place the bottom block on top of the upper block with the left arm and place the middle block on top of the black platform with the right arm.”, prefer the supported complete composition: left Place the bottom block relative to the upper block; right Place the middle block relative to the black platform. Preserve the peer responsibility while its physical relation remains pending.
- For the source-method intent “Place the bottom block on top of the upper block with the left arm.”, prefer the supported complete composition: left Place the bottom block relative to the upper block. Preserve the peer responsibility while its physical relation remains pending.

Apply this preference only while the method’s input ownership, access and support relations hold. A listed standalone binding does not itself justify splitting coupled handling. An alternative needs its own published complete binding and current physical applicability. Source use is not proof of current checkpoint competence; physical completion follows Global Primitive.

#### Task use and grounded roles

The reviewed expert reference uses this Primitive with these task roles:

- left arm: the bottom block relative to the upper block.
- left arm: the middle block relative to the black platform.
- right arm: the bottom block relative to the upper block.
- right arm: the middle block relative to the black platform.

The original middle/upper support and original bottom-block identities persist through extraction and relocation, including mirrored arm choices. Source acquisition/extraction boundaries remain uncertain, not a fixed number of chunks or a physical completion certificate. Check control, actual support, alignment and release from current observations. Repetition at an unchanged Place endpoint does not by itself establish support or justify indefinite continuation. Apply the Global Primitive boundary; this is not an added capability or a fixed stage cursor.
