---
id: primitive
scope: global
kind: primitive
title: Primitive definitions and essential visual evidence
applies_when: Judging the result of any executed Primitive.
confidence: verified
authority:
  source: robodojo_primitive_9_compatible_ontology_and_user_operation_contract
  type: normative_contract
verification_scope: ontology and parameter compatibility, not checkpoint competence or physical success
historical_definition_source: robodojo_primitive_6_ontology_templates_and_user_twist_contract
evidence:
  cells:
  - ckpts/robodojo_primitive_9/annotation_rules.md
  - ckpts/robodojo_primitive_9/ontology_contract.json
  - ckpts/robodojo_primitive_9/instruction_templates.md
  - awam/planner/primitives.py/primitive_lane_call
  - awam/execution/primitive_budget.py
  contradicted_by: []
---

# Primitive definitions

These fifteen public operations include ordinary Place and place_precise.
Family supplies supported task bindings; tool schemas supply call syntax.
The definitions describe physical effects, not guarantees from dispatched calls.

## Execution-counted attempts

Pour and Twist use execution-owned fixed call schedules. The returned
operation_schedule_complete flag determines whether the scheduled attempt has
ended: false means continue while required control and engagement remain valid;
true means end that attempt and choose the next applicable operation. An absent
flag leaves schedule completion unknown. TCP displacement or apparent stillness
does not count rotation, pouring or executed calls. A lost prerequisite is a
repair condition. Schedule completion and physical task success are separate.
Press/Strike use the task-defined observation/counting rule rather than this
Pour/Twist call schedule. A counted movement and target activation are distinct.

## Grasp

Establish control of the named object. Inspect BOTH inward-facing distal
fingertip contact surfaces in the matching Wrist, grounded by Head. Establish
new grasp control only when both fingertips visibly contact the object, with
no visible gap at either actual finger-to-object interface. Contact may occupy only a small patch on a curved object; inspect each inward finger surface where it meets the object, not the whole jaw outline. Background outside those patches or through an object opening is not a separating gap. A visible strip separating a finger contact surface from the object,
empty contact surfaces or an object merely centered between open jaws leaves
grasp incomplete. If either interface is occluded or unclear, control remains
uncertain; Strategy determines continuation and provisional advancement. The two fingertips need not touch each other; their separation
accommodates the object. Measured closing corroborates finger motion, not
possession. Lifting or transporting an already controlled object belongs to
the subsequent operation; no extra lift or confirmation motion is required.

## Place

Move an already controlled object to the requested area, put it down and release
it. Necessary lifting and destination transport belong to Place. Ordinary Place
does not require precise final positioning. Use Head for the placement relation
and matching Wrist for release. Check that the object is independently supported
at the destination and clear of both distal finger contact surfaces. An object
still touching those surfaces remains unreleased or uncertain, even when low
over the table; apparent jaw opening alone does not establish release. Success
requires the requested placement and release; an observed off-target release
marks an ended unsuccessful attempt.

## place_precise

Move an already controlled object to the specified position or relation, place
it accurately and release it. Necessary lifting and transport are included.
Judge position, alignment and support in Head, and apply the same finger-clearance
and independent-support release evidence as Place in the matching Wrist.
Two-dimensional overlap alone does not establish containment or support.
Release marks the end of the attempt; precision success depends on the
released object's final position and support. This is distinct from ordinary
Place, not a generic accuracy upgrade.

## Carry

Transport the controlled object into the region or relation specified by
reference while retaining control; do not release it. Assess the OBJECT'S
arrival and retained control, not only TCP motion. A working region does not
imply an extra exact point. Maintaining an arrived position is distinct from
further transport.
Retained control is a prerequisite throughout transport; visible loss of
retention means the controlled transport has been interrupted.

## Hold

Maintain an already established control or support relation until the task-bound
event or coupled operation no longer requires it. Establish object control with
an applicable acquisition operation before assigning Hold; Hold maintains that
control rather than supplying a missing Grasp. Stationary support can be correct execution.
Inspect retention in the matching Wrist and the relevant event in Head;
elapsed calls or lack of motion do not establish that the responsibility ended.

## Handover

Transfer control of the same object from giver_arm to receiver_arm, using one
dual_arm entry. Giver presentation and receiver approach/alignment are ongoing
phases of this operation; the receiver may still be open while approaching.
Giver retention with receiver approach is progress toward transfer, rather than
completion. Giver/receiver roles refer to that same object.
Completion requires receiver retention, giver release and a clear visible gap
between the two end effectors. These define confirmed completion; uncertain
transfer follows Strategy's provisional-transition and dependency-repair policy.
Use Head and both Wrists together to attribute
ownership, release and separation. An open giver is expected when the receiver
retains the object; loss without receiver control is a drop. Once the visible
gap and control transfer are established, no extra widening or return home is
required to establish Handover completion. Strategy determines return after an
arm's complete work responsibility ends.

## Push

Produce the displacement or physical effect specified by reference through
contact, without requiring grasp retention. Compare the object's observed change
with the requested effect in Head. Arm motion or contact alone is insufficient.

## Pour

Transfer contents from the controlled source container (object) into the receiver
(reference). Look for visible contents transfer into the receiver and retained
source control; tilt alone does not prove transfer. Pour uses the execution
layer's fixed number of complete policy chunks. Follow that unchanged-composition
schedule while its required control and support remain valid, and end the
attempt when its limit is reported; the count does not
prove successful transfer of all contents. Retain prior observed transfer when
flow is not visible in the last frame. Clear loss of required control or support
interrupts the attempt for repair under Strategy.

## Close

Fully close the named articulated object. This means the object's lid/opening,
not the robot gripper. Inspect its actual articulated state; contact or hand
closure alone does not establish closure.

## Twist

Rotate the object around the reference axis in the specified direction toward
the requested effect. Do not add an angle or tightness threshold. Inspect
engagement and rotation. Twist uses the
execution layer's fixed number of complete policy chunks while the required
control and engagement remain valid; end the attempt at that limit rather than
extending it to visually prove tightness. Call count is
not torque or fastening-success evidence. Clear loss of required control or
engagement interrupts the attempt for repair under Strategy. Planned finger opening,
wrist repositioning and reclosing during a Twist regrip cycle are part of that
Primitive, not by themselves evidence of a failed Grasp or lost axis engagement.

## Press

Press the named target according to the requested effect or count. The returned
tcp_height_trace, when available, records the active Press arm's observed height
at every executed step, with a pre-chunk anchor. Use it to identify descent,
return or static motion and join cycles across chunks. Tasks using TCP-based
movement counting need not observe a button appearance change for that count;
the movement does not itself certify device activation. Tool calls are not press
counts, and extra diagnostic presses can alter the requested movement count.

## Strike

Strike object (the affected target) with tool (the held implement). Inspect
tool retention and the target-directed strike and return; motion over a target
does not prove a hit. Preserve the task's count/sequence; an extra diagnostic
strike changes it.

## Insert

Seat the controlled object into the receptacle specified by reference. Inspect
local entry and seating in the matching Wrist, with Head grounding the item and
receptacle. Alignment, projected overlap or contact at the entrance alone does
not establish seating. Insert may end while the item is still held; release is
not an additional requirement.

## Use_tool

Use object (the tool) on reference (the affected object) to produce effect toward
goal. Inspect tool control, the interaction and its actual effect. Possession or
tool motion alone does not establish the requested result.

## operate_device

Operate the named device through the reference control action toward the
specified device_goal_state when supplied. Inspect the actual device/control
state, not hand motion alone. Sustaining a toaster lever toward its bottom state
is operate_device, not Press.

## Coordination

Evaluate each arm's own role and the complete shared effect without transferring
one arm's evidence to the other. Preserve object identity across views and
control transfer. Primitive definitions do not select task routes or repairs;
Strategy owns continuation, provisional advancement and repair decisions.
A provisional transition does not redefine a Primitive completion boundary;
new evidence of a missing dependency returns to its establishing operation. Reset, Recover and Observe are controller lanes of execute_primitive, outside
the WAM catalog. Their physical effects and returned observations follow the Tool Contract.
