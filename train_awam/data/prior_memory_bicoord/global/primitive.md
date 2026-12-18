---
id: primitive
scope: global
kind: primitive
title: Primitive definitions and observable boundaries
applies_when: Judging the result of any executed Primitive.
confidence: verified
authority:
  source: memory_v4_reviewed_primitive_contract
  type: normative_contract
evidence:
  cells:
  - primitivewam_11_definition_review
  contradicted_by: []
---

# Primitive Evidence Memory

Observation hints for the source-released Primitive types, with v12 boundary definitions appended below. They do not report the current state, choose an action, or
prove success. Current images, measured robot facts, task and tool history are
authoritative.

## Grasp

Goal: establish stable control of the grounded target; destination transport is
not part of Grasp. Ground identity in Head, then inspect each assigned Wrist
independently. Useful evidence is target occupancy at both inward-facing distal
finger interfaces in the effective gripping region, corroborated by measured
same-arm closing. A target merely centered between open jaws, a clear gap,
one-sided occupancy, arm proximity, or closing motion alone is insufficient.
If target identity or either interface cannot be distinguished, remain uncertain.

## Place

Goal: establish the requested final target-to-reference relation, release the
target, and leave it settled. Use Head for the final grounded relation and
stability; use each assigned Wrist for release and gripper clearance. Arrival
near the destination, gripper opening alone, recipe progression, or one endpoint
without visible post-release stability is insufficient. If the relation,
release interface, or settling cannot be distinguished, remain uncertain.

## Carry

Goal: transport the grounded target to the requested independent intermediate
destination while retaining control; release is not part of Carry. Use Head to
compare target motion and destination arrival, and the matching Wrist for
continued target control. Arm motion without target motion, a trajectory still
in progress, arrival without retention, or release is insufficient. If target
identity, destination arrival, or retained control is not observable, remain
uncertain.

## Hold

Goal: maintain the task-bound relation until its explicit terminal event or
coupled effect. Inspect the matching Wrist for continued target control and Head
for the bound terminal event. Elapsed chunks, still arms, or retention alone do
not establish completion while the event remains pending. Loss of the required
relation is counter-evidence, not completion. Remain uncertain when retention or
the terminal event is not observable.

## Align

Goal: establish the requested target-to-reference position or orientation
relation without substituting mere proximity for alignment. Use Head to ground
the target, reference, axis and requested relation, then use the matching Wrist
to refine local geometry. Approach, proximity, or arm motion without the
requested object-to-reference change is insufficient. If the target, reference,
axis or required precision is ambiguous or occluded, remain uncertain.

## Handover

Goal: transfer control of the same grounded target from the giver to the
receiver. Use Head to preserve target identity and arm roles, then inspect both
Wrists for receiver retention together with giver release and clearance.
Receiver proximity, giver release without receiver control, or evidence from
only one arm is insufficient. If either interface, role, or shared-target
identity is not observable, remain uncertain.

## Push

Goal: produce the requested object displacement or physical effect through
contact without requiring grasp retention. Use Head to compare the grounded
object with its prior state and requested destination or effect. Arm or tool
motion alone, wrong-direction or inadequate object motion, or an effect still
in progress is insufficient. If target identity, object motion, or the requested
effect cannot be distinguished, remain uncertain.

## Pour

Goal: transfer observable contents from the grounded source into the requested
receiver while retaining source control. Use Head for source and receiver
identity and visible contents transfer, and the matching Wrist for retained
source control. Tilt, receiver proximity, or source pose alone is insufficient.
If contents transfer is not observable, remain uncertain rather than replacing
the required effect with a pose surrogate.

## Coordination

Inspect each active lane independently from its matching Wrist; evidence from
one arm never establishes the other arm's result. For a shared object, preserve
one Head-grounded identity across both Wrists and require the relevant local
relation at each assigned interface. If either required relation is unclear,
the shared result remains uncertain.


## V12 source boundary definitions

These are source annotation contracts, not evidence that an online action succeeded. Judge completion from current synchronized observations; keep occluded relations unknown.

### Align

Goal: establish an independently verifiable geometric relation. Start: purposeful relative-pose correction. End: declared relation reached. Excludes: unverifiable generic motion.

### Carry

Goal: controlled transport to an independently useful intermediate destination. Start: stable control plus purposeful intermediate transport. End: intermediate destination reached with control retained. Excludes: empty-arm motion; final placement transport.

### Grasp

Goal: establish stable control. Start: goal-directed acquisition approach. End: stable control established. Excludes: destination transport.

### Handover

Goal: transfer stable control from giver to receiver. Start: receiver effective contact or gripper-close onset. End: receiver stable control and giver release complete. Excludes: receiver approach; pre-transfer giver Carry.

### Hold

Goal: maintain an independently required relation. Start: required relation established. End: declared wait condition ends. Excludes: short internal pauses.

### Place

Goal: establish the final relation, release, and stabilize. Start: final-destination transport after stable control. End: final relation, release, and stabilization established. Excludes: independent intermediate transport.

### Pour

Goal: transfer the grounded contents from source to receiver. Start: controlled source begins the transfer motion. End: the required contents transfer is established. Excludes: source acquisition; unverified generic tilting.

### Pull

Goal: produce the grounded directed opening effect on the target. Start: controlled effector begins the directed pulling interaction. End: the declared pull effect or open state is established. Excludes: target acquisition; generic arm motion.

### Push

Goal: produce the grounded directed effect on the target. Start: effector or controlled tool begins the directed interaction. End: the grounded push effect is established. Excludes: tool acquisition; generic tool motion.

### Shake

Goal: complete the declared controlled oscillation while retaining control. Start: the controlled target begins the declared oscillatory motion. End: the declared oscillation cycle or effect is complete with control retained. Excludes: target acquisition; uncontrolled motion.
