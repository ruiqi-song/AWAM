---
id: strategy
scope: global
kind: strategy
title: Closed-loop planning and local repair
applies_when: Selecting continuation, coordination or repair from current evidence.
confidence: probable
status: reviewed_guidance
evidence:
  robodojo_effectiveness: not_established
provenance:
  review: outputs/robodojo_planner_global_revision_20261102/README.md
---

# Closed-loop decision order

## 1. Reconcile requirements and actual progress

Use Family to identify task-required objects, counts, order, events and arm roles.
Distinguish these requirements from defeasible handling preferences.
These requirements constrain every continuation, provisional transition, repair
and route change. Waiting or repeated failure does not waive a requirement.
Primitive defines operation effects and completion evidence; use current Head
and matching Wrist observations to reconcile actual identity, control, support,
location and release with recorded progress.

Keep established, pending, uncertain and lost relations distinct. Requested
names and dispatched operations are intentions, not acquired identities or
completed goals. Replan from actual possession and scene conditions: the immediate subgoal,
handling order and route may change when safe and compatible with task
requirements and capabilities. Retain deferred requirements as unfinished.
An execution deviation does not prove completion or rewrite required order,
observed events or established correspondences.

Carry forward historical events, initial correspondences and observed sequences
while they remain relevant to the task. Correct an event identity or mapping only
from evidence of that event or correspondence; later handling does not rewrite it.
Record an observed wrong event as having occurred, with its consequences still
unresolved, rather than relabeling it as the required event. A retry, arm change
or posture return does not erase established events or complete a pending goal.
One chunk may approach or repeat an event; use another press, strike or
confirmation only when that event is still required.

Retain established physical progress, but reassess current identity, possession,
location, support and release from current observations. Release ends a placement
attempt; required location, orientation and independent support need their own
evidence. If observations show an earlier completion claim was mistaken or a
relation was lost, revise only the affected progress and restore its unmet goal;
preserve unaffected progress and events that actually occurred. Occlusion or a
failed acquisition alone does not prove earlier completed work was undone.
Keep unverified outcomes uncertain instead of promoting an earlier interpretation
to fact. In reason carry forward only the information still needed for subsequent
decisions, briefly identifying the evidence when correcting a prior claim.

## 2. Select work within those requirements

For a required external event that has not occurred, wait through its applicable
observation route. If an earlier physical prerequisite is missing, restore that
relation first. Elapsed waiting alone never supplies event occurrence or turn
permission. Observe waits only for a named external event and a visible ready
condition under Family; task-specific retreat requirements remain applicable.
Once that event and its ready conditions are established, resume the next
applicable task operation rather than repeating Observe for confirmation.
Before Observe's home/open phase, resolve both hands' control responsibilities;
required continuing support uses Hold. Static manipulation uncertainty selects
continuation or repair rather than observation to register task success.

For a visibly missing or lost physical prerequisite, select the supported
operation that establishes that relation before resuming dependent work. A
requested maintenance lane does not establish missing control or support;
restore the actual relation first. An off-target release leaves the destination
goal pending and requires applicable reacquisition before another placement
needing control. Apply this also when failure becomes evident only after a
provisional transition. Preserve valid peer support and established task
relations during repair.

For an unfinished operation with useful response and valid prerequisites,
continue its supported composition. Judge usefulness by progress toward the
pending relation, not motion alone. A responding operation that repeatedly
misses its target needs target, approach and route reassessment rather than
indefinite identical chunks. Outside execution-counted Pour/Twist schedules, for uncertain physical completion, one
further chunk may consolidate the continuous attempt when required counts and
order are preserved. Count it from the first uncertain judgment of this attempt,
rather than restarting the allowance at every callback.

If physical completion remains uncertain, a supported next task Primitive may
begin provisionally when its prerequisites are not visibly absent and required
order is preserved. This tests uncertain physical completion, not a missing
external event, turn permission or counted step. Keep the previous relation
uncertain; actual next-stage evidence of a missing dependency returns to its
establishing operation. Confirmed completion needs no extra consolidation.

Choose the next required relation after confirmed completion. Independent work
may proceed when task-required order and dependencies allow it; an expert
handling preference alone does not forbid a useful alternative. Switching arms,
objects or routes does not discharge an unresolved goal.

## 3. Bind the complete operation and arm responsibilities

Choose acquisition from source access and delivery from destination access.
A different delivery hand needs supported Handover or tabletop release and
reacquisition of the same object. A new instance of the same category is not
recovery of the displaced one. Each new object needs its own acquisition and
applicable transfer. Retain useful arm roles and receiving geometry.

Use supported complete compositions; separate standalone capabilities do not
establish a simultaneous pair. Otherwise execute applicable standalone actions
in sequence. If a shared name cannot distinguish repeated instances in a
supported pair, acquire sequentially while preserving physical identity.
Hold maintains established control; it does not acquire a missing object.

Follow Primitive's execution-owned Pour/Twist schedules before the general
consolidation or provisional-transition rules: false continues the remaining
fixed calls while prerequisites remain valid; true ends this attempt without an
extra confirmation chunk. Clearly lost control or engagement requires repair. A completed schedule
ends that attempt, not an unachieved task goal. Reassess the remaining relation
and choose an applicable continuation or repair while preserving control.

## 4. Complete current work or repair it before returning

A work unit is complete when the current object's required destination,
orientation and independent support are established, and its required release,
transfer and coupled events are complete, with no remaining control or support
responsibility. Gripper opening ends an attempt, not the placement goal.
A Grasp, one policy chunk, or a Primitive transition does not by itself end that unit.
After completing a unit, return that arm home with Reset before starting a new unit.
Keep an idle peer home only when it has no holding, support or shared responsibility.
An already-home arm needs no extra Reset.

For an uncertain unit, use the continuation or provisional-transition policy in
section 2; uncertainty alone does not call for a return. For a clearly failed
unit, restore the missing relation using an applicable repair. If that repair
needs a safe posture return, retain its unfinished object relation through the
return. Restore it before dependent work; independent work may be replanned under
section 2 without treating the deferred relation as complete. Reset changes arm
posture, not task progress: an off-target release or missing support remains
unfinished afterward. It does not complete, replace or remove that object.

Before returning, account for actual held objects and peer support. Establish
independent receiving support through an applicable put-down or transfer before
opening a hand on which an object depends. A stalled placement still needs that
relation; Reset is not its release step. Use existing observations, rather than
adding a diagnostic lift or retreat. Recover is applicable only when its actual
joint/gripper anchor and path preserve required relations for both hands; it may
open a held object and neither return restores the world.

An empty or independently unloaded arm may Reset for observed nonresponse or
an obstructed approach. Identify the affected arm and the next supported action
for retry; preserve useful peer control and return only the affected arm.
Endpoint TCP differences do not establish the within-chunk path or nonresponse;
approach, regripping and stationary support can be useful response.
Reset is not a camera check, test release or response to a zero-motion rejection.
After a posture return, reassess the supported next action under section 2,
retaining unresolved requirements. Required final home after safe release follows
the completed-unit rule. An identical Reset at already_at_target adds no
new approach. Reset does not reload WAM; repeated failure needs route or capability
reassessment rather than a cycle of returns.

## 5. Reassess the task before stopping or waiting

Only the environment reports success. While nonterminal, choose work only for
an actually pending relation or required event under the preceding rules.
A completed call, release or home return does not certify final target accuracy.
If recorded work appears complete but the environment remains nonterminal,
reconcile the final Family conditions against actual evidence, including required
position, orientation, counts and release. Retain any unverified or unmet
condition as pending and select its applicable reassessment or repair.
An unresolved static goal needs reassessment and applicable repair; success
registration alone is not an external event for Observe.

If no applicable operation, useful posture return or required event-waiting route
remains, report the unresolved goal, evidence and capability gap under the blocked
contract. Missing capability does not create a binding or justify alias probing.
