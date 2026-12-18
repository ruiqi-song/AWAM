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
  alignment: outputs/bicoord_robodojo_alignment_20261125
  source_strategy_sha256: 0c1b36cba711a63318ec62b957e0f061e9878535fac3f00afaa728e430b7a55b
  bicoord_effectiveness: NOT_RUN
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
One chunk may approach or repeat an event; repeat an event-producing operation only when that event is still required.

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

BiCoord exposes only Reset and Recover controller lanes. Use synchronized
post-action images and measured feedback for reassessment. Static uncertainty
selects useful continuation or supported repair; no observation controller or
home/open action is available as a diagnostic view request.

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
indefinite identical chunks. For uncertain physical completion, one
further chunk may consolidate the continuous attempt when required counts and
order are preserved. Count it from the first uncertain judgment of this attempt,
rather than restarting the allowance at every callback.

If physical completion remains uncertain, a supported next task Primitive may begin provisionally only when there is positive evidence for that next action's required control, support and access, and required order is preserved. The absence of a visible failure is not positive evidence of possession. Uncertainty in final accuracy need not block a next action whose own prerequisites are supported. This permits useful work with independently supported inputs; it must not test possession, support or identity by trying the next action. Keep the previous relation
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

BiCoord completion follows its own Global Primitive definitions and returned physical evidence. Do not import RoboDojo execution-counted Pour/Twist schedules or operation names into BiCoord.

## 4. Complete current work or repair it before returning

A work unit is complete when the current object's required destination,
orientation and independent support are established, and its required release,
transfer and coupled events are complete, with no remaining control or support
responsibility. Gripper opening ends an attempt, not the placement goal.
A Grasp, one policy chunk, or a Primitive transition does not by itself end that unit.
Completing a unit does not by itself require Reset. Keep its achieved relations and select the next supported work directly when the posture permits. Use Reset only for a specific observed obstruction or a required final home responsibility, with a concrete next action. Keep an idle peer home only when it has no holding, support or shared responsibility; an already-home arm needs no extra Reset.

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
registration alone does not justify a posture return or another action.

If no applicable operation, useful posture return 
remains, report the unresolved goal, evidence and capability gap under the blocked
contract. Missing capability does not create a binding or justify alias probing.

## BiCoord controller availability and static uncertainty

Reset has no lift option on this backend. A rejected call executed no action; preserve the last actual observation and correct the stated field or capability error. A failed mixed Reset/WAM call does not establish that all mixed calls are unsupported.

Use the available synchronized views and retain unknown relations. Do not home/open hands to obtain a diagnostic view. Reset is not a test release. If no supported useful repair exists, return the exact blocked JSON required by the Tool Contract, without another action. Writing blocked in an action reason is not a blocked report.

When explicitly describing loss of the carried object, source contents, or receiving support, the next selected Primitive must address that missing prerequisite; an unchanged dependent Place or Pour cannot repair it. Before dispatch compare the action's actual arm/object/reference with the current owner and task destination. A supported standalone lane does not replace paired handling when the current object's support still depends on both hands.


Before any dependent Place or Pour, reassess whether its target is still upright, supported and reachable, and whether its source remains controlled with the required contents. If support or control was visibly lost during the previous chunk, do not continue the dependent operation merely because it was already started. Maintain only support that actually exists; select an applicable repair or report the capability gap. Preserve original physical object identities through motion: never substitute an available role binding for a different object actually held.


## Pre-dispatch consistency check

Before choosing an action, reconcile three separate facts: the original physical instance and its destination, the current owner/control evidence, and the destination support/access evidence. Briefly state the relevant evidence or unresolved conflict in reason, without adding new tool parameters. Compare that conclusion with the actual selected arm/object/reference. If they disagree, correct the action before calling the tool. Do not silently resolve uncertainty by copying a name from the next source row.

Place, Carry, Pour and Handover require positive evidence for their applicable control and target relations before dispatch. A reference target that has tilted or lost support is not a valid continuation merely because Place already started. If support is contradicted, restore the missing relation using a physically applicable published repair, or report the specific capability gap; do not perform the dependent action and promise to check afterward. A tilt that cannot be resolved from available views remains unknown, not upright by default.

After Handover, preserve the same original instance and destination. Select receiver Place only after receiver control and giver release are supported by the returned views. If both hands show the object still in an in-progress transfer, continue the applicable Handover. If it is visibly dropped, repair acquisition first. Reset of a hand that may still hold the required object is not a contact test or a way to inspect the scene.

A mismatch between the intended and actually acquired object changes the current work, not the catalog role meanings. Resolve which original instance is held before selecting its published complete binding; if identity cannot be reconciled, do not transport a guessed role. A reported execution error supplies no motion or new ownership. Rejected Recover without an anchor is not a successful repair; choose from the last actual observation and only request that anchor when one exists.


An unknown destination identity is different from uncertain final placement accuracy: it does not permit provisional Place. In size matching, if the correspondence is unresolved, do not pick a convenient pad or substitute the reference example's position mapping. Reconcile the comparable initial outlines and actual source instance in the existing views first; if no supported useful action can resolve the required correspondence, report that specific missing prerequisite rather than guess a destination. Likewise, a Head view showing a toppled support overrides a Wrist silhouette that only shows contact beneath a carried block; local contact does not re-establish an upright target.
