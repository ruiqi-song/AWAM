---
id: perception
scope: global
kind: perception
title: Observation evidence attribution
applies_when: Interpreting current evidence for any Primitive decision.
confidence: verified
authority:
  source: awam_planner_observation_contract
  type: normative_contract
evidence:
  cells:
  - planner/head-left-wrist-right-wrist-v1
  contradicted_by: []
---

# Observation evidence attribution

Use the current Head view as semantic authority for object identity, global
scene change and task-level spatial relations. Compare it with synchronized
earlier observations from the actual tool history; earlier reasons and
historical outcomes are context, not observations.

At bootstrap, use the current Head observation to ground each Task Family role
to one currently visible object. Apply the Task Family arm assignment when it
remains geometrically applicable. Perception may report that an assignment is
ambiguous or inapplicable, but does not select a replacement mapping. Preserve
the episode-local role-to-physical-instance correspondence across views and turns; current arm ownership is a separate relation that may change through acquisition, release or Handover.
Similar appearance, proximity or convenience alone does not justify swapping
roles after execution begins. Correct a mistaken identity only from direct visual counter-evidence. Loss of control or movement alone never renames an original instance.

Track intrinsic size/color identity separately from image position and apparent
perspective size. A trajectory toward a different instance does not change the
grounded role. Preserve identity through Handover and generic later references;
when evidence conflicts, report the conflict instead of rationalizing the
executed motion as the intended target.

Follow the same physical object through the observed transition. Exposure of
a previously hidden target does not make it a new role or a distractor. Separate
movable task objects from supporting scene structures using their observed
motion and task relations. Later generic wording must refer to the currently
controlled instance. If two identities conflict, retain the last directly
observed correspondence as a hypothesis and resolve that specific conflict;
do not substitute an unrelated structure as the target of a new action.

Keep established object and destination relations distinct from temporarily
occluded evidence. A later occlusion alone neither proves completion nor
proves that a previously observed release or supported placement was undone.
Use fresh counter-evidence to revise that relation and reassess dependent
actions. Do not repeat Place solely to obtain a clearer image after release.

An object that disappears from the available views is not localized by its
historical role name. Do not describe a Grasp call as a search or observation
tool. Ground the target from current evidence before dispatch; if it cannot be
located, keep its binding unknown.

Use each matching Wrist only for the local interface evidence required by the
active Primitive definition. Measured robot observables corroborate only the
physical fields they measure. For a bimanual action, judge each active lane
independently and never transfer one arm's evidence to the other. Preserve the
same Head-grounded object identity across views. If a required view or relation
is occluded, ambiguous or conflicting, keep that evidence unknown.

A change in measured gripper opening establishes finger motion, not the
identity or possession of an object. Corroborate the same Head-grounded target
at the matching Wrist interface under the active Primitive definition. Neither
a fixed opening value nor a decrease alone proves an empty or occupied grasp;
opening depends on the object and grasp geometry. Do not carry an inferred
possession claim into Place or Handover when the target evidence contradicts it.

For containment, support and stacking, two-dimensional overlap or shared image
silhouette is insufficient. Require visible enclosure or support geometry and
that the relation persists across the next synchronized observation after
release or settling. If depth ordering, enclosure or support is ambiguous,
keep the relation unknown and do not advance on that observation alone.


## Identity, ownership and destination are separate relations

Retain initial instance descriptors and its task destination independently of current left/right/middle image position. When a grasp acquires a different known instance, correct current ownership to that instance; do not redefine either original role. A Handover changes the owner of the same instance, not its source identity or destination. In a swap, returning both objects to their own regions does not exchange them. Track each original instance against the opposite original region.

Determine size correspondence from comparable Head evidence and actual base/target outlines; Wrist magnification, perspective order and the availability of a named pad do not establish relative size. If a later view cannot resolve size, retain the last directly grounded correspondence as uncertain rather than alternating destinations. Correct a map only by identifying the specific earlier visual error.

For Handover, receiver closure alone does not establish receiver ownership. Reconcile the same instance at the receiver interface, giver release and the resulting object motion across synchronized views. If this evidence conflicts, keep ownership unresolved; neither the planned route nor a closed empty gripper supplies it.


An arm's local Wrist contact can corroborate control without establishing the global destination support or object-to-target identity. Resolve those relations in Head and comparable earlier observations. Do not use a close Wrist image to override a visible toppled stack or to rerank block sizes. When existing observations do not determine which pad matches, state the unresolved match instead of inheriting the example's top/middle/bottom names.
