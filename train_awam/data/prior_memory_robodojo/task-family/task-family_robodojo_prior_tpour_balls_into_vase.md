---
id: task-family_robodojo_prior_tpour_balls_into_vase
scope: task-family
suite: robodojo
regime: prior
task_id: pour_balls_into_vase
task_language: Pour all the balls from the cup into the vase.
confidence: probable
---

# Task family memory

## Task definition

Pour all the balls from the cup into the vase.

### Completion conditions

All seven balls are inside the vase, the cup is upright.

## Task roles

The cup is the controlled source container, the balls are its contents, and the vase is the receiver. Source-container orientation after pouring and contents transferred into the vase are separate task relations.

## Strategy

### Object order preference

Handle the source cup through acquisition, pouring into the vase and placing the cup back on the table. Direct and transferred routes both occur commonly; select the pouring side from the actual receiver access rather than requiring a fixed transfer.

### Conditional route experience

Choose the acquisition arm from cup access and the pouring arm from vase access: prefer left Pour for a left-side vase and right Pour for a right-side vase, accounting for actual reach. Retain these responsibilities through the cup's handling. If acquisition and pouring arms differ, acquire the cup, complete the supported Handover to the pouring arm, then Pour; right-cup/left-vase uses right Grasp, right-to-left Handover and left Pour, with the mirrored route for the opposite layout. Reassess this route from a specific observed change in vase access or cup control, retaining the receiving vase and unresolved contents goal. The cup moving toward the vase during an unsuccessful Pour does not by itself change the vase-side assignment. An incomplete Handover keeps transfer pending with its actual giver and receiver; repair that transfer before Pour by the receiving arm. The giver still holding the cup does not by itself justify pouring from that side. Use a direct route instead only when updated observations establish that arm's usable approach to the vase opening, rather than merely its capability-table availability.

Track the actual controlling hand through transfer; receiver control must be established before its Pour. A cup already released on the table requires supported Grasp before Handover or Pour. Retain the pouring arm through cup placement. Use Grasp object "the cup on the table" for reacquisition and Pour/Place object "the cup" for that same cup.

Continue the fixed Pour schedule while its prerequisites remain valid. Its complete flag ends the attempt; account separately for all seven balls and the upright cup. If transfer is incomplete, restore the missing cup-control or pouring relation before retrying. Use supported Place to return the cup upright; an apparently empty cup or exhausted schedule does not prove all balls reached the vase.

### Arm coordination

Keep source control through pouring and upright cup placement. Preserve observed ball transfer independently of cup ownership.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**acquire objects:**

Left arm alone supports Grasp "the cup on the table".

Right arm alone supports Grasp "the cup on the table".

**handover:**

Both arms jointly support Handover "the cup" (giver_arm="left"; receiver_arm="right"); Handover "the cup" (giver_arm="right"; receiver_arm="left"); these use one dual_arm entry.

**pour contents:**

Left arm alone supports Place "the cup" (reference "on the table"); Pour "the cup" (reference "the vase").

Right arm alone supports Place "the cup" (reference "on the table"); Pour "the cup" (reference "the vase").
