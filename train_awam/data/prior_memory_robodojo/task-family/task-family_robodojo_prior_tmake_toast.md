---
id: task-family_robodojo_prior_tmake_toast
scope: task-family
suite: robodojo
regime: prior
task_id: make_toast
task_language: Pick up two slices of bread, place them into the toaster, and press
  the lever down.
confidence: probable
---

# Task family memory

## Task definition

Pick up two slices of bread, place them into the toaster, and press the lever down.

### Completion conditions

Fill both slots with valid bread orientation, leave exactly two slices on the shelf, and lower the lever fully.

## Task roles

The acquisition names "a slice of bread" and "another slice of bread" select distinct slices; "the bread" denotes the current same slice during Handover and insertion. The first and second slot are separate destinations. The toaster lever is a device control; remaining shelf slices are not insertion targets.

## Strategy

### Task requirements

Insert two distinct bread slices into separate toaster slots, preserve the remaining shelf slices, lower the lever after both insertions.

### Object order preference

Complete one slice through source acquisition, applicable directional Handover and receiver insertion into its assigned slot; then repeat for a second distinct slice and lower the lever. Acquisition side follows the actual bread source and insertion side the toaster, not an unconditional first-arm preference.

### Conditional route experience

The complete working route handles each slice through acquisition → directional Handover → receiver slot placement and release. Repeat it for a second distinct slice into the other slot, then operate the lever. For bread-right/toaster-left, use right Grasp → right-to-left Handover → left slot placement; for bread-left/toaster-right, use left Grasp → left-to-right Handover → right slot placement. Select the source-side acquiring arm and toaster-side receiving arm together before the first acquisition. Whenever acquisition and insertion arms differ, complete the directional Handover for each slice before receiver placement.

Separate local control from delivery access: establishing a grasp answers whether that hand controls bread, not whether it can carry that bread into the toaster. Individual Grasp and slot-placement bindings do not themselves establish a same-arm complete route from the rack in this layout. Do not omit the pending transfer to test a grasp with direct slot placement. If transfer fails, restore missing slice control or continue the applicable Handover, retaining that slice and slot. Receiver approach to an airborne slice belongs to Handover, not shelf Grasp. Opening at the rack without transport leaves the slot empty and does not change access. Replan from an actual changed source position or access relation, not from a failing call alone. Retain both slice-to-slot obligations, actual controlled identity and remaining shelf slices.

### Arm coordination

Choose the source-side acquisition hand and toaster-side receiver together. Prefer right acquisition only when the actual bread access fits it; use the left-source/right-receiver mirror when appropriate. Keep each slice and slot through transfer, receiver placement and release; lower the lever after both insertions.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / into the toaster:**

Left arm alone supports Grasp "a slice of bread", "another slice of bread"; place_precise "the bread" (reference "into the first slot in the toaster"); place_precise "the bread" (reference "into the second slot in the toaster").

Right arm alone supports Grasp "a slice of bread", "another slice of bread"; place_precise "the bread" (reference "into the first slot in the toaster"); place_precise "the bread" (reference "into the second slot in the toaster").

Both arms jointly support Handover "the bread" (giver_arm="left"; receiver_arm="right"); Handover "the bread" (giver_arm="right"; receiver_arm="left"); these use one dual_arm entry.

**press object:**

Left arm alone supports operate_device "the toaster" (reference "pressing the lever"; device_goal_state="the lever reaches the bottom").

Right arm alone supports operate_device "the toaster" (reference "pressing the lever"; device_goal_state="the lever reaches the bottom").
