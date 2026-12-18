---
id: task-family_robodojo_prior_tdeposit_coin
scope: task-family
suite: robodojo
regime: prior
task_id: deposit_coin
task_language: Pick up the coin from the holder and insert it precisely into the coin
  bank.
confidence: probable
---

# Task family memory

## Task definition

Pick up the coin from the holder and insert it precisely into the coin bank.

### Completion conditions

The coin bounding box is inside the coin bank slot region.

## Task roles

The coin is the item to acquire; its initial holder is a source support, and the coin-bank slot is the final receptacle. A handover changes the controlling arm, not the coin identity or deposit goal.

## Strategy

### Object order preference

The coin remains the single pending item through acquisition, transfer and deposit; keep the same coin and bank destination after a drop.

### Conditional route experience

Choose the depositing arm from the coin bank position: prefer the right arm for a bank on the right side of the table and the left arm for a bank on the left, accounting for current reach and slot alignment. When coin-right/bank-left geometry applies, prefer right Grasp, right-to-left Handover and left place_precise. Choose acquisition from the coin position; when acquisition and depositing arms differ, transfer the controlled coin through the supported Handover first. For coin-left/bank-right geometry, use left Grasp, left-to-right Handover and right place_precise; mirror for the opposite layout. After a drop, reacquire the same coin and retain the bank-side depositing role, transferring control when the owners differ. Keep the slot-containment goal pending until the coin enters it.

Track the same coin against its original holder, each actual hand and the bank slot. A coin still independently in the holder is unacquired even when a nearby gripper is closed. After failed transfer, restore the actual missing control before deposit; a new hand command does not itself establish new ownership.

### Arm coordination

Prefer the right arm for the first required manipulation after its target is identified, reachable and ready. Receiver takeover changes coin ownership; the coin-bank slot remains the destination.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**acquire objects:**

Left arm alone supports Grasp "the coin".

Right arm alone supports Grasp "the coin".

**handover:**

Both arms jointly support Handover "the coin" (giver_arm="left"; receiver_arm="right"); Handover "the coin" (giver_arm="right"; receiver_arm="left"); these use one dual_arm entry.

**place objects / into the coin bank:**

Left arm alone supports place_precise "the coin" (reference "into the coin bank").

Right arm alone supports place_precise "the coin" (reference "into the coin bank").
