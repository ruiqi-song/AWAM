---
id: task-family_robodojo_prior_thang_mugs
scope: task-family
suite: robodojo
regime: prior
task_id: hang_mugs
task_language: Hang all the mugs on the mug rack.
confidence: probable
---

# Task family memory

## Task definition

Hang all the mugs on the mug rack.

### Completion conditions

Hang and release all three mugs securely on the rack.

## Task roles

Each mug is a source item, and its compatible rack location is the destination. Preserve mug identity and handle-to-rack relation; current image side is not a replacement for that correspondence.

## Strategy

### Object order preference

Handle each mug through hanging and release, retaining any explicitly deferred mug as unfinished. Common three-mug arm routes are right-left-left and right-right-left: prefer right-arm handling first and a final left-arm placement when source and rack access fit. Select the second handling arm from that mug and destination approach; generic rack references do not define fixed hook or color order.

### Conditional route experience

Locate each of the three mugs and an available compatible rack support. Select acquisition and hanging arms from both mug position and destination approach: use the reviewed left-side route for rack-left mugs and right-side route for rack-right mugs when applicable. Bind one physical mug before acquisition, establish its handle-to-rack relation and release without disturbing the other mugs. A Grasp that slides or knocks neighboring mugs has not completed their hanging; retain their changed locations and keep the active mug pending. Do not interpret two displaced mugs as two handled mugs. If it rests against a peg or another mug instead of hanging by the handle, repair that mug’s relation before treating it as complete. Use the published generic mug object roles in calls; keep color and current instance location in the visual reasoning.

Account for all three distinct mugs through their actual handle-to-peg support; a previously observed mug now hidden or displaced remains unaccounted for rather than completed. Retain each mug's support separately from a release near the rack. A mug standing on the table at the rack base remains unhung; handling another mug supplies no new support evidence for it.

### Arm coordination

Establish handle-to-hook support and release for each mug without disturbing previously hung mugs; preserve actual control responsibilities when deferring an unfinished mug.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / on the mug rack:**

Left arm alone supports Grasp "a mug"; place_precise "the mug" (reference "on the mug rack").

Right arm alone supports Grasp "a mug"; place_precise "the mug" (reference "on the mug rack").
