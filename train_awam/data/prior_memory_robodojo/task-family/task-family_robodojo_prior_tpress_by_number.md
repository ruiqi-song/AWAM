---
id: task-family_robodojo_prior_tpress_by_number
scope: task-family
suite: robodojo
regime: prior
task_id: press_by_number
task_language: Press the two red buttons the required number of times according to
  the number cards, then press the blue button to confirm.
confidence: probable
---

# Task family memory

## Task definition

Read both number cards. Complete the left red-button count and confirm with blue, then complete the middle red-button count and confirm with blue again.

### Completion conditions

Button `0` is pressed exactly the number shown by `num0`, the blue confirm button is pressed, button `1` is pressed exactly the number shown by `num1`, the blue confirm button is pressed again.

## Task roles

Each number card specifies a count for its associated red-button group. The blue button confirms that group; red activation and blue confirmation are different events. Preserve both card-to-button assignments and their separate confirmations.

## Strategy

### Object order preference

Complete the left red group from its card, its blue confirmation, the middle red group from its own card, then its blue confirmation. Retain each group's actual cycles separately from attempts.

### Conditional route experience

Read and retain both card-to-button assignments. Complete left red → blue confirmation → middle red → blue confirmation, retaining each group's count and confirmation separately.

Use the returned tcp_height_trace to count TCP pressing movements: before_z_m is the height before the chunk, and z_m contains the actual TCP height after each executed step (28 values for a complete chunk). Follow the active Press arm's downward excursion and subsequent upward return while aligned over its selected button. Count one clear down-and-return once; button appearance changes are not required for this motion-based count. Do not count approach/transport motion unrelated to the button, numerical jitter, constant heights, or the number of tool calls.

A downward movement still awaiting return remains pending across chunks. Join step_range endpoints only across contiguous Press chunks; a rebound confirming an earlier descent completes that same movement rather than adding a new one. Reset or an unobserved interval breaks unfinished-motion continuity without erasing already counted cycles. Another downward excursion starts a new movement. If the trace is absent or incomplete, retain uncertainty instead of inventing a completed cycle. Reset/Observe and the other arm's motion do not increment the selected button's count.

Carry each group's target, counted TCP cycles, pending descent/return and blue status forward compactly. Complete the left target and its blue down-and-return, then the middle target and its blue down-and-return. Once these movements are counted, no prescribed Press remains; a nonterminal environment alone does not justify another Press or restarting a group. Correct a count only from specific contradictory motion evidence, preserving unaffected counts through occlusion, posture return and retries. TCP cycles count movements, not official button activation events: they prove neither activation success nor an irreversible official over-count. If the overall outcome remains unresolved, report that uncertainty without inventing missing presses or declaring the task unrecoverable.

### Arm coordination

Prefer the left arm for the first required manipulation after its target is identified and within reach.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**press object:**

Left arm alone supports Press "the red button in the middle", "the red button on the left".

Right arm alone supports Press "the blue button on the right".
