---
id: task-family_robodojo_prior_tsolve_equation
scope: task-family
suite: robodojo
regime: prior
task_id: solve_equation
task_language: Complete the equation by selecting the correct missing number or operator
  and placing it on the pad, then reset the robot arm.
confidence: probable
---

# Task family memory

## Task definition

Complete the equation by selecting the correct missing number or operator and placing it on the pad, then reset the robot arm.

### Completion conditions

The correct missing number/operator piece is placed on the missing mat.

Official comment: Each digit must remain within the permitted rotational tolerance relative to its initial pose.

Task clarification: The source object wording "the minor mark" is retained literally. It does not establish a universal missing symbol or answer.

## Task roles

The displayed equation specifies a missing operand or operator. Candidate pieces include alternatives; the selected piece must satisfy the current equation, not repeat an example answer.

## Strategy

### Object order preference

Solve the current equation and identify the required answer piece before selecting a manipulation route. Keep that answer pending when its exact capability is missing.

### Conditional route experience

Read the current equation, solve for its missing operand or operator and locate the matching piece among distractors. Use available manipulation bindings to acquire that piece and precisely place it on the missing pad with the required orientation. Bind "the minor mark" only when source-supported identity matches the required answer piece; the source wording alone does not identify an arbitrary numeral or operator. Retain the solved answer separately from manipulation availability, and report the specific missing binding when they do not match. Acquire actual control before precise placement; placement transports the acquired answer rather than acquiring an unheld piece.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

Left arm alone supports Grasp "the minor mark"; place_precise "the minor mark" (reference "on the empty pad").
