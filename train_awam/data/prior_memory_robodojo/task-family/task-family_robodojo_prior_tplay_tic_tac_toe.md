---
id: task-family_robodojo_prior_tplay_tic_tac_toe
scope: task-family
suite: robodojo
regime: prior
task_id: play_tic_tac_toe
task_language: Play tic-tac-toe as the first player and fill the board with the opponent.
confidence: probable
---

# Task family memory

## Task definition

Play tic-tac-toe as the first player and fill the board with the opponent.

### Completion conditions

Place all five O pieces on valid board cells at the required height and release them. Wait for the opponent arm to finish before policy movement.

## Task roles

The controlled two-arm robot owns the near-side O rings; the far-side opponent owns the X pieces. Board cells are destinations whose occupancy changes over turns. Preserve placed marks and distinguish source-ring order from the chosen empty destination cell. Choose the next legal destination from the current board and turn; choose the handling route for that destination afterward.

## Strategy

### Object order preference

Choose the next policy mark only in the current permitted turn, with its destination grounded in actual legal board occupancy. A failed placement remains the same pending turn; wait for the opponent before a new policy mark.

### Conditional route experience

Place five policy O rings alternately with the opponent's four X pieces. On the current permitted turn, choose one source ring and a supported empty destination cell from actual board occupancy. Retain that ring and cell through acquisition, placement and release. Change a cell choice when updated occupancy or placement feasibility requires it, explicitly retaining the same pending turn. A missed, off-board or overlapping O requires repair of that physical ring and placement. Distinguish that ring from the remaining source rings: the binding "a mark on the table" does not establish that a new supply acquisition recovered a ring already on the board. If the intended misplaced instance cannot be selected by an applicable supported binding, retain the repair limitation and current turn instead of consuming another source ring as its replacement.

After a valid O placement at board height with release, Observe until a new X is released in a previously empty cell and the opponent finishes retreating into its waiting posture. An unchanged board or elapsed Observe callbacks leaves the next policy turn pending. An opponent that has not moved may motivate checking the prior O placement; it supplies neither a new X event nor permission to fill another cell with a new ring. Reconcile actual occupancy after each observation and preserve prior marks during repair. After the fifth O fills the board, no further X is expected; completion is the filled board rather than an earlier winning line, and native termination determines success.

### Arm coordination

Default to left-arm handling of the first two supply rings. For the central third ring, choose the arm from its actual supply position and supported approach; prefer right for the final two right-side rings. Retain the acquiring arm through its supported placement. An unsuccessful placement does not establish a completed policy turn. A ring moved off its source remains that same unplaced ring; account for its actual location before selecting another supply ring. A destination cell alone does not assign the acquisition arm. Preserve the same pending ring, cell and permitted turn through repair.

## Capabilities

Establish the required object, destination and order from the current task and scene first; then use these bindings to choose an applicable route for that already identified work.

### Supported Primitive compositions

**place objects / on the bottom-left cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the bottom-left cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the bottom-left cell").

**place objects / on the bottom-middle cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the bottom-middle cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the bottom-middle cell").

**place objects / on the bottom-right cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the bottom-right cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the bottom-right cell").

**place objects / on the center cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the center cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the center cell").

**place objects / on the middle-left cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the middle-left cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the middle-left cell").

**place objects / on the middle-right cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the middle-right cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the middle-right cell").

**place objects / on the top-left cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the top-left cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the top-left cell").

**place objects / on the top-middle cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the top-middle cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the top-middle cell").

**place objects / on the top-right cell:**

Left arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the top-right cell").

Right arm alone supports Grasp "a mark on the table"; place_precise "the mark" (reference "on the top-right cell").
