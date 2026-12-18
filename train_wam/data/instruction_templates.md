# RoboDojo 指令模板规范

## Primitive 模板

每个模板生成一条自然、完整的英文祈使句。`{arm}` 展开为 `the left arm` 或 `the right arm`；对象槽位使用完整名词短语，例如 `the blue block`。模板不额外添加冠词。可选槽位为空时，连同连接词一起省略。

| Primitive | 槽位 | 优化后的模板 | 例句 |
|---|---|---|---|
| Grasp | target、arm | `Grasp {target} with {arm}.` | Grasp the blue block with the left arm. |
| Carry | target、destination、arm | `Move {target} {destination} with {arm}.` | Move the pen holder to the middle of the table with the left arm. |
| Close | target、arm | `Close {target} completely with {arm}.` | Close the egg holder completely with the right arm. |
| Handover | target、giver_arm、receiver_arm | `Pass {target} from the {giver_arm} arm to the {receiver_arm} arm, releasing it only after the receiving arm holds it.` | Pass the coin from the right arm to the left arm, releasing it only after the receiving arm holds it. |
| Hold | target、arm；hold_relation 可选 | 无关系：`Hold {target} with {arm}.`；有关系：`Hold {target} {hold_relation} with {arm}.` | Hold the pen holder steady with the left arm. |
| Place | target、placement_relation、arm；precise 默认 false | 普通：`Place {target} {placement_relation} with {arm}.`；精确：`Precisely place {target} {placement_relation} with {arm}.` | Precisely place the block on the first pad with the right arm. |
| Pour | contents、source、receiver_container、arm | `Pour {contents} from {source} into {receiver_container} with {arm}.` | Pour the balls from the cup into the vase with the left arm. |
| Twist | target、axis_reference、direction、arm | `Twist {target} {direction} around the axis of {axis_reference} with {arm}.` | Twist the blue nut clockwise around the axis of the blue screw with the left arm. |
| Press | target_part、arm；press_goal 可选 | 无目标：`Press {target_part} with {arm}.`；有目标：`Press {target_part} with {arm} to {press_goal}.` | Press the red button with the left arm to activate the switch. |
| Push | target、push_goal、arm | `Push {target} {push_goal} with {arm}.` | Push the tile over with the right arm so that it lies flat. |
| Strike | target、tool、arm | `Use {arm} to strike {target} with {tool}.` | Use the left arm to strike the first xylophone key with the mallet. |
| Insert | object、target、arm | `Insert {object} into {target} with {arm}.` | Insert the key into the keyhole with the left arm. |
| Use_tool | tool、effect、target、goal、arm | `Use {tool} with {arm} to {effect} {target} {goal}.` | Use the broom with the right arm to sweep the blocks into the dustpan. |
| operate_device | device、control_action、arm；device_goal_state 可选 | 无目标：`Operate {device} with {arm} by {control_action}.`；有目标：`Operate {device} with {arm} by {control_action} until {device_goal_state}.` | Operate the toaster with the left arm by pressing the lever until the lever reaches the bottom. |
| Observe | 无 | `Observe.` | Observe. |
| Reset | 无 | 不生成操作指令。 | — |
| inactive | 无 | 不生成指令。 | — |

### 槽位的自然语言形式

| 槽位 | 应填写的语言形式 | 合适的值 | 避免的值或表达 |
|---|---|---|---|
| target、object、tool、source、contents、receiver_container、device、target_part、axis_reference | 完整名词短语；需要时包含对象部位 | `the blue block`、`the bottle cap`、`the blocks` | 模板固定加 the，导致 `the the block` |
| destination | 完整目的地短语，包含介词 | `to the middle of the table` | 只有 `table` |
| placement_relation | 完整放置关系短语，包含介词 | `on the first pad`、`into the pen holder` | 只有 `first`、`pen holder` |
| hold_relation | 可直接跟在对象后的状态或关系短语 | `steady`、`upright`、`in position to receive the blocks` | `keep it stable`，拼成 `Hold the holder keep it stable ...` |
| precise | true / false；true 时只修饰 Place | `Precisely place ...` | 句末孤立的 `, precisely` |
| direction | 方向副词 | `clockwise`、`anticlockwise` | `in a clockwise direction` 等冗长表达 |
| press_goal | 不带 to 的动词原形短语；to 由模板提供 | `activate the switch` | `to activate the switch`，导致 `to to ...` |
| push_goal | 可接在对象后的方向或结果短语 | `to the center of the table`、`over so that it lies flat` | 只有 `center`，或重复 `push the tile ...` |
| effect | 动词原形，不重复工具和对象 | `sweep` | `sweeping`、`sweep the blocks` |
| goal | 工具操作的目的地或结果短语 | `into the dustpan` | 重复完整任务句 |
| control_action | 动名词短语，by 由模板提供 | `pressing the lever` | `by pressing the lever`，导致 `by by ...` |
| device_goal_state | 可接在 until 后的完整状态从句 | `the lever reaches the bottom` | 只有 `bottom` |

源 Press 的 `press_goal=once` 表达次数，使用 `Press {target_part} once with {arm}.`，不拼为 `to once`。

Push 的 `push_goal` 若包含 `so that` 结果从句，将执行臂放在该从句之前。例如 `push_goal=over so that it lies flat` 展开为 `Push the tile over with the right arm so that it lies flat.`，避免句末执行臂被误解为修饰物体状态。只有目的地短语时直接使用基本模板，例如 `Push the block to the center of the table with the right arm.`

Grasp 保留 `Grasp`，不统一改成包含抬起含义的 `Pick up`。Place 的 precisely 放在 place 前；Use_tool 的执行臂紧跟工具，避免长句末尾的 with 短语归属不清。Strike 使用 `Use {arm} to strike ... with {tool}`，清楚区分执行臂与工具。

## 双臂组合模板

参考 BiCoord 的自然语言形式，普通双臂指令使用 `, and` 连接；共同执行同一个动作时使用 `Use both arms to ...`。每个组合只有末尾一个句号。

| 组合情况 | 模板 | 例句 |
|---|---|---|
| 只有一臂执行操作，另一臂为 Reset 或 inactive | 直接使用工作侧的 Primitive 模板；Reset 不添加子句，不阻断组合。 | Grasp the blue block with the left arm. |
| 两臂执行不同动作或操作不同物体 | `{left_clause}, and {right_clause}.` | Grasp the red block with the left arm, and place the blue block on the tray with the right arm. |
| 一臂保持，另一臂操作 | `{left_clause}, and {right_clause}.` | Hold the pen holder steady with the left arm, and precisely place the pen into the pen holder with the right arm. |
| 同一物体，不同动作或不同部位分工 | 保留两个带执行臂的子句，用 `, and` 连接。 | Grasp the left end of the wooden board with the left arm, and grasp its right end with the right arm. |
| 两臂共同抓取同一个物体 | `Use both arms to grasp {target}.` | Use both arms to grasp the wooden board. |
| 两臂共同搬移同一个物体 | `Use both arms to move {target} {destination}.` | Use both arms to move the wooden board to the middle of the table. |
| 两臂共同放置同一个物体 | `Use both arms to place {target} {placement_relation}.` | Use both arms to place the wooden board on the two supports. |
| 两臂共同精确放置同一个物体 | `Use both arms to precisely place {target} {placement_relation}.` | Use both arms to precisely place the wooden board on the two supports. |
| 两臂共同保持同一个物体 | `Use both arms to hold {target}[ {hold_relation}].` | Use both arms to hold the wooden board steady. |
| 两臂共同执行其他同一动作 | `Use both arms to {shared_verb_phrase}.` | Use both arms to close the lid completely. |
| 双臂交接同一个物体 | 使用一次 Handover 模板，不重复拼接左右泳道。 | Pass the coin from the right arm to the left arm, releasing it only after the receiving arm holds it. |
| 两臂均 Observe | 只生成一次 `Observe.` | Observe. |
| 两侧均无操作指令 | 不生成组合指令。 | — |

### 组合时的语言规则

- `left_clause`、`right_clause` 去掉各自末尾的句号，按左臂、右臂顺序连接。右侧仅把模板开头的动词或副词改为小写，槽位中的专名与编号不变。例如 `Precisely place ...` 变为 `..., and precisely place ...`。
- 共享句中的 `shared_verb_phrase` 使用不带执行臂的完整动词短语。句首已有 `Use both arms to`，句末不再重复 `with both arms`。
- 同一物体、同一动作、相同动作参数且没有需要分别表达的角色时，合成共享句。仅仅物体相同，不能删掉不同动作、不同部位或不同目的地的分工。
- `precisely` 只修饰所属 Place 子句。独立双臂动作中，不把右臂的精确要求移到整个组合句首。
- `, and` 连接当前两项动作，不添加 `then`、`at the same time` 或同时完成的附加要求。
- `collaborate` 不直接拼入英文；通过共享句或两个明确分工的子句表达合作。

### 组合例句

**左手保持，右手使用工具：**

`Hold the dustpan in position to receive the blocks with the left arm, and use the broom with the right arm to sweep the blocks into the dustpan.`

**共同操作一个物体，但动作不同：**

`Hold the bottle steady with the left arm, and twist the cap clockwise around the axis of the bottle neck with the right arm until the cap is fully tightened.`

**共同执行一个放置动作：**

`Use both arms to precisely place the bottom edge of the shirt over its upper half.`

标注与 Primitive 动作接口：`collaborate=true` 的成对相同动作合并为单个 `both`；独立动作保留 `left/right`。`Place.precise=true` 转成 `place_precise` 类别；`collaborate`、`precise`、`Pour.contents` 不进入公开 Primitive parameters。原标注与 normalized_lanes 保留供追溯，模型指令仍由同一源模板生成。Twist 只表达对象、轴参考、旋转方向和操作臂，不使用 goal_condition 或角度终止从句；旧标注中的该字段只保留作溯源。
