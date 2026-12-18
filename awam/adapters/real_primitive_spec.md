# primitive 规范

### `arrange_numbers`

- Arrange the numbers from left to right to form the smallest possible number\.

### `complete_equation`

- Complete the equation by selecting the correct missing number from the given options\.

### `arrange_chess`

- Arrange the given chess pieces on the board to match the standard starting position\.

### `complete_openspace`

- Complete the word "openspace lab" by selecting the correct missing letters from the given options\.

### `spell_robotics`

- Arrange the letters to spell "robotics" in a row\.

### `stack_block`

- Stack the red block directly on top of the yellow block and keep the stack stable\.

---

## 分任务 Primitive 指令

### `arrange_numbers`

- Arrange the numbers from left to right to form the smallest possible number\.

- primitive：（left 同理）

    - Grasp the square 1 with the right arm\.

    - Place the square 1 on the left side of the table with the right arm\.

    - Grasp the square 2 with the right arm\.

    - Place the square 2 in the middle of the table with the right arm\.

    - Grasp the square 3 with the right arm\.

    - Place the square 3 on the right side of the table with the right arm\.

### `spell_robotics`

- Arrange the letters to spell "robotics" in a row\.

- primitive：

    - Grasp the letter R with the left arm\.

    - Place the letter R in position 1 of the word ROBOTICS with the left arm\.

    - Grasp the letter O with the left arm\.

    - Place the letter O in position 2 of the word ROBOTICS with the left arm\.

    - Grasp the letter B with the left arm\.

    - Place the letter B in position 3 of the word ROBOTICS with the left arm\.

    - Grasp the letter O with the left arm\.

    - Place the letter O in position 4 of the word ROBOTICS with the left arm\.

    - 左臂 Reset 与右臂抓取 T 同时执行，使用下面三行作为一条完整 instruction：

        

        ```Plain Text
        Perform both actions simultaneously:
        Return the left arm to its rest position.
        Grasp the letter T with the right arm.
        ```

    - Place the letter T in position 5 of the word ROBOTICS with the right arm\.

    - Grasp the letter I with the right arm\.

    - Place the letter I in position 6 of the word ROBOTICS with the right arm\.

    - Grasp the letter C with the right arm\.

    - Place the letter C in position 7 of the word ROBOTICS with the right arm\.

    - Grasp the letter S with the right arm\.

    - Place the letter S in position 8 of the word ROBOTICS with the right arm\.

        

### `complete_equation`

- Complete the equation by selecting the correct missing number from the given options\.

- 正常求解 primitive，数字 5：（left 同理）

    - Grasp the number 5 with the right arm\.

    - Place the number 5 to the right of the equals sign with the right arm\.

- 正常求解 primitive，数字 6：（left 同理）

    - Grasp the number 6 with the right arm\.

    - Place the number 6 to the right of the equals sign with the right arm\.

- 正常求解 primitive，数字 8：（left 同理）

    - Grasp the number 8 with the right arm\.

    - Place the number 8 to the right of the equals sign with the right arm\.

- **错误答案归位**仍属于 `complete_equation`。先看本轮开始时的算式：只有等号右侧的数字在当前算式中是错答案时，才用 `incorrect number`。目前归位示范均为右臂。

- 错误答案归位 primitive，数字 3：

    - Grasp the incorrect number 3 from the right of the equals sign with the right arm\.

    - Place the incorrect number 3 back in the options area with the right arm\.

- 错误答案归位 primitive，数字 5：

    - Grasp the incorrect number 5 from the right of the equals sign with the right arm\.

    - Place the incorrect number 5 back in the options area with the right arm\.

- 错误答案归位 primitive，数字 6：

    - Grasp the incorrect number 6 from the right of the equals sign with the right arm\.

    - Place the incorrect number 6 back in the options area with the right arm\.

- 错误答案归位 primitive，数字 8：

    - Grasp the incorrect number 8 from the right of the equals sign with the right arm\.

    - Place the incorrect number 8 back in the options area with the right arm\.

- 归位完成标准：错误数字放回候选区域即可，不要求固定落点。

    

### `arrange_chess`

- Arrange the given chess pieces on the board to match the standard starting position\.

- primitive：（left 同理；执行顺序及两个士的左右落点按实际示范填写，以下为一种示例）

    - Grasp a guard with the right arm\.

    - Place a guard at the bottom\-left of the rice grid with the right arm\.

    - Grasp the king with the right arm\.

    - Place the king at the middle of the bottom of the rice grid with the right arm\.

    - Grasp another guard with the right arm\.

    - Place another guard at the bottom\-right of the rice grid with the right arm\.

- 两个士的落点互换时，包含以下句式：（left 同理）

    - Place a guard at the bottom\-right of the rice grid with the right arm\.

    - Place another guard at the bottom\-left of the rice grid with the right arm\.

### `complete_openspace`

- Complete the word "openspace lab" by selecting the correct missing letters from the given options\.

- primitive：

- 第 1 个位置，O：

    - Grasp the letter O from the given options with the left arm\.

    - Place the letter O in position 1 of the word OPENSPACE with the left arm\.

- 第 2 个位置，第一个 P：

    - Grasp the letter P from the given options with the left arm\.

    - Place the letter P in position 2 of the word OPENSPACE with the left arm\.

- 第 3 个位置，第一个 E：

    - Grasp the letter E from the given options with the left arm\.

    - Place the letter E in position 3 of the word OPENSPACE with the left arm\.

- 第 4 个位置，N：

    - Grasp the letter N from the given options with the left arm\.

    - Place the letter N in position 4 of the word OPENSPACE with the left arm\.

- 第 5 个位置，S：

    - Grasp the letter S from the given options with the right arm\.

    - Place the letter S in position 5 of the word OPENSPACE with the right arm\.

- 第 6 个位置，第二个 P：

    - Grasp the letter P from the given options with the right arm\.

    - Place the letter P in position 6 of the word OPENSPACE with the right arm\.

- 第 7 个位置，A：

    - Grasp the letter A from the given options with the right arm\.

    - Place the letter A in position 7 of the word OPENSPACE with the right arm\.

- 第 8 个位置，C：

    - Grasp the letter C from the given options with the right arm\.

    - Place the letter C in position 8 of the word OPENSPACE with the right arm\.

- 第 9 个位置，最后一个 E：

    - Grasp the letter E from the given options with the right arm\.

    - Place the letter E in position 9 of the word OPENSPACE with the right arm\.

### `stack_block`

- Stack the red block directly on top of the yellow block and keep the stack stable\.

- primitive：（left 同理）

    - Grasp the red block with the right arm\.

    - Place the red block directly on top of the yellow block with the right arm\.
