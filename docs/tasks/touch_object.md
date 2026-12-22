# Touch Object: press in order

Key `touch_in_order/object` (level variable `VIF_TOUCH_LEVEL=easy`, set by `robovif-eval`). Class: process, sequence.

**Read from the video:** which 3-5 of the 4-8 toys on the table were pressed, and in what order. **Do:** press each
toy cleanly and touch nothing else.

**Environment.** Four to eight toys, each one of 16 procedurally generated shapes (animals, a robot and others), stand on
spring-loaded slides on a table. A pressed toy squashes and springs back. Until it is pressed a toy looks like
mildly frosted silicone; from the accepted press on it lights up like a silicone night-light and stays lit, so the
progress is visible in the environment but the order is not. Between the instruction environment and the test environment the toys are
rearranged.

**Mission.** An ordered list of 3-5 toy identities. The three siblings of a test case name the same toys in different
orders.

**Success.** Over the whole rollout the recorded presses equal the mission's list exactly: no missing, extra or
repeated press and no press on another toy. A toy touched by any part of the robot counts, not only by the fingertips.
**Progress:** the presses that are right and in order before the first error, as a fraction of the list.

**Held out.** The toys bee, chick, fish and snail appear in no training environment at all; every held-out mission presses
at least one of them.

**Splits** (environment seeds, inclusive):

| Split | Seeds | Cases | Notes |
|---|---|---:|---|
| train | 10000-10599 | 600 | training environments |
| validation | 10600-10629 | 30 | checkpoint selection only |
| heldout_scene | 11000-11049 | 50 | each case reuses the toys, selection and three orders of a training case in a new layout |
| heldout_mission | 12000-12049 | 50 | at least one held-out toy per mission |
| unseen_combination | none | | |

**Step budget:** 884 controls (44.2 s), from 390 oracle lengths over 130 admitted test cases.

**Example.** Held-out environment seed 11000 is the test case used in the [README](../../README.md): toys whale, penguin,
cat and robot; siblings press penguin-cat-robot-whale, whale-penguin-cat-robot and whale-robot-cat-penguin.
`python examples/show_case.py touch_in_order/object heldout_scene 11000 --render` prints it from the generator and
renders its three video instructions (231, 230 and 238 frames).

**Policy view.** The policy frame is rendered natively at 224 x 224 with the same vertical field of view as the 640 x
512 render, i.e. the central 512 x 512 square, as in the training data.

**Code.** Generator `vifbench/families/touch_in_order/generator.py`, oracle `oracle.py`, judge `evaluator.py`, split
`split.py`; toys in `vifbench/envs/touch_toys.py` and `vifbench/envs/toys.py`.
