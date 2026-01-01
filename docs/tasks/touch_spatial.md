# Touch Spatial: press by position

Key `touch_in_order/spatial` (level variable `VIF_TOUCH_LEVEL=hard`, set by `vif-eval`). Class: process, sequence.

**Read from the video:** which of 8-15 identical toys were pressed, and in what order, by position only. **Do:** press
them, among many close neighbours, and touch nothing else.

**Environment.** Touch Object's table, spring-slide toys, press response, light-up cue, robot, oracle and judge, with two
differences. The test environment holds 8-15 toys of one kind standing directly on the table, at least 8 cm apart (Touch Object:
12 cm), so they can only be told apart by where they stand. The instruction environment keeps the test arrangement up to an
independent jitter of at most 4 mm per toy, and the video always shows another kind of toy than the test environment: the
policy must match by position, not by appearance.

**Mission.** An ordered list of 3-5 of these toys. Reproducing the shown positions and order is the mission.

**Success and progress** as in [Touch Object](touch_object.md).

**Held out.** The table is cut into 3 x 3 zones and 8 ordered zone-to-zone transitions are reserved: no training
mission makes a reserved transition between consecutive presses, and every held-out mission makes one. Training uses
12 toy kinds; both held-out splits show one of the four held-out toy kinds of Touch Object in the video, the test
environment or both.

**Splits** (environment seeds, inclusive):

| Split | Seeds | Cases | Notes |
|---|---|---:|---|
| train | 10000-10599 | 600 | training environments |
| validation | 10600-10629 | 30 | checkpoint selection only |
| heldout_scene | 11000-11049 | 50 | a training mission (its pressed toys at their exact positions, same three orders) among newly placed other toys |
| heldout_mission | 12000-12049 | 50 | one reserved transition per mission |
| unseen_combination | none | | |

**Step budget:** 860 controls, from 390 oracle lengths over 130 admitted test cases.

**Known caveat.** The case generator refuses a whole case when any sibling's video instruction crosses a reserved
transition (because of the instruction jitter). On the train split this refuses 10 training environments (10202, 10204,
10289, 10290, 10304, 10340, 10358, 10547, 10548, 10555) whose other siblings are in the training data; exclude them
from any train-split evaluation. Held-out environment seed 11046 is also refused by this guard.

**Policy view.** The policy frame is rendered natively at 224 x 224 with the same vertical field of view as the 640 x
512 render, i.e. the central 512 x 512 square, as in the training data.

**Code.** As Touch Object; the spatial path is selected by the level, and `vifbench/families/touch_in_order/position_language.py`
words the positions for the language side benchmark.
