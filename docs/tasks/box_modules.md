# Box Modules (basic and advanced)

Keys `box_modules/basic` and `box_modules/advanced`. Class: result.

**Read from the video:** the target column-height profile. Basic: 6 boxes in 3 columns. Advanced: 10 boxes in 5
columns. At most 3 boxes stand in a column. **Do:** restack identical open boxes into that profile.

**Environment.** Identical open boxes stacked in columns in the family's own room. The video
instruction starts from the test episode's own initial layout and shows a minimum-move path to the profile, so copying
the shown moves is the mission. The arm motion and the boxes are kinematic, as in the training data.

**Mission.** A column-height profile.

**Success.** The released boxes fill exactly the profile's cells and none is held. **Progress:** the evaluator's own
score: the profile's cells filled, net of boxes that broke the stack.

**Held out.** Whole target profiles (3 of 10 on basic, 20 of 101 on advanced). A held-out profile may still occur as
the initial layout of a training environment, never as a training mission.

**Splits (basic)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 910 recorded seeds from 13000 | 910 |
| validation | 13400-13429 | 30 |
| heldout_scene | 14000-14049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Splits (advanced)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 793 recorded seeds from 13000 | 793 |
| validation | 13400-13429 | 30 |
| heldout_scene | 14000-14049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Step budget:** 1,669 controls (basic), 2,335 controls (advanced).

**Policy view.** The family renders 640 x 512; the policy frame is the whole frame resized to 224 x 224 with
`cv2.INTER_AREA`, as in its training data.

**Code.** `vifbench/families/box_modules/`.
