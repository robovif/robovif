# Paper Cut (basic and advanced)

Keys `paper_cut/basic` and `paper_cut/advanced`. Class: result.

**Read from the video:** the positions and orientations of paper cutouts on a window pane. Basic: two cutouts.
Advanced: four. **Do:** pick each cutout with a suction cup and stick it on the vertical pane.

**Environment.** A window pane in the family's own room, with paper cutouts laid
out for picking. The robot carries a suction cup instead of a gripper. The arm motion and the cutouts are kinematic,
as in the training data.

**Mission.** One placement (position and rotation) per cutout.

**Success.** Each cutout is released within 20 mm of its position and within 15 degrees of upright, allowing for the
motif's symmetry. **Progress:** the evaluator's own score, graded per cutout.

**Held out.** Held-out missions are freshly sampled placements from cells reserved before training goals were sampled,
farther than the success tolerance from every training placement. Validation and held-out environments reuse
complete training arrangements.

**Splits (basic)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 758 recorded seeds from 10000 | 758 |
| validation | 10600-10629 | 30 |
| heldout_scene | 14000-14049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Splits (advanced)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 782 recorded seeds from 10000 | 782 |
| validation | 10600-10629 | 30 |
| heldout_scene | 14000-14049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Step budget:** 1,952 controls (basic), 3,429 controls (advanced).

**Policy view.** The family renders 640 x 512; the policy frame is the whole frame resized to 224 x 224 with
`cv2.INTER_AREA`, as in its training data.

**Code.** `vifbench/families/paper_cut/`.
