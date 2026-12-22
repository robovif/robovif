# Paper Cut (basic and advanced)

Keys `paper_cut/basic` and `paper_cut/advanced`. Class: result.

**Read from the video:** the positions and orientations of paper cutouts on a window pane. Basic: two cutouts.
Advanced: four. **Do:** pick each cutout with a suction cup and stick it on the vertical pane.

**Environment.** A window pane in the family group's own room, with paper cutouts laid
out for picking. The robot carries a suction cup instead of a gripper.

**Mission.** One placement (position and rotation) per cutout.

**Success.** Each cutout is released within 20 mm of its position and within 15 degrees of upright, allowing for the
motif's symmetry. **Progress:** the evaluator's own score, graded per cutout.

**Held out.** By default, held-out missions are freshly sampled placements rejected unless they lie farther than the
20 mm success tolerance from every training placement in `split_train_arrangements.json` (an optional reservation-slab
mode is also available). Validation and held-out environments reuse complete training arrangements.

**Splits (basic)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | published training pool | — |
| validation | 10600-10629 | 30 |
| heldout_scene | 14000-14049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Splits (advanced)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | published training pool | — |
| validation | 10600-10629 | 30 |
| heldout_scene | 14000-14049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Step budget:** 1,952 controls (basic), 3,429 controls (advanced).

**Policy view.** This family group renders 640 x 512; the policy frame is the whole frame resized to 224 x 224 with
`cv2.INTER_AREA`, as in its training data.

**Code.** `vifbench/families/paper_cut/`.
