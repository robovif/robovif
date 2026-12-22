# Bookcase Shelves (basic and advanced)

Keys `bookcase_shelves/basic` and `bookcase_shelves/advanced`. Class: result.

**Read from the video:** where the boards go. Basic: which 2 or 3 of 8 shelf positions take a board. Advanced: the
exact pin holes of 4 or 5 boards on three columns of ten pin holes, at least four hole pitches apart in a column; one
hole off fails. **Do:** pick up boards and set them on their positions.

**Environment.** A bookcase in its own room, seen by the family group's fixed camera, and loose boards for the robot to place. Between the instruction environment and the test environment, the bookcase stays fixed in place while its shelf-slot or pin-hole heights shift vertically; its shelf structure stays square to the bookcase.

**Mission.** A set of board positions (basic: shelf slots; advanced: pin holes).

**Success.** The released boards occupy exactly the named positions, no other, and none is held. **Progress:** the
evaluator's own score: the share of positions filled, with half credit for a board one hole off.

**Held out.** Whole position sets: a held-out mission's set never occurs in training.

**Splits (basic)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | published training pool | — |
| validation | 10400-10429 | 30 |
| heldout_scene | 11000-11049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Splits (advanced)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | published training pool | — |
| validation | 10400-10429 | 30 |
| heldout_scene | 11000-11049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Step budget:** 1,518 controls (basic), 2,430 controls (advanced).

**Policy view.** This family group renders 640 x 512; the policy frame is the whole frame resized to 224 x 224 with
`cv2.INTER_AREA`, as in its training data.

**Code.** `vifbench/families/bookcase_shelves/` and `vifbench/envs/bookcase_arm.py`.
