# organize, copy the placement

Key `organize/copy_placement`. Class: result.

**Read from the video:** which of four objects goes into which of four receptacles. **Do:** four pick-and-place
moves of varied everyday shapes.

**Environment.** Four objects and four receptacles on a table. The objects come from 30 everyday kinds. The training
receptacles are a shallow bowl, a white plate, a wooden tray and a cork mat. Between the instruction environment and the test
environment the table is rearranged.

**Mission.** An assignment of the four objects to the four receptacles.

**Success.** Each object rests anywhere inside its receptacle, released, and nothing moves for half a second. On a
flat receptacle the whole projected footprint of the object must lie within it (inside the placemat's hem, or on the
board's main square, not its handle), with its lowest point within 2 mm of the top. Release and settle are checked by
the strict oracle evaluator and logged as diagnostics, while policy evaluation (`protocol_outcome`) grades required
units, forbidden wrong actions, and physical validity (see [evaluation.md](../evaluation.md)). **Progress:** the share
of objects in their assigned receptacles.

**Held out.** Five object kinds (pear, banana, hammer, strawberry, grapes) and two receptacle kinds (a placemat and a
cutting board) are kept out of every organize training environment and video. Every published held-out-mission case
contains at least one held-out receptacle.

**Scale.** The mission space has C(30,4) x C(6,4) x 4! = 9,865,800 missions; 303,600 are training-eligible. Training
uses 1,800 distinct eligible missions, and 150 eligible missions are kept back as the unseen-combination pool.

**Splits** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10599 | 600 |
| validation | 10600-10629 | 30 |
| heldout_scene | 20000-20049 | 50 |
| unseen_combination | 30000-30049 | 50 |
| heldout_mission | 40000-40049 | 50 |

**Step budget:** 2,085 controls, from 689 oracle lengths (p95 695).

**Policy view.** The policy frame is rendered natively at 224 x 224 with the same vertical field of view as the 640 x
512 render, i.e. the central 512 x 512 square, as in the training data.

**Code.** `vifbench/families/organize/` (generator, oracle, evaluator, split, `allocation.json`, `budget.json`);
the mission type is selected by `VIF_ORGANIZE_MISSION_TYPE=copy_placement`, which `robovif-eval` sets.
