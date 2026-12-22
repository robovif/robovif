# block_build, bridge

Key `block_build/bridge`. Class: result.

**Read from the video:** the number of openings (one to three), the common pier height (one to three cubes) and the
order of beam colours read from the house end. **Do:** stack cubes and lay beams so that every beam is supported at
both ends.

**Environment.** Cubes and coloured beams beside a building mat; a small toy house at one end of the mat marks where the
bridge is read from. The mat moves between environments but is never turned.

**Mission.** The bridge's openings, pier height and beam colour order.

**Success.** That bridge stands on the mat, released and settled, every beam supported at both ends, unused pieces
apart in the supply area. Release and settle are checked by the strict oracle evaluator and logged as diagnostics,
while policy evaluation (`protocol_outcome`) grades required units, forbidden wrong actions, and physical validity
(see [evaluation.md](../evaluation.md)). **Progress:** pieces correctly placed and supported, as a fraction of the
bridge's pieces.

**Held out.** Five ordered pairs of adjacent beam colours. All 345 training-eligible missions are used in training,
so this mission type has no unseen-combination split.

**Splits** (environment seeds, inclusive; the schedules are published in `allocations/bridge.json`):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10599 | 600 |
| validation | 10600-10629 | 30 |
| heldout_scene | 20000-20049 | 50 |
| heldout_mission | 30000-30049 | 50 |
| unseen_combination | none | |

**Step budget:** 4,255 controls, from the oracle on every case of the validation and test splits and the first 50
training cases (540 oracle lengths, p95 1,418.25).

**Notes.** A small C library restores MuJoCo's box-box penetration distance for the construction models (the fix of
upstream MuJoCo 3.4.0, confined to these models); it is compiled with the system C compiler at first use and cached.
The step-budget receipt records the toolchain it was measured with; see [reproducibility.md](../reproducibility.md).

**Policy view.** The policy frame is rendered natively at 224 x 224 with the same vertical field of view as the 640 x
512 render, i.e. the central 512 x 512 square, as in the training data.

**Code.** `vifbench/families/block_build/` (generator, construction oracle, evaluator, split, `collision.py` and
`native_box/`, `construction_budget.py` with `construction_step_budget.json`).
