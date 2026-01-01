# block_build, castle

Key `block_build/castle`. Class: result.

**Read from the video:** the gatehouse height, the watchtower height and the three battlement colours from left to
right as seen from outside the gate. **Do:** build a gatehouse of two towers joined by a lintel, and a separate
watchtower.

**Environment.** Cubes, lintels and coloured battlement pieces beside a building mat with a painted path that marks the
outside of the gate. The mat moves between environments but is never turned.

**Mission.** Gatehouse height, watchtower height and battlement colours.

**Success.** The lintel rests on both gate towers, the doorway stays open, heights and colours match, everything is
settled and released, unused pieces apart. **Progress:** pieces correctly placed and supported, as a fraction of the
castle's pieces.

**Held out.** Five ordered pairs of left and middle battlement colours.

**Splits** (environment seeds, inclusive; schedules in `allocations/castle.json`):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10599 | 600 |
| validation | 10600-10629 | 30 |
| heldout_scene | 20000-20049 | 50 |
| heldout_mission | 30000-30049 | 50 |
| unseen_combination | 40000-40049 | 50 |

**Step budget:** 3,786 controls, from the oracle on every case of the validation and test splits and the first 50
training cases (687 passing oracle lengths of 690, p95 1,261.7).

**Known caveat.** Held-out mission seed 30011 is refused by the construction planner; it is refused when the frozen
test set is built.

**Policy view.** The policy frame is rendered natively at 224 x 224 with the same vertical field of view as the 640 x
512 render, i.e. the central 512 x 512 square, as in the training data.

**Code.** As [bridge](block_build_bridge.md).
