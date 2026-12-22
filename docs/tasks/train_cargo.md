# train_cargo

Key `train_cargo/load`. Class: process, sequence.

**Read from the video:** which crates go onto which car and in what order from bottom to top. Upper crates cover the
labels of the crates below, so the order underneath can only be read from the video. **Do:** up to six pick-and-place
moves, stacking crates on the cars.

**Environment.** A locomotive and three flat cars on a short straight track, and six neutral wooden crates lying loose on the
table, each with a coloured label on its top face only. The train moves between environments but is never turned.

**Mission.** One to three named cars (by their place behind the locomotive), each loaded with crates in a given order
from bottom to top: up to six crates, at most three per car. Unused crates stay where they started.

**Success.** Every crate of the mission rests in its car and stack position, supported by the car (floor or guide
rails) or by the crate below, within 7 mm in plan (its footprint stays over its own car's deck; the next car is 90 mm
away), 5 mm in height (the 4 mm guide rail plus 1 mm) and 8 degrees of tilt. A stacked crate that shows the label below
it fails. Unused crates must stay within 3 mm and 1 mm of where they started. **Progress:** crates correctly placed
and supported, as a fraction of the mission's crates.

**Held out.** Five ordered lower-to-upper crate-colour pairs. Training uses 1,800 distinct missions, each once; 150
eligible missions form the unseen-combination pool.

**Splits** (environment seeds, inclusive; schedules in `allocations/train_cargo.json`):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10599 | 600 |
| validation | 10600-10629 | 30 |
| heldout_scene | 20000-20049 | 50 |
| heldout_mission | 30000-30049 | 50 |
| unseen_combination | 40000-40049 | 50 |

**Step budget:** 1,641 controls, from the oracle on every case of the validation and test splits and the first 50
training cases (690 oracle lengths, p95 547).

**Policy view.** The policy frame is rendered natively at 224 x 224 with the same vertical field of view as the 640 x
512 render, i.e. the central 512 x 512 square, as in the training data.

**Code.** `vifbench/families/train_cargo/` (generator, oracle, evaluator, split, `budget.py` with `step_budget.json`).
