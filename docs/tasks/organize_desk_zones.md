# organize, desk zones

Key `organize/desk_zones`. Class: result.

**Read from the video:** which object goes into which zone round an open book, with left and right as the book's
reader sees them, not as the camera sees them. **Do:** place each object inside its zone without touching the book or
another object.

**Environment.** A mat with four printed zones (behind, left of, right of and in front of an open book) and four of ten desk
objects, at most two per zone. The book and the mat move together between environments.

**Mission.** An assignment of the four objects to zones.

**Success.** Each object rests inside its zone without crossing a border or touching the book or another object,
released and still for half a second, with the book and mat unmoved. Release and settle are checked by the strict
oracle evaluator and logged as diagnostics, while policy evaluation (`protocol_outcome`) grades required units,
forbidden wrong actions, and physical validity (see [evaluation.md](../evaluation.md)). **Progress:** the share of
objects moved into their assigned zones (excluding objects already starting in their assigned zone from the
denominator).

**Held out.** Five object-to-zone pairs, such as the marker behind the book.

**Splits** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10599 | 600 |
| validation | 10600-10629 | 30 |
| heldout_scene | 20000-20049 | 50 |
| unseen_combination | 30000-30049 | 50 |
| heldout_mission | 40000-40049 | 50 |

**Step budget:** 2,735 controls, from 690 oracle lengths (p95 911.55).

**Policy view.** The policy frame is rendered natively at 224 x 224 with the same vertical field of view as the 640 x
512 render, i.e. the central 512 x 512 square, as in the training data.

**Code.** `vifbench/families/organize/`; selected by `VIF_ORGANIZE_MISSION_TYPE=desk_zones`, which `robovif-eval` sets.
