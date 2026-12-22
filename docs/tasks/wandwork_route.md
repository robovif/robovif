# wandwork, route

Key `wandwork/route`. Class: process, unknown dynamics.

**Read from the video:** on which side, above or below, the wand's path passes each of the 3 or 4 rune stones on a
slanted board. **Do:** take the wand from a brass holder at one end of the board, draw it across to a ceramic goal
holder 410 mm away at the far end while keeping the tip on the board, and seat and release it there.

**Environment.** A slanted board with 3 or 4 rune stones, each carrying a distinct carved rune; the stones are rearranged
between the instruction environment and the test environment. The same two holders are used in every environment. Small glowing stars
appear along the tip's projected path and fade; stones stay unlit, and only the goal lights on success, so the path
cannot be read from the final image.

**Mission.** One side (above or below) per stone. It is the topology of the path between the two fixed ends: a wrong
side on any stone fails, loops and wraps fail, small wiggles do not matter, and distance from the stones does not
matter.

**Success.** The judge reduces the path to its sequence of crossings of disjoint upward cuts from the stones, checks
that the tip stayed in contact with the board, and rejects completed turns even when they are reversed later; the wand
must end seated in the goal holder and released. Final holder-seating and release are checked by the strict oracle
evaluator and logged as diagnostics, while policy evaluation (`protocol_outcome`) grades required units, forbidden
wrong actions, and physical validity (see [evaluation.md](../evaluation.md)). **Progress:** stones passed on the right
side, in order, as a fraction of the stones.

**Held out.** Runes r6 and r7 appear in no training mission; every held-out mission contains one. There are no
held-out action pairs. 179 distinct missions are used in training; 150 eligible missions form the unseen-combination
pool.

**Splits** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10599 | 600 |
| validation | 10600-10629 | 30 |
| heldout_scene | 20000-20049 | 50 |
| unseen_combination | 30000-30049 | 50 |
| heldout_mission | 40000-40049 | 50 |

**Step budget:** 708 controls (3 x p95 of passing oracle rollouts).

**Policy view.** The family renders 640 x 512; the policy frame is the whole frame resized to 224 x 224 with PIL's
BOX filter, as in its training data.

**Notes.** Re-runs of recorded route episodes reproduce verdicts across CPU kernel classes; with the kernels pinned
the recordings reproduce bit for bit ([reproducibility.md](../reproducibility.md)).

The low-level API needs `mission_type="route"` (or `VIF_WANDWORK_MISSION_TYPE=route`); `robovif-eval` sets it.

**Code.** `vifbench/families/wandwork/` (generator, `route_topo.py`, oracle, evaluator with `route_eval.py`, split).
