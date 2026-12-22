# Wandwork, circling

Key `wandwork/circling`. Class: process, unknown dynamics.

**Read from the video:** which rune stones the wand circles, in what order, and for each one how many turns (one or
two) and in which direction. **Do:** take the wand from its holder, draw the loops with the tip on the board, and seat
and release the wand in its holder again.

**Environment.** The slanted board of [Wandwork, route](wandwork_route.md), with rune stones scattered over it in two
dimensions and at least 150 mm apart; each stone carries a distinct carved rune, and the stones are rearranged between
the instruction environment and the test environment. Small glowing stars appear along the tip's projected path and
fade. A stone's rune lights at its last requested turn; a crystal at the top edge of the board is only an indicator.

**Mission.** Three or four target stones in order, each with one or two signed turns.

**Success.** Turns are counted locally: while the tip is within 75 mm of a stone, its signed angle round that stone
accumulates for the visit, and each full 360 degrees in a visit is one turn in that direction. A rollout succeeds when
each target's turns match in number and direction, the targets' last required turns come in mission order, no other
stone gets a full turn, no stone collar is touched, and the wand ends seated in its holder and released. Crossings,
the shape of the tour and where a loop starts play no part. The wand must stay in hand between the holders: it is
dropped when it is out of a two-pad grip away from a holder for 100 ms or more. Final holder-return and release are
checked by the strict oracle evaluator and logged as diagnostics, while policy evaluation (`protocol_outcome`) grades
required units, forbidden wrong actions, and physical validity (see [evaluation.md](../evaluation.md)). **Progress:**
targets completed in order, as a fraction of the targets.

**Held out.** Runes r6 and r7 and six ordered action pairs `r_i:C -> r_(i+1 mod 6):W` appear in no training mission;
every held-out mission contains at least one. 150 primary eligible missions (plus 15 spare-seed missions) form the
unseen-combination pool.

**Splits** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10599 | 600 |
| validation | 10600-10629 | 30 |
| heldout_scene | 20000-20049 | 50 |
| unseen_combination | 30000-30049 | 50 |
| heldout_mission | 40000-40049 | 50 |

**Step budget:** 2,711 controls (3 x p95 of 587 passing oracle rollouts).

**Policy view.** The family renders 640 x 512; the policy frame is the whole frame resized to 224 x 224 with PIL's BOX
filter, as in its training data.

**Code.** `vifbench/families/wandwork/` (generator, oracle, evaluator, split). The low-level API needs
`mission_type="circling"` (or `VIF_WANDWORK_MISSION_TYPE=circling`); `robovif-eval` sets it.
