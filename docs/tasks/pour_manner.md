# pour_manner

Key `pour_manner/pour_tea`. Class: process, sequence.

**Read from the video:** the order of 1-5 cups and, for each cup, the side the spout comes in from: the side opposite
the robot, the back, or the back corner opposite the robot. **Do:** carry a teapot by its handle from cup to cup without setting it down or hitting a cup, tilt it
to pour, and set it down once at the end.

**Environment.** A teapot with a rounded handle and a hollow spout, and one to five cups clustered on a tray. Small solid
balls stand in for tea and are not drawn; the picture shows a tea stream and a tea surface that rises with the balls
that have landed.

**Mission.** An ordered list of (cup, side) actions; every cup is poured once. All siblings of a test case end with
the same cups filled, which is why this is a process mission: only the course of the video tells the order and the
sides.

**Success.** Every cup of the mission ends with 5 to 18 of its 12 balls, poured in the mission's order and from the
mission's side; the pot is carried, not set down between cups (a pot pushed or rocked on its surface after the final
set-down is not a second carry). **Progress:** the cups filled in order in the requested manner, as a fraction of the
mission's cups.

**Held out.** Five adjacent action pairs ((cup, side) followed by (cup, side)); the mission space has 40,695 missions,
4,045 of them held out.

**Splits** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 0-599 | 600 |
| validation | 600-629 | 30 |
| heldout_scene | 1000-1049 | 50 |
| unseen_combination | 2000-2049 | 50 |
| heldout_mission | 3000-3049 | 50 |

**Step budget:** 2,175 controls (3 x p95 of 724.7 over 447 oracle lengths; a later single-source cohort gives 2,166,
recorded as a cross-check).

**Notes.** Rendering a pour video instruction live takes over 20 minutes on one CPU core, and an oracle pour can take
close to 30 minutes of wall clock on a loaded machine; `vif-eval` raises the rollout wall-clock limit to 10,800 s for
this reason. Physics differs between CPU kernel classes enough to flip pour verdicts unless the numeric kernels are
pinned ([reproducibility.md](../reproducibility.md)).

**Policy view.** The policy frame is rendered natively at 224 x 224 with the same vertical field of view as the 640 x
512 render, i.e. the central 512 x 512 square, as in the training data.

**Code.** `vifbench/families/pour_manner/` (generator, oracle, evaluator, protocol with the published budget, split).
