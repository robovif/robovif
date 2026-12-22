# Desk Lamp (basic and advanced)

Keys `desk_lamp/basic` and `desk_lamp/advanced`. Class: result.

**Read from the video:** a continuous head height and beam direction for a desk lamp. **Do:** nudge the lamp with a
pointer ball until its head reaches that pose.

**Environment.** A friction-jointed desk lamp with five hinges stands on a desk; basic fixes two joints so the lamp
moves in a plane. Training environments use one of six colour schemes seen from one fixed viewpoint, while `validation`
and `heldout_scene` use reserved unseen colour finishes disjoint from the six training colour schemes; the lamp's start
pose and arm lengths are fixed (advanced varies the start pose per test case). The lamp in the video stands on the desk
exactly like the test lamp, so the shown nudges can be copied.

**Mission.** A head height and a beam direction.

**Success.** The head height is within 30 mm and the beam direction within 15 degrees of the mission when the lamp
comes to rest. Test cases whose siblings are closer than these tolerances are dropped. **Progress:** the evaluator's
own continuous closeness score.

**Held out.** Held-out missions exclude every training goal's 30 mm / 15 degree success region: `desk_lamp/basic`
samples continuous planar goals outside every training goal's 30 mm / 15 degree success region by default (with
optional height-slab reservation via `VIF_FURNITURE_RESERVATION=furniture_slabs_v1`), while `desk_lamp/advanced` draws
inside the reserved 975-1025 mm head-height slab (with training goals kept >35 mm outside that slab). Validation and
held-out environments reuse training goals with reserved unseen colour finishes.

**Splits (basic)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | published training pool | — |
| validation | 10600-10629 | 30 |
| heldout_scene | 11000-11049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Splits (advanced)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | published training pool | — |
| validation | 10600-10629 | 30 |
| heldout_scene | 11000-11049 | 50 |
| unseen_combination | none |  |
| heldout_mission | 12000-12049 | 50 |

**Step budget:** 1,566 controls (basic), 1,344 controls (advanced).

**Policy view.** This family group renders 640 x 512; the policy frame is the whole frame resized to 224 x 224 with
`cv2.INTER_AREA`, as in its training data.

**Code.** `vifbench/families/desk_lamp/` (the advanced level is the internal profile `base`).
