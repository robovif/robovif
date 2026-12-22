# Coloring (basic and advanced)

Keys `coloring/basic` and `coloring/advanced` (level variable `VIF_COLORING_LEVEL=easy|hard`, set by `robovif-eval`).
Class: result.

**Read from the video:** which regions of a line drawing take which of eight close-shade markers: one or two regions
(basic) or four (advanced). **Do:** pick a
marker from its cup and touch the region with its tip; put it back.

**Environment.** A large sheet printed with a line drawing in a children's colouring-book style lies on a board in front of
the robot, with eight markers standing in a row of open cups. Touching a region with a marker's tip fills the whole
region with that marker's shade; the last marker to touch a region decides its shade. The markers include close
shades that ordinary language struggles to name apart. The instruction environment and the test environment share one marker set
in different cups; across test cases the set comes from a library of colour families.

**Mission.** One or two (basic) or four (advanced) (region, shade) pairs on one picture.

**Success** (read from the simulator state): every named region has its shade and every other region is blank,
with the markers released and a final half-second rest. Release and settle are checked by the strict oracle evaluator
and logged as diagnostics, while policy evaluation (`protocol_outcome`) grades required units, forbidden wrong actions,
and physical validity (see [evaluation.md](../evaluation.md)). **Progress:** the share of requested regions painted
with the requested shade.

**Held out.** One reserved (picture, region, shade) triple per goal; every held-out mission contains exactly one.

**Splits (basic)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 0-599 | 600 |
| validation | 600-629 | 30 |
| heldout_scene | 11000-11049 | 50 |
| unseen_combination | 13000-13049 | 50 |
| heldout_mission | 12000-12049 | 50 |

**Splits (advanced)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 0-599 | 600 |
| validation | 600-629 | 30 |
| heldout_scene | 11000-11049 | 50 |
| unseen_combination | 13000-13049 | 50 |
| heldout_mission | 12000-12049 | 50 |

**Step budget:** 864 controls (basic); 1,455 controls (advanced).

**Policy view.** Both Coloring basic and Coloring advanced render 224 x 224 natively with the square camera
(`center_crop`).

**Dataset note.** Advanced training episode 279 is excluded from the dataset's loadable episodes (its replay is not
physical; see [data.md](../data.md)).

**Code.** `vifbench/families/coloring/` (generator with the published budget, oracle, evaluator, split, `catalog.py`
and the picture assets under `assets/`).
