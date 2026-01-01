# Splits and seed windows

A test case is generated from its **environment seed** (`scene_seed` in code): the test environment, its K sibling
missions and one instruction environment per sibling. Each split of each subfamily owns a fixed window of seeds, and every evaluation names one
split; a request whose seeds fall outside that split's window is refused before any rollout
(`vifbench/eval/splits.py`, `validate_request`).

| Split | Missions | Scenes | Use |
|---|---|---|---|
| `train` | training missions | the training environments | for diagnostics only |
| `validation` | trained missions | environments just past the training range | checkpoint selection only; never reported |
| `heldout_scene` (held-out environment) | trained missions | environments never used in training | reported: environment generalization |
| `heldout_mission` | missions that contain a held-out unit | new environments | reported: mission generalization; never used to select checkpoints |
| `unseen_combination` | training-eligible missions deliberately kept out of training | new environments | reported where the subfamily has this pool |

## Windows

As implemented in this release (inclusive seed ranges):

| Subfamily | train | validation | heldout_scene | unseen_combination | heldout_mission |
|---|---|---|---|---|---|
| `touch_in_order/object` | 10000-10599 | 10600-10629 | 11000-11049 | none | 12000-12049 |
| `touch_in_order/spatial` | 10000-10599 | 10600-10629 | 11000-11049 | none | 12000-12049 |
| `organize/copy_placement` | 10000-10599 | 10600-10629 | 20000-20049 | 30000-30049 | 40000-40049 |
| `organize/desk_zones` | 10000-10599 | 10600-10629 | 20000-20049 | 30000-30049 | 40000-40049 |
| `pour_manner/pour_tea` | 0-599 | 600-629 | 1000-1049 | 2000-2049 | 3000-3049 |
| `coloring/basic` | 0-599 | 600-629 | 11000-11049 | 13000-13049 | 12000-12049 |
| `coloring/advanced` | 0-599 | 600-629 | 11000-11049 | 13000-13049 | 12000-12049 |
| `block_build/bridge` | 10000-10599 | 10600-10629 | 20000-20049 | none | 30000-30049 |
| `block_build/castle` | 10000-10599 | 10600-10629 | 20000-20049 | 40000-40049 | 30000-30049 |
| `train_cargo/load` | 10000-10599 | 10600-10629 | 20000-20049 | 40000-40049 | 30000-30049 |
| `wandwork/route` | 10000-10599 | 10600-10629 | 20000-20049 | 30000-30049 | 40000-40049 |
| `wandwork/circling` | 10000-10599 | 10600-10629 | 20000-20049 | 30000-30049 | 40000-40049 |
| `jump_start/basic` | 10000-10899 | 10900-10944 | 20000-20099 | none | 30000-30099 |
| `jump_start/advanced` | 10000-10599 | 10900-10929 | 20000-20099 | none | 30000-30099 |
| `bookcase_shelves/basic` | 805 recorded seeds from 10000 | 10400-10429 | 11000-11049 | none | 12000-12049 |
| `bookcase_shelves/advanced` | 801 recorded seeds from 10000 | 10400-10429 | 11000-11049 | none | 12000-12049 |
| `box_modules/basic` | 910 recorded seeds from 13000 | 13400-13429 | 14000-14049 | none | 12000-12049 |
| `box_modules/advanced` | 793 recorded seeds from 13000 | 13400-13429 | 14000-14049 | none | 12000-12049 |
| `desk_lamp/basic` | 793 recorded seeds from 10000 | 10600-10629 | 11000-11049 | none | 12000-12049 |
| `desk_lamp/advanced` | 600 recorded seeds from 10000 | 10600-10629 | 11000-11049 | none | 12000-12049 |
| `paper_cut/basic` | 758 recorded seeds from 10000 | 10600-10629 | 14000-14049 | none | 12000-12049 |
| `paper_cut/advanced` | 782 recorded seeds from 10000 | 10600-10629 | 14000-14049 | none | 12000-12049 |

Validation has 30 test cases and the reported splits 50, except Jump Start (45 validation and 100 held-out cases
per split in basic; 100 held-out cases per split in advanced). A full evaluation uses the first 50 cases of every
reported split, Jump Start included; its other 50 held-out cases are spares. The training windows of the furniture families are
the environment seeds of the recorded training episodes, not a contiguous range.

The numbering differs between families. `vifbench.interface.suite.published_seeds(key, split)` returns the window
of a subfamily in order; the sources are `vifbench/eval/splits.py` and each family's `split.py` and allocation files.

## Admission and refused cases

A case is **admitted** only if the oracle fulfills all its siblings and the siblings are mutually exclusive.
Generation can also refuse a seed outright (for example Touch Spatial refuses a case whose instruction jitter would make
a video cross a reserved zone transition). Seeds known to be refused at the time of writing: Touch Spatial held-out environment
11046; organize copy held-out mission 40031; coloring held-out environment 11026 and held-out mission 12024; castle
held-out mission 30011.

Refused cases are replaced from a small reserve of spare seeds; the reserve will be fixed in the frozen test sets.
Until those are published, a window that contains a refused seed yields fewer than 50 admitted cases. Without
`--allow-generated`, `vif-eval --cases 50` refuses a cell with fewer than 50 frozen cases; with it, check the case count
in `run.json` (`plan`) yourself. The evaluation records every refused seed
with its cause (`refused_<seed>.json` in a frozen test set), and a published seed may be skipped only with such a
record, so a test set cannot be cherry-picked.

## Frozen test sets

Because the physics and the case identities depend on the CPU's numeric kernels (see
[reproducibility.md](reproducibility.md)), the reported test cases will be shipped as files: per split a directory
with `case_<seed>.json` (the case record: environment, missions, step budget, render contract, the initial-state hash),
`case_<seed>.sibling_<i>.mp4` (one pre-rendered video instruction per sibling, encoded once) and
`refused_<seed>.json`, plus a `manifest.json` with every file's SHA-256. `vif-eval --cases-dir` reads the case records
and checks each record's identity and each clip's file and decoded-pixel hashes; it does not read `manifest.json`. They are not published yet; until then `--allow-generated` generates each case from its seed and renders
its video instructions live, and marks the results as not eligible for headline numbers. `scripts/vif_freeze_cases.py`
is the builder of these sets: it admits or refuses each published seed, renders and encodes the clips once, and writes
the records and the manifest.

## Training-split caveat

Touch Spatial: 10 training environments (10202, 10204, 10289, 10290, 10304, 10340, 10358, 10547, 10548, 10555) cannot be
regenerated as whole training cases, because one of their siblings' videos crosses a reserved transition; exclude them
from any train-split evaluation window.
