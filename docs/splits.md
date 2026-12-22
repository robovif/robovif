# Splits and seed windows

A test case is generated from its **environment seed** (`scene_seed` in code): the test environment, its K sibling
missions and one instruction environment per sibling. Each split of each family owns a fixed window of seeds, and every evaluation names one
split; a request whose seeds fall outside that split's window is refused before any rollout
(`vifbench/eval/splits.py`, `validate_request`).

| Split | Missions | Scenes | Use |
|---|---|---|---|
| `train` | training missions | the training environments | for diagnostics only |
| `validation` | trained missions | environments just past the training range | checkpoint selection only; never reported |
| `heldout_scene` (held-out environment) | trained missions | environments never used in training | reported: environment generalization |
| `heldout_mission` | missions that contain a held-out unit | new environments | reported: mission generalization; never used to select checkpoints |
| `unseen_combination` | training-eligible missions deliberately kept out of training | new environments | reported where the family has this pool |

## Windows

As implemented in this release (inclusive seed ranges):

| Family | train | validation | heldout_scene | unseen_combination | heldout_mission |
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
| `bookcase_shelves/basic` | published training pool | 10400-10429 | 11000-11049 | none | 12000-12049 |
| `bookcase_shelves/advanced` | published training pool | 10400-10429 | 11000-11049 | none | 12000-12049 |
| `box_modules/basic` | published training pool | 13400-13429 | 14000-14049 | none | 12000-12049 |
| `box_modules/advanced` | published training pool | 13400-13429 | 14000-14049 | none | 12000-12049 |
| `desk_lamp/basic` | published training pool | 10600-10629 | 11000-11049 | none | 12000-12049 |
| `desk_lamp/advanced` | published training pool | 10600-10629 | 11000-11049 | none | 12000-12049 |
| `paper_cut/basic` | published training pool | 10600-10629 | 14000-14049 | none | 12000-12049 |
| `paper_cut/advanced` | published training pool | 10600-10629 | 14000-14049 | none | 12000-12049 |

*Note: Each 30-case or 50-case split above lists its primary evaluation seeds; `published_seeds()` includes 5 spare seeds at the end of the window to replace any rejected case (`jump_start` splits that already contain 45 or 100 seeds do not extend past their listed upper bound).*

Validation has 30 test cases and the reported splits 50, except Jump Start (45 validation and 100 held-out cases
per split in basic; 100 held-out cases per split in advanced). A full evaluation uses the first 50 admitted cases of
every reported split. For `bookcase_shelves`, `box_modules`, `desk_lamp`, and `paper_cut`, the training split uses a
non-contiguous published seed list returned by `vifbench.interface.suite.published_seeds(key, "train")`.

The numbering differs between family groups. `vifbench.interface.suite.published_seeds(key, split)` returns the window
of a family in order; the sources are `vifbench/eval/splits.py` and each family group's `split.py` and allocation files.

## Case admission

A case is **admitted** only if the scripted oracle fulfills all $K$ siblings and the siblings are mutually exclusive.
If a seed fails admission, both `select_cases()` (under `--allow-generated`) and `scripts/vif_freeze_cases.py`
automatically advance through the split's published seed list so every reported split reaches 50 admitted cases
(30 for `validation`). Without `--allow-generated`, `robovif-eval --cases 50` refuses a frozen cell with fewer than 50
admitted cases. Every skipped seed is recorded with its cause (`refused_<seed>.json` in a frozen test set), and a
published seed may be skipped only with such a record, so a test set cannot be cherry-picked.

## Frozen test sets

Because physics and case identities depend on CPU numeric kernels (see [reproducibility.md](reproducibility.md)),
standardized evaluations read frozen test-case bundles: per split, a directory containing `case_<seed>.json` (the
case record: environment, missions, step budget, render contract, and initial-state hash),
`case_<seed>.sibling_<i>.mp4` (one pre-rendered video instruction per sibling, encoded once), and
`refused_<seed>.json` for any skipped seed, plus a `manifest.json` recording every file's SHA-256.

- **Local generation (`--allow-generated`):** Generates cases on demand from the published seeds above (default cache
  `~/.cache/robovif/test_cases`) and renders video instructions live. Pass `--instruction-cache-dir DIR` to reuse
  rendered clips across checkpoint evaluations.
- **Building frozen bundles (`scripts/vif_freeze_cases.py`):** Admits or records refusals for each published seed,
  renders and encodes every sibling clip once, and writes the verified case records and `manifest.json`. Running
  `robovif-eval --cases-dir DIR` loads those frozen records directly and checks every case identity, file hash, and
  decoded-pixel hash.
