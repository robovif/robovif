# Data

The training and validation datasets are **not stored in this git repository**. They are published on Hugging Face
Datasets in **LeRobot v3.0** format under the [`robovif`](https://huggingface.co/robovif) organization as **22
per-subfamily repositories** (36 published splits, 40,501 episodes, 22,210,139 frames, 120.87 GB total). The benchmark
simulation code itself never reads the training datasets; only training code and dataset tools do.

## Published Hugging Face collections and layout

Browse or fetch the release through either Hugging Face Collection:

- **RoboVIF v1.0 (Full 22-Subfamily Suite, 22/22 repos):**
  <https://huggingface.co/collections/robovif/robovif-v10-full-22-subfamily-dataset-suite-6b1ae87f20c3feec016cd99a>
- **RoboVIF-Lite v1.0 (6-Subfamily Rapid Prototyping Subset, 6/6 repos):**
  <https://huggingface.co/collections/robovif/robovif-lite-v10-6-subfamily-rapid-prototyping-subset-6b1ae885cad86fb81384dc47>

Each subfamily is its own LeRobot v3.0 dataset repository (`robovif/<family>-<subfamily>`, at 20 frames per second, one
frame per control step):

- **14 Tabletop subfamilies** publish **two Git branches** per repository: `main` (`train`) and `validation`
  (`validation`, 85-90 episodes each).
- **8 Furniture subfamilies** publish **`main` (`train`, 1,800 episodes each) only**; checkpoint selection for
  Furniture uses online simulation with the published `validation` environment seeds in [splits.md](splits.md)
  (matching each repository's Hugging Face Dataset Card).

Each repository branch holds one standard LeRobot v3.0 tree:

```text
robovif/<family>-<subfamily>@<branch>/   # branch = main (train) or validation (Tabletop only)
  meta/                                  # info.json, stats.json, tasks.parquet, episodes/
  data/                                  # Parquet chunks (observation.state, action, mission_text, ...)
  videos/                                # observation.images.front/ (H.264 4:4:4)
  instructions/                          # paired video instructions (episode_NNNNNN.mp4)
  previews/                              # browser-playable H.264 yuv420p side-by-side clips
```

Frozen evaluation test sets (`test_cases/<frozen_name>/<split>/case_<seed>.json` + `case_<seed>.sibling_<i>.mp4`) are
managed separately from the LeRobot training repositories; see [splits.md](splits.md).

### All 22 published repositories

| Subfamily key | Hugging Face repo | Domain | Git branches | Train eps | Val eps | Size (GB) | Lite |
|---|---|---|---|---:|---:|---:|:---:|
| `touch_in_order/object` | [`robovif/touch_in_order-object`](https://huggingface.co/datasets/robovif/touch_in_order-object) | Tabletop | `main`, `validation` | 1,793 | 90 | 2.30 | yes |
| `touch_in_order/spatial` | [`robovif/touch_in_order-spatial`](https://huggingface.co/datasets/robovif/touch_in_order-spatial) | Tabletop | `main`, `validation` | 1,704 | 87 | 2.22 | — |
| `organize/copy_placement` | [`robovif/organize-copy_placement`](https://huggingface.co/datasets/robovif/organize-copy_placement) | Tabletop | `main`, `validation` | 1,800 | 90 | 4.77 | yes |
| `organize/desk_zones` | [`robovif/organize-desk_zones`](https://huggingface.co/datasets/robovif/organize-desk_zones) | Tabletop | `main`, `validation` | 1,800 | 90 | 4.25 | — |
| `pour_manner/pour_tea` | [`robovif/pour_manner-pour_tea`](https://huggingface.co/datasets/robovif/pour_manner-pour_tea) | Tabletop | `main`, `validation` | 1,787 | 90 | 3.98 | yes |
| `coloring/basic` | [`robovif/coloring-basic`](https://huggingface.co/datasets/robovif/coloring-basic) | Tabletop | `main`, `validation` | 1,786 | 89 | 1.52 | — |
| `coloring/advanced` | [`robovif/coloring-advanced`](https://huggingface.co/datasets/robovif/coloring-advanced) | Tabletop | `main`, `validation` | 1,800* | 90 | 3.69 | — |
| `block_build/bridge` | [`robovif/block_build-bridge`](https://huggingface.co/datasets/robovif/block_build-bridge) | Tabletop | `main`, `validation` | 1,793 | 90 | 7.10 | — |
| `block_build/castle` | [`robovif/block_build-castle`](https://huggingface.co/datasets/robovif/block_build-castle) | Tabletop | `main`, `validation` | 1,799 | 90 | 6.09 | — |
| `train_cargo/load` | [`robovif/train_cargo-load`](https://huggingface.co/datasets/robovif/train_cargo-load) | Tabletop | `main`, `validation` | 1,800 | 90 | 3.14 | — |
| `wandwork/route` | [`robovif/wandwork-route`](https://huggingface.co/datasets/robovif/wandwork-route) | Tabletop | `main`, `validation` | 1,751 | 89 | 1.10 | yes |
| `wandwork/circling` | [`robovif/wandwork-circling`](https://huggingface.co/datasets/robovif/wandwork-circling) | Tabletop | `main`, `validation` | 1,650 | 85 | 5.19 | — |
| `jump_start/basic` | [`robovif/jump_start-basic`](https://huggingface.co/datasets/robovif/jump_start-basic) | Tabletop | `main`, `validation` | 1,798 | 88 | 5.72 | — |
| `jump_start/advanced` | [`robovif/jump_start-advanced`](https://huggingface.co/datasets/robovif/jump_start-advanced) | Tabletop | `main`, `validation` | 1,792 | 90 | 5.91 | — |
| `bookcase_shelves/basic` | [`robovif/bookcase_shelves-basic`](https://huggingface.co/datasets/robovif/bookcase_shelves-basic) | Furniture | `main` only | 1,800 | — | 7.75 | yes |
| `bookcase_shelves/advanced` | [`robovif/bookcase_shelves-advanced`](https://huggingface.co/datasets/robovif/bookcase_shelves-advanced) | Furniture | `main` only | 1,800 | — | 12.60 | — |
| `box_modules/basic` | [`robovif/box_modules-basic`](https://huggingface.co/datasets/robovif/box_modules-basic) | Furniture | `main` only | 1,800 | — | 6.15 | — |
| `box_modules/advanced` | [`robovif/box_modules-advanced`](https://huggingface.co/datasets/robovif/box_modules-advanced) | Furniture | `main` only | 1,800 | — | 9.47 | — |
| `desk_lamp/basic` | [`robovif/desk_lamp-basic`](https://huggingface.co/datasets/robovif/desk_lamp-basic) | Furniture | `main` only | 1,800 | — | 3.79 | — |
| `desk_lamp/advanced` | [`robovif/desk_lamp-advanced`](https://huggingface.co/datasets/robovif/desk_lamp-advanced) | Furniture | `main` only | 1,800 | — | 2.57 | — |
| `paper_cut/basic` | [`robovif/paper_cut-basic`](https://huggingface.co/datasets/robovif/paper_cut-basic) | Furniture | `main` only | 1,800 | — | 7.97 | yes |
| `paper_cut/advanced` | [`robovif/paper_cut-advanced`](https://huggingface.co/datasets/robovif/paper_cut-advanced) | Furniture | `main` only | 1,800 | — | 13.60 | — |
| **Total (22 repos, 36 splits)** | | **14 Tabletop + 8 Furniture** | **22 `main` + 14 `validation`** | **39,253** | **1,248** | **120.87** | **6** |

\* `robovif/coloring-advanced` (`main`) retains episode `279` on disk so episode and frame indices stay contiguous;
exclude it via `episodes` when training (see below). Sizes are decimal GB (`1 GB = 10^9 B`; 120.87 GB = 112.57 GiB).

## Schema

All 22 repositories share an identical 10-feature LeRobot v3.0 schema (1 video stream + 9 Parquet columns):

| Key | Shape | Meaning |
|---|---|---|
| `observation.images.front` | 224 x 224 x 3 video | the fixed front camera in the subfamily's policy view (`center_crop` for Tabletop except `wandwork` `full_frame_box` and `jump_start` `full_frame_area`; `full_frame_area` for Furniture; both `coloring/basic` and `coloring/advanced` use `center_crop`), encoded once |
| `observation.state` | 24 | tool position (3) and wxyz quaternion (4), two finger joints (2), seven arm joints (7), the controller's command target position (3) and quaternion (4), gripper command (1); slices in `meta/info.json` under `vif_proprioception` |
| `action` | 7 | unified 20 Hz world-frame action: translation delta (`0.05 m` cap), left-composed rotation vector delta (`0.25 rad` cap), and one tool channel (Tabletop: desired tool state in `[-1, +1]`, `-1` open / `+1` closed, inert in Touch; Furniture: tool latch at `±0.5`, inert in Desk Lamp) |
| `instruction.video_reference` | string | the episode's paired video instruction, relative to the dataset root (`instructions/episode_NNNNNN.mp4`; 224 x 224, 20 fps, no actions, no proprioception) |
| `mission_text` | string | the mission as one ordinary-language sentence, for the language side benchmark only |
| LeRobot `task` | string | the same neutral sentence in every episode: "Do the task shown in the video instruction." |

**The mission sentence is not an input of the main benchmark.** In the main benchmark the mission is given only by
the video instruction. LeRobot fills each sample's `task` from `meta/tasks.parquet`; in this release that is one
neutral sentence, so a policy trained with LeRobot's default task conditioning learns nothing about the mission from
it. A main-benchmark method must not read `mission_text`.

**Not included:** technical-language sentences (coordinates, distances, angles); oracle-internal
records (step boundaries, step targets, press, contact and grasp events, phase labels, evaluator timings, admission
checks, mission identities); full simulator states. Episodes carry no step structure.

Each training episode ships with one paired video instruction: the same mission, recorded in its own instruction
environment. About half of the training episodes of most subfamilies carry DART perturbations (small injected errors
and the oracle's recovery), marked per episode; validation episodes and all video instructions are clean.

## Counts

- **Tabletop (14 subfamilies):** up to 1,800 training episodes each on `main` (1,650-1,800; 24,853 total — three per
  training environment across 600 environments, or two per environment across 900 environments in Jump Start basic),
  plus 85-90 validation episodes each on the `validation` branch (1,248 total).
- **Furniture (8 subfamilies):** 1,800 training episodes each on `main` (14,400 total, drawn from the recorded training
  environments listed in [splits.md](splits.md)). No offline `validation` dataset branch is published; validate via
  online simulation on the published `validation` seeds.
- **Total:** 22 repositories, 36 splits, 40,501 episodes (39,253 training + 1,248 validation), 22,210,139 frames,
  120.87 GB. Exact per-split counts, shortfalls, and any excluded episodes are recorded in each repository's
  `meta/info.json` and Hugging Face Dataset Card.

## Downloading and loading

### Load directly with `LeRobotDataset`

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Load a training split from the `main` branch (PyAV required for H.264 4:4:4)
ds = LeRobotDataset("robovif/wandwork-route", video_backend="pyav")
frame = ds[0]
image = frame["observation.images.front"]         # float tensor, 3 x 224 x 224, values in [0, 1]
state = frame["observation.state"]                # 24 values
action = frame["action"]                          # 7 values
video_ref = frame["instruction.video_reference"]  # e.g. "instructions/episode_000000.mp4"

# Load a Tabletop validation split via `revision="validation"` (not present on Furniture repos)
ds_val = LeRobotDataset("robovif/wandwork-route", revision="validation", video_backend="pyav")
```

### Download locally with `huggingface_hub.snapshot_download` (including paired video instructions)

Use `snapshot_download` to pull a full repository tree—including `instructions/episode_NNNNNN.mp4`—for one subfamily or
for the entire collection:

```python
import json
from pathlib import Path

import av
import numpy as np
from huggingface_hub import HfApi, snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# 1. Download one subfamily split (set revision="validation" for Tabletop validation)
repo_id = "robovif/coloring-advanced"
local_dir = Path("data/robovif/coloring-advanced/train")
snapshot_download(repo_id=repo_id, repo_type="dataset", revision="main", local_dir=local_dir)

# Filter any excluded episodes recorded in meta/info.json ([279] for coloring-advanced train, [] elsewhere)
info = json.loads((local_dir / "meta/info.json").read_text())
excluded = set(info.get("vif_release", {}).get("excluded_episodes", []))
episodes = [e for e in range(info["total_episodes"]) if e not in excluded]
ds = LeRobotDataset(repo_id, root=local_dir, episodes=episodes, video_backend="pyav")

frame = ds[0]
clip = local_dir / frame["instruction.video_reference"]
with av.open(str(clip)) as container:
    video = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])  # T x 224 x 224 x 3

# 2. Download every repository in the full 22-subfamily suite (or substitute the RoboVIF-Lite slug)
COLLECTION_SLUG = "robovif/robovif-v10-full-22-subfamily-dataset-suite-6b1ae87f20c3feec016cd99a"
api = HfApi()
collection = api.get_collection(COLLECTION_SLUG)
for item in collection.items:
    if item.item_type != "dataset":
        continue
    name = item.item_id.split("/", 1)[1]
    snapshot_download(repo_id=item.item_id, repo_type="dataset", revision="main",
                      local_dir=Path("data/robovif") / name / "train")
    # Also fetch the validation branch when present (all 14 Tabletop repos)
    branches = {b.name for b in api.list_repo_refs(item.item_id, repo_type="dataset").branches}
    if "validation" in branches:
        snapshot_download(repo_id=item.item_id, repo_type="dataset", revision="validation",
                          local_dir=Path("data/robovif") / name / "validation")
```

Tested with `lerobot==0.4.4` (CPU torch, PyAV backend) and `huggingface-hub==0.35.3`. FFmpeg and PyAV decode every
video; some hardware decoders cannot decode H.264 4:4:4. Validation branches name their LeRobot split `train` in
`meta/info.json`.

An excluded episode (`robovif/coloring-advanced` training episode 279, whose replay is not physical) stays stored so
that episode and frame indices keep their meaning; pass the other episodes as above.

To convert any legacy pre-v1.0 LeRobot Parquet files to the unified v1.0 action contract offline without re-recording
videos, use `scripts/relabel_d308_lerobot.py`.

## Licenses

Data created by the project (trajectories, instructions, annotations, demonstrations): CC BY 4.0
([LICENSE-DATA.md](../LICENSE-DATA.md)). Third-party assets keep their own terms; see
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
