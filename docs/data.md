# Data

The training and validation datasets are **not stored in this git repository**. They are published on Hugging Face
Datasets in **LeRobot v3.0** format under the [`robovif`](https://huggingface.co/robovif) organization as **22
per-family repositories** (40,501 episodes, 22,210,139 frames, 63.27 GB total). The benchmark
simulation code itself never reads the training datasets; only training code and dataset tools do.

## Published Hugging Face collection and layout

Browse or fetch the full release through the Hugging Face Collection:

- **RoboVIF 22-Family Dataset Suite (22/22 repos):**
  <https://huggingface.co/collections/robovif/robovif-v10-full-22-family-dataset-suite-6b1ae87f20c3feec016cd99a>

Each family is its own LeRobot v3.0 dataset repository (`robovif/<group>-<family>`, at 20 frames per second, one frame
per control step). All 22 repositories include training trajectories, and 14 repositories also host offline `validation`
splits (online checkpoint selection on the published `validation` seeds in [splits.md](splits.md) is available for all
22 families). For alternative instruction formats studied in [the paper](https://arxiv.org/abs/2612.35352) (goal images, technical language, schematics,
pointer/no-glow videos, and additive multimodal), see [instruction_formats.md](instruction_formats.md).

Each dataset snapshot follows the standard LeRobot v3.0 layout:

```text
robovif/<group>-<family>/
  meta/                                  # info.json, stats.json, tasks.parquet, episodes/
  data/                                  # Parquet chunks (observation.state, action, mission_text, ...)
  videos/                                # observation.images.front/ (H.264 4:4:4)
  instructions/                          # paired video instructions (episode_NNNNNN.mp4)
  previews/                              # browser-playable H.264 yuv420p side-by-side clips
```

Frozen evaluation test sets (`test_cases/<frozen_name>/<split>/case_<seed>.json` + `case_<seed>.sibling_<i>.mp4`) are
managed separately from the LeRobot training repositories; see [splits.md](splits.md).

### All 22 published repositories

| Family key | Hugging Face repo | Type | Train eps | Val eps | Size (GB) |
|---|---|---|---:|---:|---:|
| `touch_in_order/object` | [`robovif/touch_in_order-object`](https://huggingface.co/datasets/robovif/touch_in_order-object) | Process | 1,793 | 90 | 2.30 |
| `touch_in_order/spatial` | [`robovif/touch_in_order-spatial`](https://huggingface.co/datasets/robovif/touch_in_order-spatial) | Process | 1,704 | 87 | 2.22 |
| `organize/copy_placement` | [`robovif/organize-copy_placement`](https://huggingface.co/datasets/robovif/organize-copy_placement) | Result | 1,800 | 90 | 4.77 |
| `organize/desk_zones` | [`robovif/organize-desk_zones`](https://huggingface.co/datasets/robovif/organize-desk_zones) | Result | 1,800 | 90 | 4.25 |
| `pour_manner/pour_tea` | [`robovif/pour_manner-pour_tea`](https://huggingface.co/datasets/robovif/pour_manner-pour_tea) | Process | 1,787 | 90 | 3.98 |
| `coloring/basic` | [`robovif/coloring-basic`](https://huggingface.co/datasets/robovif/coloring-basic) | Result | 1,786 | 89 | 1.52 |
| `coloring/advanced` | [`robovif/coloring-advanced`](https://huggingface.co/datasets/robovif/coloring-advanced) | Result | 1,800* | 90 | 3.69 |
| `block_build/bridge` | [`robovif/block_build-bridge`](https://huggingface.co/datasets/robovif/block_build-bridge) | Result | 1,793 | 90 | 7.10 |
| `block_build/castle` | [`robovif/block_build-castle`](https://huggingface.co/datasets/robovif/block_build-castle) | Result | 1,799 | 90 | 6.09 |
| `train_cargo/load` | [`robovif/train_cargo-load`](https://huggingface.co/datasets/robovif/train_cargo-load) | Process | 1,800 | 90 | 3.14 |
| `wandwork/route` | [`robovif/wandwork-route`](https://huggingface.co/datasets/robovif/wandwork-route) | Process | 1,751 | 89 | 1.10 |
| `wandwork/circling` | [`robovif/wandwork-circling`](https://huggingface.co/datasets/robovif/wandwork-circling) | Process | 1,650 | 85 | 5.19 |
| `jump_start/basic` | [`robovif/jump_start-basic`](https://huggingface.co/datasets/robovif/jump_start-basic) | Process | 1,798 | 88 | 5.72 |
| `jump_start/advanced` | [`robovif/jump_start-advanced`](https://huggingface.co/datasets/robovif/jump_start-advanced) | Process | 1,792 | 90 | 5.91 |
| `bookcase_shelves/basic` | [`robovif/bookcase_shelves-basic`](https://huggingface.co/datasets/robovif/bookcase_shelves-basic) | Result | 1,800 | — | 0.76 |
| `bookcase_shelves/advanced` | [`robovif/bookcase_shelves-advanced`](https://huggingface.co/datasets/robovif/bookcase_shelves-advanced) | Result | 1,800 | — | 1.22 |
| `box_modules/basic` | [`robovif/box_modules-basic`](https://huggingface.co/datasets/robovif/box_modules-basic) | Result | 1,800 | — | 0.51 |
| `box_modules/advanced` | [`robovif/box_modules-advanced`](https://huggingface.co/datasets/robovif/box_modules-advanced) | Result | 1,800 | — | 0.77 |
| `desk_lamp/basic` | [`robovif/desk_lamp-basic`](https://huggingface.co/datasets/robovif/desk_lamp-basic) | Result | 1,800 | — | 0.32 |
| `desk_lamp/advanced` | [`robovif/desk_lamp-advanced`](https://huggingface.co/datasets/robovif/desk_lamp-advanced) | Result | 1,800 | — | 0.26 |
| `paper_cut/basic` | [`robovif/paper_cut-basic`](https://huggingface.co/datasets/robovif/paper_cut-basic) | Result | 1,800 | — | 0.91 |
| `paper_cut/advanced` | [`robovif/paper_cut-advanced`](https://huggingface.co/datasets/robovif/paper_cut-advanced) | Result | 1,800 | — | 1.54 |
| **Total (22 repos)** | | **14 Result · 8 Process** | **39,253** | **1,248** | **63.27** |

\* `robovif/coloring-advanced` (`main`) retains episode `279` on disk so episode and frame indices stay contiguous;
exclude it via `episodes` when training (see below). Episode total: **39,252 valid train + 1 excluded in
`coloring-advanced` + 1,248 offline validation = 40,501 total episodes on Hugging Face**. Sizes are decimal GB
(`1 GB = 10^9 B`; 63.27 GB = 58.93 GiB).

## Schema

All 22 repositories share an identical 10-feature LeRobot v3.0 schema (1 video stream + 9 Parquet columns):

| Key | Shape | Meaning |
|---|---|---|
| `observation.images.front` | 224 x 224 x 3 video | the fixed front camera in the family's policy view (`center_crop` for `touch_in_order`, `organize`, `pour_manner`, `coloring`, `block_build`, and `train_cargo`; `full_frame_box` for `wandwork`; `full_frame_area` for `jump_start`, `bookcase_shelves`, `box_modules`, `desk_lamp`, and `paper_cut`), encoded once |
| `observation.state` | 24 | tool position (3) and wxyz quaternion (4), two finger joints (2), seven arm joints (7), the controller's command target position (3) and quaternion (4), gripper command (1); slices in `meta/info.json` under `vif_proprioception` |
| `action` | 7 | unified 20 Hz world-frame action: translation delta (`0.05 m` cap), left-composed rotation vector delta (`0.25 rad` cap), and one tool channel (desired tool state in `[-1, +1]` for `organize`, `pour_manner`, `coloring`, `block_build`, `train_cargo`, `wandwork`, and `jump_start`; tool latch at `±0.5` for `bookcase_shelves`, `box_modules`, and `paper_cut`; inert in `touch_in_order` and `desk_lamp`) |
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
environment. About half of the training episodes of most families carry DART perturbations (small injected errors
and the oracle's recovery), marked per episode; validation episodes and all video instructions are clean.

## Counts

- **Training splits (all 22 families):** 1,650–1,800 training episodes per repository (`39,253` on disk: `39,252` valid + `1` excluded in `coloring-advanced`).
- **Validation:** Online checkpoint selection via simulation on the published `validation` seeds ([splits.md](splits.md)) is available for all 22 families; 14 repositories also include an offline `validation` split (`1,248` episodes total) as listed in the table above.
- **Total:** 22 repositories, 40,501 episodes (`39,252` valid train + `1` excluded in `coloring-advanced` + `1,248` offline validation), 22,210,139 frames, 63.27 GB. Exact
  per-split counts and any excluded episodes are recorded in each repository's `meta/info.json` and Hugging Face
  Dataset Card.

## Downloading and loading

Videos are encoded as H.264 4:4:4, so pass `video_backend="pyav"` to decode cleanly on any CPU or GPU machine.
`LeRobotDataset` fetches observation shards automatically, and `hf_hub_download` fetches the paired
`instructions/episode_NNNNNN.mp4` clip on demand.

### Quick start: read one episode with `LeRobotDataset`

Install the dataset reader (no simulator or Hugging Face login required for single-episode reads; on a CPU-only
machine, add `--extra-index-url https://download.pytorch.org/whl/cpu` to avoid downloading CUDA PyTorch wheels):

```bash
pip install "lerobot==0.4.4" huggingface-hub av
```

```python
import av
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo = "robovif/touch_in_order-spatial"
ds = LeRobotDataset(repo, episodes=[0], video_backend="pyav")

row = ds[0]
print(
    "episode rows:", len(ds),
    "front:", tuple(row["observation.images.front"].shape),
    "state:", tuple(row["observation.state"].shape),
    "action:", tuple(row["action"].shape),
)

# Download and decode the paired observation-only video instruction
ref = row["instruction.video_reference"]
clip_path = hf_hub_download(repo, ref, repo_type="dataset")
with av.open(clip_path) as container:
    n_frames = sum(1 for _ in container.decode(video=0))
print(ref, "video instruction frames:", n_frames)
```

The observation trajectory and its paired video instruction have independent timelines and durations. For the 14
repositories that also publish an offline `validation` split, pass `revision="validation"` to `LeRobotDataset` and
`hf_hub_download` (with a separate local `root` directory).

### Download a full repository (including all video instructions)

> **Authentication note:** Single-episode quickstart (`episodes=[0]`) works anonymously, but downloading a full
> ~3,600-file repository via `snapshot_download` requires authenticating first (`hf auth login` or setting `HF_TOKEN`)
> to avoid Hugging Face's anonymous HTTP 429 rate limit.

Use `snapshot_download` to download an entire family repository—including all `instructions/episode_NNNNNN.mp4`
clips—and filter `vif_release.excluded_episodes` automatically (`[279]` for `robovif/coloring-advanced`, whose replay
is not physical; `[]` elsewhere):

```python
import json
from pathlib import Path

import av
import numpy as np
from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def load_family(repo: str, local_dir: str | Path) -> LeRobotDataset:
    root = Path(local_dir)
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=root)

    info = json.loads((root / "meta/info.json").read_text())
    excluded = set(info.get("vif_release", {}).get("excluded_episodes", []))
    episodes = [i for i in range(info["total_episodes"]) if i not in excluded]
    return LeRobotDataset(repo, root=root, episodes=episodes, video_backend="pyav")


# Example: download and open Coloring Advanced (~3.69 GB)
# ds = load_family("robovif/coloring-advanced", "data/coloring-advanced")
# clip = ds.root / ds[0]["instruction.video_reference"]
# with av.open(str(clip)) as container:
#     video = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
```

Check [disk space requirements](#all-22-published-repositories) before downloading all 22 repositories (63.27 GB
total). For generating the additional instruction formats studied in the paper (goal images, technical language,
schematics, pointer/no-glow videos, and additive multimodal), see [instruction_formats.md](instruction_formats.md).

## Licenses

Data created by the project (trajectories, instructions, annotations, demonstrations): CC BY 4.0
([LICENSE-DATA.md](../LICENSE-DATA.md)). Third-party assets keep their own terms; see
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
