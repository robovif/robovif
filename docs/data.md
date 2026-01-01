# Data

The training datasets, validation datasets, and frozen evaluation test sets are **not stored in this git repository**.
They are distributed separately on Hugging Face Datasets in LeRobot v3.0 format under the `robovif` organization slug
(planned repository ID: `robovif/robovif`; replace the `robovif` org/repo slug here once finalized).

## Planned 22-subfamily Hugging Face layout

One LeRobot dataset (format v3.0) per subfamily and split (`train` and `validation`), at 20 frames per second, one
frame per control step, covering all 22 subfamilies across 12 families, alongside a separate `test_cases/` tree of
frozen evaluation cases. The benchmark simulation code itself never reads the training datasets; only training code
and dataset tools do.

```text
robovif/robovif/
  touch_in_order.object/{train,validation}/          meta/  data/  videos/  instructions/
  touch_in_order.spatial/{train,validation}/
  organize.copy_placement/{train,validation}/
  organize.desk_zones/{train,validation}/
  pour_manner.pour_tea/{train,validation}/
  coloring.basic/{train,validation}/
  coloring.advanced/{train,validation}/
  block_build.bridge/{train,validation}/
  block_build.castle/{train,validation}/
  train_cargo.load/{train,validation}/
  wandwork.route/{train,validation}/
  wandwork.circling/{train,validation}/
  jump_start.basic/{train,validation}/
  jump_start.advanced/{train,validation}/
  bookcase_shelves.basic/{train,validation}/
  bookcase_shelves.advanced/{train,validation}/
  box_modules.basic/{train,validation}/
  box_modules.advanced/{train,validation}/
  desk_lamp.basic/{train,validation}/
  desk_lamp.advanced/{train,validation}/
  paper_cut.basic/{train,validation}/
  paper_cut.advanced/{train,validation}/
  test_cases/<frozen_name>/<split>/case_<seed>.json + case_<seed>.sibling_<i>.mp4
```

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

Training episodes are three per training environment (two in Jump Start basic): up to 1,800 for the tabletop
subfamilies (600 environments; Jump Start basic 900 environments x 2), and 1,800 to 2,730 for the furniture subfamilies,
whose training environments are the 600 to 910 recorded seeds listed in [splits.md](splits.md). Validation has 90
episodes (Jump Start basic 90 = 45 x 2). Exact counts, shortfalls and their causes are listed in each dataset's
`meta/info.json` and in the dataset cards published with the data.

## Downloading and loading

Download a single subfamily split with `huggingface_hub` (or clone the relevant subfolder) and open it with
`LeRobotDataset`:

```python
import json
from pathlib import Path

import av
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HF_REPO_ID = "robovif/robovif"  # single-place Hugging Face dataset slug
root = Path("data/robovif/coloring.advanced/train")           # one subfamily, one split
info = json.loads((root / "meta/info.json").read_text())
excluded = info["vif_release"]["excluded_episodes"]           # [279] for coloring train, [] elsewhere
episodes = [e for e in range(info["total_episodes"]) if e not in excluded] or None
ds = LeRobotDataset(f"{HF_REPO_ID}/coloring.advanced", root=root, episodes=episodes, video_backend="pyav")
frame = ds[0]
image = frame["observation.images.front"]   # float tensor, 3 x 224 x 224, values in [0, 1]
state = frame["observation.state"]          # 24 values
action = frame["action"]                    # 7 values

episode = int(frame["episode_index"])       # this frame's paired video instruction
clip = root / f"instructions/episode_{episode:06d}.mp4"
with av.open(str(clip)) as container:
    video = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])  # T x 224 x 224 x 3
```

Tested with `lerobot==0.4.4` (CPU torch, PyAV backend). FFmpeg and PyAV decode every video; some hardware decoders
cannot decode H.264 4:4:4. Validation datasets name their LeRobot split `train` in `meta/info.json`.

An excluded episode (coloring training episode 279, whose replay is not physical) stays stored so that episode and
frame indices keep their meaning; pass the other episodes as above.

To convert any legacy pre-v1.0 LeRobot Parquet files to the unified v1.0 action contract offline without re-recording
videos, use `scripts/relabel_d308_lerobot.py`.

## Licenses

Data created by the project (trajectories, instructions, annotations, demonstrations): CC BY 4.0
([LICENSE-DATA.md](../LICENSE-DATA.md)). Third-party assets keep their own terms; see
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
