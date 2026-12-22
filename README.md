<h1 align="center">RoboVIF: Do Robots Follow What They Are Shown?</h1>

<p align="center">
  <a href="https://robovif.github.io">🌐 Project Page</a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/abs/2612.35352">📄 Paper</a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/collections/robovif/robovif-v10-full-22-family-dataset-suite-6b1ae87f20c3feec016cd99a">🤗 Datasets</a>
</p>

<p align="center">
  Yuyang Liu*, Xueguang Lyu*, Yang Gao†
</p>

<p align="center"><sub>IIIS, Tsinghua University &nbsp;·&nbsp; * Equal contribution &nbsp;&nbsp; † Corresponding author</sub></p>

<p align="center">
  If you find <b>RoboVIF</b> useful, please consider giving it a ⭐ — it helps others find it!
</p>

## About

This is the official benchmark and evaluation suite (`vifbench`) for **RoboVIF** — 22 robotic manipulation families (14 Result, 8 Process) and 40,501 LeRobot v3.0 demonstrations in MuJoCo. See the [project page](https://robovif.github.io) for visual task tours and paper results.

Each test case fixes one execution scene and pairs it with conflicting video demonstrations filmed in different scenes (3 siblings in 21 families, 2 in `jump_start/basic`) across `heldout_scene`, `heldout_mission`, and `unseen_combination`. Policies condition on an observation-only 224 × 224 RGB clip, observe 224 × 224 front-camera RGB and 24-D proprioception at 20 Hz, and output 7-D action chunks.

```
robovif/
├── vifbench/    # MuJoCo environments, 22 task families, evaluator, and vif-policy/1 interface
├── examples/    # smoke policies, show_case.py, HTTP server template, and policy adapters
├── baselines/   # reference pi0.5 (openpi) baseline
├── env/         # deterministic CPU OSMesa Dockerfile and pinned requirements lockfile
├── docs/        # task specs, dataset schema, interface, splits, and reproducibility guides
├── assets/      # 3D meshes, textures, backdrop props, and human-arm rig
└── scripts/     # frozen test-case generation and step-budget utilities
```

## Installation

For deterministic, reportable evaluations, use the CPU OSMesa Docker image (`Ubuntu 22.04`, `Python 3.10`, `MuJoCo 3.3.2`):

```bash
git clone https://github.com/robovif/robovif.git && cd robovif
docker build -f env/Dockerfile -t robovif .
docker run --rm -it -v "$PWD/results:/opt/vif/src/results" robovif bash
```

Or install locally on Linux x86_64 (`Python 3.10`, `MuJoCo 3.3.2`; requires `libosmesa6`, `libgl1`, `gcc`, `ffmpeg`):

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip sync env/requirements-bench.lock \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv pip install --no-deps -e .
```

> See [docs/reproducibility.md](docs/reproducibility.md) for GPU-EGL development builds, determinism settings, and step-budget receipts.

## Datasets

- 🤗 **[RoboVIF 22-Family Dataset Suite](https://huggingface.co/collections/robovif/robovif-v10-full-22-family-dataset-suite-6b1ae87f20c3feec016cd99a)** — 22 per-family LeRobot v3.0 repos, 40,501 episodes, 22.2M frames, 63.27 GB. See [docs/data.md](docs/data.md) for the schema, per-repo counts, and full-download helper.

Install the dataset reader (add `--extra-index-url https://download.pytorch.org/whl/cpu` on CPU-only machines) and read an episode with PyAV:

```bash
pip install "lerobot==0.4.4" huggingface-hub av
```

```python
import av
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo = "robovif/touch_in_order-spatial"
ds = LeRobotDataset(repo, episodes=[0], video_backend="pyav")
clip_path = hf_hub_download(repo, ds[0]["instruction.video_reference"], repo_type="dataset")
with av.open(clip_path) as container:
    n_frames = sum(1 for _ in container.decode(video=0))
```

<details>
<summary>All 22 task families (14 Result, 8 Process)</summary>

| Family | Key (`--families` · HF) | Type | Budget |
|---|---|---|---:|
| [Touch Object](docs/tasks/touch_object.md) | [`touch_in_order/object`](https://huggingface.co/datasets/robovif/touch_in_order-object) | Process | 884 |
| [Touch Spatial](docs/tasks/touch_spatial.md) | [`touch_in_order/spatial`](https://huggingface.co/datasets/robovif/touch_in_order-spatial) | Process | 860 |
| [Organize · Placement](docs/tasks/organize_copy_placement.md) | [`organize/copy_placement`](https://huggingface.co/datasets/robovif/organize-copy_placement) | Result | 2,085 |
| [Organize · Desk Zones](docs/tasks/organize_desk_zones.md) | [`organize/desk_zones`](https://huggingface.co/datasets/robovif/organize-desk_zones) | Result | 2,735 |
| [Pour Manner](docs/tasks/pour_manner.md) | [`pour_manner/pour_tea`](https://huggingface.co/datasets/robovif/pour_manner-pour_tea) | Process | 2,175 |
| [Coloring · Basic](docs/tasks/coloring.md) | [`coloring/basic`](https://huggingface.co/datasets/robovif/coloring-basic) | Result | 864 |
| [Coloring · Advanced](docs/tasks/coloring.md) | [`coloring/advanced`](https://huggingface.co/datasets/robovif/coloring-advanced) | Result | 1,455 |
| [Block Build · Bridge](docs/tasks/block_build_bridge.md) | [`block_build/bridge`](https://huggingface.co/datasets/robovif/block_build-bridge) | Result | 4,255 |
| [Block Build · Castle](docs/tasks/block_build_castle.md) | [`block_build/castle`](https://huggingface.co/datasets/robovif/block_build-castle) | Result | 3,786 |
| [Train Cargo](docs/tasks/train_cargo.md) | [`train_cargo/load`](https://huggingface.co/datasets/robovif/train_cargo-load) | Process | 1,641 |
| [Wandwork · Route](docs/tasks/wandwork_route.md) | [`wandwork/route`](https://huggingface.co/datasets/robovif/wandwork-route) | Process | 708 |
| [Wandwork · Circling](docs/tasks/wandwork_circling.md) | [`wandwork/circling`](https://huggingface.co/datasets/robovif/wandwork-circling) | Process | 2,711 |
| [Jump Start · Basic](docs/tasks/jump_start.md) | [`jump_start/basic`](https://huggingface.co/datasets/robovif/jump_start-basic) | Process | 2,688 |
| [Jump Start · Advanced](docs/tasks/jump_start.md) | [`jump_start/advanced`](https://huggingface.co/datasets/robovif/jump_start-advanced) | Process | 2,733 |
| [Bookcase Shelves · Basic](docs/tasks/bookcase_shelves.md) | [`bookcase_shelves/basic`](https://huggingface.co/datasets/robovif/bookcase_shelves-basic) | Result | 1,518 |
| [Bookcase Shelves · Advanced](docs/tasks/bookcase_shelves.md) | [`bookcase_shelves/advanced`](https://huggingface.co/datasets/robovif/bookcase_shelves-advanced) | Result | 2,430 |
| [Box Modules · Basic](docs/tasks/box_modules.md) | [`box_modules/basic`](https://huggingface.co/datasets/robovif/box_modules-basic) | Result | 1,669 |
| [Box Modules · Advanced](docs/tasks/box_modules.md) | [`box_modules/advanced`](https://huggingface.co/datasets/robovif/box_modules-advanced) | Result | 2,335 |
| [Desk Lamp · Basic](docs/tasks/desk_lamp.md) | [`desk_lamp/basic`](https://huggingface.co/datasets/robovif/desk_lamp-basic) | Result | 1,566 |
| [Desk Lamp · Advanced](docs/tasks/desk_lamp.md) | [`desk_lamp/advanced`](https://huggingface.co/datasets/robovif/desk_lamp-advanced) | Result | 1,344 |
| [Paper Cut · Basic](docs/tasks/paper_cut.md) | [`paper_cut/basic`](https://huggingface.co/datasets/robovif/paper_cut-basic) | Result | 1,952 |
| [Paper Cut · Advanced](docs/tasks/paper_cut.md) | [`paper_cut/advanced`](https://huggingface.co/datasets/robovif/paper_cut-advanced) | Result | 3,429 |

</details>

## Quickstart: Evaluate a Policy

**1. Smoke test** — inspect a test case without rendering, then run a 1-case smoke rollout with `RandomPolicy`:

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
python examples/show_case.py touch_in_order/object heldout_scene 11000

robovif-eval --policy examples.random_policy:RandomPolicy \
    --families touch_in_order/object --splits heldout_scene \
    --cases 1 --rollout-seeds 0 --allow-generated \
    --out results/random_touch_object
```

> Rendering clips live on CPU OSMesa takes a few minutes; pass `--condition text` for a fast policy-wiring check, or `--instruction-cache-dir` to reuse generated clips across runs.

**2. Plug in your policy** — implement `reset` and `act` against `vifbench.interface` (in-process via `--policy pkg.module:factory`):

```python
from vifbench.interface import ActionChunk, Instruction, Observation

class MyPolicy:
    def reset(self, instruction: Instruction, seed: int) -> None:
        # instruction.frames: uint8[T, 224, 224, 3] at 20 fps, step_budget, action_contract
        ...

    def act(self, obs: Observation) -> ActionChunk:
        # obs.image: uint8[224, 224, 3], obs.state: float32[24]
        # return ActionChunk(actions=float32[L, 7], execute=k, stop_at=None)
        ...
```

Or run your policy in its own CUDA/PyTorch/JAX environment over HTTP [`vif-policy/1`](docs/interface.md):

```bash
python examples/policy_server.py --policy examples.random_policy:RandomPolicy --port 8710 &
robovif-eval --server http://127.0.0.1:8710 \
    --families touch_in_order/object --splits heldout_scene --cases 1 --rollout-seeds 0 --allow-generated --out results/served
```

**3. Full benchmark & reporting** — select presets with `--suite {all,result,process}` across `heldout_scene` and `heldout_mission` (and `unseen_combination` on the 9 participating families listed in [docs/splits.md](docs/splits.md)), or `--quick` for a 10-case check, then aggregate training seeds with `robovif-eval-report`:

```bash
robovif-eval --policy pkg.module:MyPolicy --suite all --quick --allow-generated --out results/quick

# All 22 families on heldout_scene and heldout_mission
robovif-eval --policy pkg.module:MyPolicy --suite all \
    --splits heldout_scene heldout_mission \
    --cases-dir test_cases --training-seed 0 --out results/seed0

# The 9 families with an unseen_combination split (see docs/splits.md)
robovif-eval --policy pkg.module:MyPolicy \
    --families organize/copy_placement organize/desk_zones pour_manner/pour_tea \
               coloring/basic coloring/advanced block_build/castle \
               train_cargo/load wandwork/route wandwork/circling \
    --splits unseen_combination \
    --cases-dir test_cases --training-seed 0 --out results/seed0_uc

robovif-eval-report results/seed0 results/seed1 results/seed2
```

The paper reports **Success rate** and **Progress** (scaled 0–100%), while `robovif-eval` cross-scores every rollout against all conflicting siblings and additionally logs sibling diagnostics (**Confusion** and **Fail**) per rollout (see [docs/evaluation.md](docs/evaluation.md) and [docs/splits.md](docs/splits.md)).

## Alternative Instruction Formats

The Hugging Face datasets ship standard observation-only videos and ordinary-language sentences for all 22 families. The five additional formats studied in [the paper](https://arxiv.org/abs/2612.35352) — **goal images**, **technical language**, **schematics**, **human-hand pointer / no-glow videos**, and **additive multimodal** — can be generated locally in Python via `vifbench.instruction_formats`; see [docs/instruction_formats.md](docs/instruction_formats.md) for runnable examples.

## Baselines & Documentation

- **Reference baseline:** [baselines/pi05_openpi/README.md](baselines/pi05_openpi/README.md) ($\pi_{0.5}$ / `openpi` conversion, training, serving, and `robovif-eval` adapter)
- **Examples & adapters:** [examples/README.md](examples/README.md) (`RandomPolicy`, HTTP server template, and custom/PyTorch adapters)
- **Task specs:** [docs/tasks/README.md](docs/tasks/README.md) — per-family specifications, held-out units, and step budgets
- **Data:** [docs/data.md](docs/data.md) — 22 Hugging Face repos, LeRobot v3.0 schema, and download helpers
- **Interface:** [docs/interface.md](docs/interface.md) — Python `Policy` API, HTTP `vif-policy/1` protocol, and `robovif-eval` CLI
- **Evaluation:** [docs/evaluation.md](docs/evaluation.md) — rollout rules, cross-scoring outcomes, progress metrics, and reporting
- **Splits:** [docs/splits.md](docs/splits.md) — split definitions, seed windows across all 22 families, and frozen test sets
- **Instruction formats:** [docs/instruction_formats.md](docs/instruction_formats.md) — local generators for all five paper formats
- **Reproducibility:** [docs/reproducibility.md](docs/reproducibility.md) — pinned environment, CPU determinism, OSMesa vs. EGL parity, and budget receipts
- **Quick reference:** [docs/AGENT_QUICKSTART.md](docs/AGENT_QUICKSTART.md) — compact wire spec and proprioception/action lookup table

## License

- **Code:** MIT License ([LICENSE](LICENSE))
- **Project-created data:** CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md))
- **Third-party assets:** retain their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## Citation

```bibtex
@article{liu2026robovif,
  title   = {RoboVIF: Do Robots Follow What They Are Shown?},
  author  = {Liu, Yuyang and Lyu, Xueguang and Gao, Yang},
  journal = {arXiv preprint arXiv:2612.35352},
  year    = {2026}
}
```
