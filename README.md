# RoboVIF: Visual Instruction Following in Robot Manipulation

RoboVIF (Python package `vifbench`) is a simulated benchmark for robot policies that are told what to do by a video.
The policy watches a short video of a job being done in one environment, then has to do the same job in another
environment where the objects stand somewhere else. Copying the arm motion from the video does not work; the policy has
to read *what* was done.

This repository holds the benchmark code (environment generators, scripted oracles, evaluators, splits and the
evaluation harness), the public policy interface, the simulation assets and the locked software environment. The
22-subfamily LeRobot v3.0 datasets are hosted on Hugging Face under
[`https://huggingface.co/robovif`](https://huggingface.co/robovif) as 22 per-subfamily repositories
(`robovif/<family>-<subfamily>`, grouped in the
[RoboVIF v1.0](https://huggingface.co/collections/robovif/robovif-v10-full-22-subfamily-dataset-suite-6b1ae87f20c3feec016cd99a)
22-subfamily collection and the
[RoboVIF-Lite v1.0](https://huggingface.co/collections/robovif/robovif-lite-v10-6-subfamily-rapid-prototyping-subset-6b1ae885cad86fb81384dc47)
6-subfamily subset; `main` holds `train`, the 14 Tabletop repos also publish a `validation` branch, and the 8 Furniture
repos validate via online simulation—see [docs/data.md](docs/data.md)).

## One test case, end to end

Take the subfamily *Touch Object* (press toys in order), held-out environment split, environment seed 11000. The test
environment is a table with four toys: a whale, a penguin, a cat and a robot. A **test case** pairs this one
environment with three **sibling** missions over the same toys, and every rollout of the case runs the same step
budget, 884 controls:

| Sibling | Mission | Video instruction |
|---|---|---|
| 0 | press penguin, cat, robot, whale | 231 frames |
| 1 | press whale, penguin, cat, robot | 230 frames |
| 2 | press whale, robot, cat, penguin | 238 frames |

Each video instruction was recorded in its own **instruction environment**, where the toys stand elsewhere. For
sibling 0 the harness does the following:

1. Resets the simulator to the test environment.
2. Gives the policy the whole clip of sibling 0 once: 231 RGB frames of 224 x 224 at 20 fps, plus the step budget and
   the action contract. No text, no case id, no sibling index.
3. Asks for actions. Each request carries the front camera image (224 x 224) and the 24-D robot state; the policy
   answers with a chunk of 7-D actions and says how many of them to execute. Simulated time stands still while the
   policy computes.
4. Runs exactly 884 controls. If the policy stops early, the rest of the budget holds the arm still.
5. Judges the rollout against all three missions. Pressing penguin, cat, robot, whale fulfills sibling 0 only:
   outcome **success**, progress 1.0. Pressing whale, penguin, cat, robot instead fulfills sibling 1: outcome
   **confusion**. Pressing anything else is **fail**.

Siblings are mutually exclusive, so every scored rollout has exactly one outcome. A policy that ignores the video can
at best fulfill one fixed sibling, a success rate of 1/K on a case. `python examples/show_case.py
touch_in_order/object heldout_scene 11000 --render` prints this case from the generator and renders its video
instructions.

## Install

The certified environment is the CPU OSMesa image built from [env/Dockerfile](env/Dockerfile) (Ubuntu 22.04, Python
3.10, MuJoCo 3.3.2, robosuite 1.5.2, pinned with hashes). Step budgets were measured in that runtime, and outside it
the budgets of some families refuse to load (see [Running outside the image](#running-outside-the-image)).

```bash
git clone https://github.com/robovif/robovif.git && cd robovif
docker build -f env/Dockerfile -t robovif .
docker run --rm -it -v "$PWD/results:/opt/vif/src/results" robovif bash
```

For fast local development or GPU policy evaluation (non-byte-deterministic rendering; use the CPU OSMesa image above
for final certified numbers), build the optional GPU-EGL target:

```bash
docker build -f env/Dockerfile --target gpu-egl -t robovif-gpu .
docker run --rm -it --gpus all -v "$PWD/results:/opt/vif/src/results" robovif-gpu bash
```

Without Docker, on Linux x86_64 with Python 3.10:

```bash
# system packages (Ubuntu 22.04/24.04):
sudo apt-get install -y libosmesa6 libgl1 libegl1 libopengl0 gcc ffmpeg
```

> **Non-root GPU containers:** On containers without `apt` root access or system `libEGL.so.1`/`libOpenGL.so.0` (e.g.,
> minimal Ubuntu 24.04 GPU images), supply user-space GL/EGL libraries (`libEGL.so.1`, `libOpenGL.so.0`,
> `libOSMesa.so.8`) via `LD_LIBRARY_PATH`—for example from extracted `.deb` packages (`dpkg -x`) or `conda-forge`
> (`mesa`, `libglvnd`).

Prerequisite: install `uv` if it is not already on `PATH` (`curl -LsSf https://astral.sh/uv/install.sh | sh` or `pip install uv`).

```bash
uv venv --python 3.10 .venv && . .venv/bin/activate
uv pip sync env/requirements-bench.lock --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match
uv pip install --no-deps -e .
```

Or install directly via `pip install -e .` (add `.[data]` for LeRobot/Parquet support and `.[test]` for pytest).
Install in editable mode: the step-budget receipts check the SHA-256 of the source files they were measured with,
relative to the repository root.

### Running outside the image

Several step budgets record the runtime they were measured in (Python, package versions, robot assets and, for
block building, the C toolchain that compiles its collider). For `block_build`, when only the host C toolchain
differs outside the official Docker image (while MuJoCo 3.3.2, Python, packages, C sources, headers and flags match),
loading warns by default and stamps every result row `"certified_runtime": false` (never headline-eligible); set
`VIF_STRICT_TOOLCHAIN_RECEIPT=1` to require an identical host toolchain. For other runtime mismatches, loading refuses
unless `robovif-eval --uncertified-runtime` (or `VIF_UNCERTIFIED_RUNTIME=1`) is passed, turning the refusal into a
warning and stamping `"certified_runtime": false` with `uncertified_reasons`. A changed source file is always an
error. Details: [docs/reproducibility.md](docs/reproducibility.md).

## Quick start

Both `robovif-eval` / `robovif-eval-report` and their aliases `vif-eval` / `vif-eval-report` are installed on `PATH`.
Evaluate the example random policy on one generated test case of Touch Object (`--cases-dir` is optional when
`--allow-generated` is set, defaulting to `~/.cache/robovif/test_cases`):

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
robovif-eval --policy examples.random_policy:RandomPolicy \
    --subfamilies touch_in_order/object --splits heldout_scene --cases 1 --rollout-seeds 0 \
    --allow-generated --out results/random_touch_object
cat results/random_touch_object/summary.json
```

Use `--suite` to select a named preset (`all`, `tabletop`, `furniture`, or `lite` for the 6-subfamily **RoboVIF-Lite**
fast-iteration suite spanning Tabletop/Furniture and process/result tasks):

```bash
robovif-eval --policy examples.random_policy:RandomPolicy \
    --suite lite --quick --allow-generated --out results/random_lite
```

For faster local evaluation without changing physics or pixels, set `VIFBENCH_INSTRUCTION_CACHE_DIR` to cache
materialized instruction clips as lossless `.mp4` files across runs, and set
`VIFBENCH_VLA_IMAGE_TRANSPORT=shm` (same host) or `raw_binary` (cross-host) when using `vifbench.eval.vla_client`.

When frozen test cases are not present in `--cases-dir`, `--allow-generated` builds each test case from its published
environment seed and renders the video instructions live by running the oracle; every row is marked
`case_source: "generated"` and the summary `headline_eligible: false`. Rendering one clip live can take many minutes on
one CPU core (over 20 minutes for one pour). A render over its limit makes the rollout unscored; the limit is 1,200 s
(3,600 s for `pour_manner`) unless `VIFBENCH_RENDER_TIMEOUT_SECONDS` is set, so for `pour_manner` and `block_build` on
a slow machine use `export VIFBENCH_RENDER_TIMEOUT_SECONDS=7200`.

The same policy behind the network protocol `vif-policy/1`:

```bash
python examples/policy_server.py --policy examples.random_policy:RandomPolicy --port 8710 &
robovif-eval --server http://127.0.0.1:8710 \
    --subfamilies touch_in_order/object --splits heldout_scene --cases 1 --rollout-seeds 0 \
    --allow-generated --out results/served_touch_object
```

To plug in your own model, start with [docs/AGENT_QUICKSTART.md](docs/AGENT_QUICKSTART.md),
[examples/adapters/custom_policy_adapter.py](examples/adapters/custom_policy_adapter.py), and the minimal PyTorch GPU
adapter in [examples/adapters/minimal_pytorch_policy.py](examples/adapters/minimal_pytorch_policy.py).

A full evaluation of one method on one subfamily is 50 test cases per reported split, every sibling and 3 rollout
seeds; `--quick` runs the first 10 cases of the held-out environment and held-out mission splits with one rollout
seed. See [docs/evaluation.md](docs/evaluation.md) and [docs/interface.md](docs/interface.md).

## The 22 subfamilies

Twelve families give 22 subfamilies, the rows of the paper's results tables. A family with two difficulty levels has
a basic and an advanced subfamily. A **process** mission needs the course of the video; a **result** mission is shown
by its final state.

| Subfamily | Key (`--subfamilies`) | Hugging Face dataset | What the policy must read from the video, and do | Class | Budget |
|---|---|---|---|---|---:|
| Touch Object | `touch_in_order/object` | `robovif/touch_in_order-object` | which 3-5 of 4-8 toys were pressed and in what order; press them, touch nothing else | process | 884 |
| Touch Spatial | `touch_in_order/spatial` | `robovif/touch_in_order-spatial` | the same among 8-15 identical toys, told apart only by where they stand | process | 860 |
| Organize, copy the placement | `organize/copy_placement` | `robovif/organize-copy_placement` | which of four objects goes into which of four receptacles | result | 2,085 |
| Organize, desk zones | `organize/desk_zones` | `robovif/organize-desk_zones` | which object goes into which zone round an open book, left and right as its reader sees them | result | 2,735 |
| Pour Manner | `pour_manner/pour_tea` | `robovif/pour_manner-pour_tea` | the order of 1-5 cups and the side the spout comes in from for each; carry a teapot and pour | process | 2,175 |
| Coloring basic | `coloring/basic` | `robovif/coloring-basic` | which one or two regions of a line drawing take which close-shade marker | result | 864 |
| Coloring advanced | `coloring/advanced` | `robovif/coloring-advanced` | which four regions take which of eight close-shade markers | result | 1,455 |
| Block Build, bridge | `block_build/bridge` | `robovif/block_build-bridge` | number of openings, pier height and beam colour order; build the bridge | result | 4,255 |
| Block Build, castle | `block_build/castle` | `robovif/block_build-castle` | gatehouse and watchtower heights and battlement colours; build the castle | result | 3,786 |
| Train Cargo | `train_cargo/load` | `robovif/train_cargo-load` | which crates go onto which car and in what order from bottom to top | process | 1,641 |
| Wandwork, route | `wandwork/route` | `robovif/wandwork-route` | on which side, above or below, a wand's path passes each of 3 or 4 rune stones | process | 708 |
| Wandwork, circling | `wandwork/circling` | `robovif/wandwork-circling` | which rune stones the wand circles, in what order, how many turns and which way | process | 2,711 |
| Jump Start basic | `jump_start/basic` | `robovif/jump_start-basic` | which of two model cars is flat and which is the donor, shown only by the order of the clamps | process | 2,688 |
| Jump Start advanced | `jump_start/advanced` | `robovif/jump_start-advanced` | the same with three cars | process | 2,733 |
| Bookcase Shelves basic | `bookcase_shelves/basic` | `robovif/bookcase_shelves-basic` | which 2 or 3 of 8 shelf positions take a board | result | 1,518 |
| Bookcase Shelves advanced | `bookcase_shelves/advanced` | `robovif/bookcase_shelves-advanced` | the exact pin holes of 4 or 5 boards on three columns of ten holes | result | 2,430 |
| Box Modules basic | `box_modules/basic` | `robovif/box_modules-basic` | the column-height profile of 6 boxes in 3 columns; restack them | result | 1,669 |
| Box Modules advanced | `box_modules/advanced` | `robovif/box_modules-advanced` | the same with 10 boxes in 5 columns | result | 2,335 |
| Desk Lamp basic | `desk_lamp/basic` | `robovif/desk_lamp-basic` | the head height and beam direction of a lamp with two joints fixed; nudge it with a ball | result | 1,566 |
| Desk Lamp advanced | `desk_lamp/advanced` | `robovif/desk_lamp-advanced` | the same for a five-hinge lamp | result | 1,344 |
| Paper Cut basic | `paper_cut/basic` | `robovif/paper_cut-basic` | where and how two paper cutouts sit on a window pane | result | 1,952 |
| Paper Cut advanced | `paper_cut/advanced` | `robovif/paper_cut-advanced` | the same with four cutouts | result | 3,429 |

Budgets are control steps at 20 Hz: 3 x the 95th percentile of the oracle's length, at least 300. Every subfamily has
K = 3 siblings per test case except Jump Start basic: with two cars there are only two ways to assign the roles, so
K = 2. One page per family is in [docs/tasks/](docs/tasks/README.md); the splits and their seed windows are in
[docs/splits.md](docs/splits.md).

## Metrics

Every rollout runs the full step budget and is then judged against every sibling of its test case:

- **success rate**: the share of scored rollouts that fulfill their own mission (the headline number);
- **confusion rate**: the share that fulfill a sibling's mission instead;
- **fail rate**: the share that fulfill none; the three add up to one;
- **progress**: `completed / (required + wrong actions + invalidity)`, in [0, 1]; invalidity contributes at most 1.
  Progress is 1 exactly for protocol success. Required units are presses, objects, placed pieces, cups, regions,
  stones, clamps, boards, boxes or cutouts, depending on the family;
- **strict** (appendix): the share of test cases whose rollouts all succeed, one per sibling.

Rates are reported as percentages with one decimal. Rollouts that cannot be judged (a crash, a timeout, a transport
error) are rerun or reported apart, never counted as fails. `robovif-eval-report` (alias `vif-eval-report`) turns
three training seeds into the reported cells. Details: [docs/evaluation.md](docs/evaluation.md).

## Repository layout

| Path | What |
|---|---|
| `vifbench/` | the package: environments, the twelve families, evaluation harness, evaluators, splits, budgets, frozen-case records, render contract, and `vifbench/interface/` (the `vif-policy/1` protocol and `robovif-eval`/`vif-eval`) |
| `assets/`, `assetgen/` | meshes, textures and the procedural asset library the simulator loads |
| `baselines/` | `pi05_openpi/`: the pi0.5 baseline (dataset conversion, training, serving, `robovif-eval` policy, smoke test) |
| `env/` | Dockerfile (certified CPU OSMesa default + optional `gpu-egl` target) and hashed lock of the benchmark environment |
| `examples/` | random policy, policy-server template, case inspector, custom adapter template, and minimal PyTorch GPU policy adapter |
| `scripts/` | freezing test sets, and the block-building budget tools |
| `docs/` | agent quickstart, families, splits, evaluation protocol, interface, data, reproducibility, glossary |
| `tests/` | the test suite (`python -m pytest -q`; simulator tests are marked `sim`) |

## Citation

```bibtex
@misc{robovif2026,
  title  = {RoboVIF: A Benchmark for Visual Instruction Following in Robot Manipulation},
  author = {RoboVIF Contributors},
  year   = {2026},
  url    = {https://github.com/robovif/robovif}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Project-created data: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)). Third-party
assets keep their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
