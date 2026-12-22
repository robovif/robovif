# Alternative Instruction Formats

The [Hugging Face datasets](data.md) ship standard **observation-only video instructions**
(`instructions/episode_NNNNNN.mp4`, 224 × 224 RGB at 20 fps) and **ordinary-language sentences** (`mission_text`) for
all 22 manipulation families.

The five additional instruction formats studied in the [RoboVIF paper](https://arxiv.org/abs/2612.35352) are generated locally with the Python helpers in
[`vifbench.instruction_formats`](../vifbench/instruction_formats.py) and the family generators below.

| Format | Applicable families | Simulator required? | Entry point |
|---|---|---|---|
| **Goal images** | 14 Result families | No (from HF video) or Yes (from generator) | `goal_image_from_video(...)` / `materialize_goal_image(key, task)` |
| **Technical language** | 11 families | No | `technical_text(task)` / `materialize_instruction(task, language="technical")` |
| **Schematics** | `touch_in_order/spatial` | No (Pillow + NumPy only) | `render_touch_spatial_schematic(task)` |
| **Pointer & no-glow videos** | `bookcase_shelves/basic`, `box_modules/*`, `desk_lamp/*`, `paper_cut/*` (7 Result families, `a2h_human`), `touch_in_order` (human hand + `press_glow=False`) | Yes (MuJoCo OSMesa) | `cell="a2h.b1.c2.d7"` / `render_touch_human_hand(task, ...)` / `press_glow=False` |
| **Multimodal (video + language)** | All 22 families (paired HF) · `wandwork/circling` & `pour_manner/pour_tea` (additive `c4a`) | No (HF) / Yes (`c4a`) | HF `instruction.video_reference` + `mission_text` / `cell="a1.b1.c4a.d5"` |

---

## 1. Goal Images (14 Result Families)

For the 14 Result families (`vifbench.instruction_formats.RESULT_FAMILIES`: `organize/*`, `coloring/*`,
`block_build/*`, `bookcase_shelves/*`, `box_modules/*`, `desk_lamp/*`, `paper_cut/*`), the settled final state
uniquely specifies the mission.

### From a Hugging Face video instruction (no simulator required)

Every video instruction clip in the Hugging Face datasets ends on the settled goal state. Extract the final RGB frame
with `goal_image_from_video`:

```python
import av
import numpy as np
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from vifbench.instruction_formats import goal_image_from_video

repo = "robovif/bookcase_shelves-basic"
ds = LeRobotDataset(repo, episodes=[0], video_backend="pyav")
clip_path = hf_hub_download(repo, ds[0]["instruction.video_reference"], repo_type="dataset")
with av.open(clip_path) as container:
    video = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])

goal_img = goal_image_from_video(video)  # uint8[224, 224, 3]
```

### Directly from the simulator (all 14 Result families)

`materialize_goal_image(key, task)` calls the family's `materialize_instruction(task, goal_image_only=True)` and
returns a single `uint8[224, 224, 3]` RGB frame in the family's canonical policy view:

```python
from vifbench.instruction_formats import RESULT_FAMILIES, materialize_goal_image
from vifbench.interface import suite

assert "bookcase_shelves/basic" in RESULT_FAMILIES
case = suite.generate_case("bookcase_shelves/basic", "heldout_scene", 11000, condition="video")
goal_img = materialize_goal_image("bookcase_shelves/basic", case.tasks[0])
print(goal_img.shape, goal_img.dtype)  # (224, 224, 3) uint8
```

Every Result family's `materialize_instruction(task, goal_image_only=True)` (including `block_build` and `organize`)
returns a 1-frame `Instruction.videos[0]` of shape `(1, H, W, 3)` containing the settled goal frame.

---

## 2. Technical Language (11 Families)

Eleven families define a separate **technical-language** channel with exact coordinates, sRGB hex codes, angles, or
board coordinates (the other 11 families already have unambiguous ordinary-language descriptions):

- `touch_in_order/spatial`
- `pour_manner/pour_tea`
- `coloring/basic`, `coloring/advanced`
- `train_cargo/load`
- `wandwork/route`, `wandwork/circling`
- `desk_lamp/basic`, `desk_lamp/advanced`
- `paper_cut/basic`, `paper_cut/advanced`

Use `technical_text(task)` and `ordinary_text(task)` to read both descriptions uniformly across all 11 families without
handling per-family `instruction_spec` dictionary keys:

```python
from vifbench.instruction_formats import TECHNICAL_LANGUAGE_FAMILIES, ordinary_text, technical_text
from vifbench.interface import suite

for key in ("touch_in_order/spatial", "coloring/basic", "desk_lamp/basic"):
    seed = suite.published_seeds(key, "heldout_scene")[0]
    case = suite.generate_case(key, "heldout_scene", seed, condition="text")
    task = case.tasks[0]
    print(f"[{key}]")
    print("  ordinary :", ordinary_text(task))
    print("  technical:", technical_text(task))
```

All 11 families also accept `language="technical"` on `materialize_instruction(task, language="technical")` when the
task is generated with `condition="text"` (`c1_text`).

---

## 3. Schematics (`touch_in_order/spatial`)

For `touch_in_order/spatial`, a 224 × 224 top-down schematic draws every toy as a circle on the table, marks
`ROBOT SIDE` at the bottom, numbers the target toys in press order, and connects consecutive targets with arrows.
Rendering uses only Pillow and NumPy (no MuJoCo required) and reads the instruction scene's toy poses by default
(`source="instruction"`, matching the paper protocol; pass `source="test"` for test-scene poses):

```python
from vifbench.instruction_formats import render_touch_spatial_schematic
from vifbench.interface import suite

case = suite.generate_case("touch_in_order/spatial", "heldout_mission", 12000, condition="video")
schematics = [render_touch_spatial_schematic(task) for task in case.tasks]
print([img.shape for img in schematics])  # [(224, 224, 3), (224, 224, 3), (224, 224, 3)]
```

---

## 4. Pointer & No-Glow Videos

### Human-hand pointer (`a2h_human`) for `bookcase_shelves/basic`, `box_modules/*`, `desk_lamp/*`, and `paper_cut/*`

Seven Result families (`bookcase_shelves/basic`, `box_modules/*`, `desk_lamp/*`, `paper_cut/*` — listed in
`vifbench.instruction_formats.HUMAN_POINTER_FAMILIES`) support the `a2h_human` demonstrator using the bundled CC0
MakeHuman arm mesh (`assets/human_arm/arm_right.npz`). Generate a test case with `a2h` in the cell string and
materialize normally:

```python
from vifbench.eval.splits import generate_test_case
from vifbench.families.bookcase_shelves import materialize_instruction

case = generate_test_case(
    "bookcase_shelves",
    11000,
    "a2h.b1.c2.d7",
    split="heldout_scene",
    profile="easy",
)
inst = materialize_instruction(case.tasks[0])
print(inst.videos[0].shape, inst.meta["demonstrator"])  # (T, 512, 640, 3) a2h
```

### No-glow control (`press_glow=False`) for `touch_in_order`

In `touch_in_order/spatial` (and `touch_in_order/object`), passing `press_glow=False` disables the toy press-glow
lighting while leaving robot motion, squash deformation, physics, and evaluation unchanged (default `press_glow=True`
is untouched):

```python
from vifbench.families.touch_in_order import materialize_instruction
from vifbench.interface import suite

case = suite.generate_case("touch_in_order/spatial", "heldout_scene", 11000, condition="video")
inst_no_glow = materialize_instruction(case.tasks[0], supersample=1, press_glow=False)
print(inst_no_glow.videos[0].shape, inst_no_glow.meta["press_glow"])  # (T, 512, 640, 3) False
```

The underlying context manager `vifbench.instruction_formats.press_cue_render_mode("off")` is also available directly
for custom rendering loops.

### Kinematic human-hand press & pointing for `touch_in_order`

`render_touch_human_hand(task, ...)` renders kinematic human-hand instructions for `touch_in_order/object` and
`touch_in_order/spatial` using the same CC0 arm mesh (`assets/human_arm/arm_right.npz`):

- `mode="press"` — index finger reaches down and squashes each target toy (supports `press_glow=True` or `False`).
- `mode="point"` — index finger hovers 18 mm above each target toy (supports `press_glow=True` or `False`).
- `mode="air_point"` — non-contact open-air pointing (`style="A"`, `"B"`, or `"C"`), with no glow or squash.

```python
from vifbench.instruction_formats import render_touch_human_hand
from vifbench.interface import suite

case = suite.generate_case("touch_in_order/spatial", "heldout_scene", 11000, condition="video")
press_clip = render_touch_human_hand(case.tasks[0], mode="press", press_glow=False)
point_clip = render_touch_human_hand(case.tasks[0], mode="air_point", style="A")
print(press_clip.shape, point_clip.shape)  # (T1, 224, 224, 3) (T2, 224, 224, 3)
```

---

## 5. Multimodal (Video + Language)

### Paired video + ordinary language from Hugging Face (all 22 families)

Every Hugging Face episode pairs `instruction.video_reference` (video demonstration) with `mission_text` (ordinary
language sentence) for multimodal conditioning studies (note: `mission_text` must not be read when evaluating on the
video-only main benchmark):

```python
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo = "robovif/wandwork-circling"
ds = LeRobotDataset(repo, episodes=[0], video_backend="pyav")
row = ds[0]
video_path = hf_hub_download(repo, row["instruction.video_reference"], repo_type="dataset")
text = row["mission_text"]
print(video_path, "->", text)
```

### Additive multimodal (`c4a_additive`, e.g. `wandwork/circling` K = 4)

In the additive multimodal setting (`c4a_additive`), neither the video nor the sentence alone specifies the full
mission: in `wandwork/circling`, a short video demonstrates the primitive circling action (turn count and CW/CCW
direction) on one neutral stone while the sentence names which stones to visit and in what order, forming $K = 4$
counterfactual siblings (two primitive actions × two stone orders):

```python
from vifbench.families.wandwork import generate_test_case, materialize_instruction

case = generate_test_case(
    20000,
    "a1.b1.c4a.d5",
    split="heldout_scene",
    mission_type="circling",
)
print("siblings K =", case.k)  # 4
inst = materialize_instruction(case.tasks[0])
print("video:", inst.videos[0].shape, "| text:", inst.text)
```

`pour_manner/pour_tea` also supports `c4a_additive` (`vifbench.families.pour_manner.generate_test_case(1000, "a1.b1.c4a.d2", split="heldout_scene")`), pairing a single approach-side pouring video with cup-order text.
