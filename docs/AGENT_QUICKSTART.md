# RoboVIF Agent & External Policy Quickstart

This reference gives humans and coding agents the exact tensor contracts, per-family action semantics across all 22
RoboVIF families, HTTP `vif-policy/1` wire specification, and copy-paste smoke commands.

## 1. Environment & Headless Setup (CPU OSMesa vs GPU EGL)

`vifbench.interface.camera.environment()` automatically sets `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`
whenever `MUJOCO_GL` is unset, so CPU-only Linux machines work out of the box.

```bash
# Required system libraries (Ubuntu 22.04/24.04): libosmesa6 libgl1 gcc ffmpeg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Optional: explicitly select GPU EGL for fast local development (not byte-deterministic)
# export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

Note on step-budget receipts & `block_build` native C collider: on first use, `vifbench/families/block_build/collision.py`
compiles a tiny C11 box-distance library into the user cache using `gcc`. Inside the certified CPU OSMesa Docker image
(`env/Dockerfile`), all runtime receipts match automatically. Outside that image:
- Host C toolchain hash mismatches for `block_build` (when MuJoCo 3.3.2, Python, packages, C sources, headers and flags
  all match) warn by default and stamp results `"certified_runtime": false` (set `VIF_STRICT_TOOLCHAIN_RECEIPT=1` to
  require an identical host toolchain).
- Other runtime receipt mismatches require `--uncertified-runtime` (or `VIF_UNCERTIFIED_RUNTIME=1`), which turns them
  into warnings and stamps results `"certified_runtime": false`; source-file hash mismatches remain hard errors.

Optional fast-evaluation environment variables (zero physics/pixel impact):
- `VIFBENCH_INSTRUCTION_CACHE_DIR=/path/to/cache`: caches materialized instruction clips as lossless `.mp4` files (schema `vifbench.instruction_cache.v2`, bound to render profile, resolution, render-contract version, and `MUJOCO_GL` backend).
- `VIFBENCH_VLA_IMAGE_TRANSPORT=shm|raw_binary`: bypasses PNG+base64 encoding (`shm` for same-host shared memory,
  `raw_binary` for raw RGB HTTP payloads; default `png_b64`). Applies **only** to
  `vifbench.eval.vla_client.Pi05ClientPolicy` and **not** to `robovif-eval --server` (`vif-policy/1`, which always
  sends `front_png`).

## 2. Exact Observation & State Layout (`vif_full_proprio_v1`)

At every policy decision step, `Observation` provides:
- `obs.image`: `uint8[224, 224, 3]` RGB front camera (lazily rendered on first access via `obs.lazy_image`).
- `obs.state`: `float32[24]` read-only finite vector:

| Slice | Dim | Name | Units | Meaning |
|---|---:|---|---|---|
| `0:3` | 3 | `eef_pos_xyz` | m | Measured end-effector / tool position in world frame |
| `3:7` | 4 | `eef_quat_wxyz` | — | Measured tool-to-world orientation quaternion `(w, x, y, z)` |
| `7:9` | 2 | `gripper_qpos` | m | Two gripper / tool finger joint positions |
| `9:16` | 7 | `arm_qpos` | rad | Panda `joint1..joint7` positions (`0` for `desk_lamp` pointer ball) |
| `16:19` | 3 | `command_eef_pos_xyz` | m | Current controller setpoint position in world frame |
| `19:23` | 4 | `command_eef_quat_wxyz` | — | Current controller setpoint orientation (`wxyz`, hemisphere-aligned to `3:7`) |
| `23` | 1 | `gripper_command` | — | Current controller tool / gripper command |

- `obs.control_index`: integer control steps executed so far (`0 .. step_budget - 1`).
- `obs.remaining`: integer control steps remaining (`step_budget - control_index`).

Once per rollout (`policy.reset(instruction, seed)`), `Instruction` provides:
- `instruction.frames`: `uint8[T, 224, 224, 3]` RGB video at `20.0` fps (pixels only; `None` in `--condition text`).
- `instruction.text`: ordinary-language string (`None` in `--condition video`).
- `instruction.step_budget`: exact integer control budget (`control_dt = 0.05` s, 20 Hz).
- `instruction.action_contract`: machine-readable `dict` published for all 22 families describing the active robot's action law (translation/rotation caps, integration mode, and tool channel semantics).
- `seed`: deterministic 63-bit integer (`sha256("vif-policy-v1:{root_seed}:{rollout_seed}")[:8] mod 2**63`).

## 3. Exact 7-D Action Contract & `±1.5` Validation Rule

`policy.act(obs)` returns `ActionChunk(actions, execute, stop_at=None)`:
- `actions`: `float32[L, 7]` (`1 <= L <= max_chunk`, default `max_chunk = 4096`).
- `execute`: `int` in `1 .. L` (harness executes rows `0 .. execute - 1`, then queries again).
- `stop_at`: `None`, or `int` in `0 .. execute` (stops after `stop_at` rows and holds zero deltas + last tool command for the remaining budget; use `ActionChunk.stop_now()` to stop immediately).
- **`±1.5` rule**:
  - Every entry MUST be finite and within `[-1.5, 1.5]`.
  - Values inside `[-1.5, 1.5]` are clipped to `[-1.0, 1.0]` before execution.
  - Any wrong shape, non-finite value (`NaN`/`Inf`), or `|value| > 1.5` immediately terminates the rollout as `status="action_invalid"` (scored **fail**).

Each 7-D row is `[dx, dy, dz, rx, ry, rz, tool]`:
- `0:3` (`dx, dy, dz`): world-frame translation delta (metres per 0.05 s control).
- `3:6` (`rx, ry, rz`): rotation vector delta (radians per 0.05 s control).
- `6` (`tool`): end-effector tool / gripper / suction channel.

## 4. Per-Family Action, Tool & Camera Table (22 Families)

All 22 families share a 20 Hz world-frame 7-D action space (`0.050 m` translation cap, `0.25 rad` world-frame
left-composed rotation cap where active). Inspect `instruction.action_contract` at runtime for exact per-family tool,
integration, and windup-guard settings.

| Family Group | Family Keys (`--families`) | Type | Trans. Cap (m) | Rot. `3:6` (rad) | Tool Channel `6` | 224 px Policy View |
|---|---|---|---:|---|---|---|
| `touch_in_order` | `touch_in_order/object`, `touch_in_order/spatial` | Process | 0.050 | active (0.25) | inert (ignored; fingers closed) | center crop |
| `jump_start` | `jump_start/basic`, `jump_start/advanced` | Process | 0.050 | active (0.25) | desired state `[-1, +1]` (`>0` close, `<=0` open) | full frame (AREA) |
| `organize` | `organize/copy_placement`, `organize/desk_zones` | Result | 0.050 | active (0.25) | desired state `[-1, +1]` (plant slews `±0.2/step`) | center crop |
| `wandwork` | `wandwork/route`, `wandwork/circling` | Process | 0.050 | active (0.25) | desired state `[-1, +1]` (`>0` close, `<=0` open) | full frame (BOX) |
| `train_cargo` | `train_cargo/load` | Process | 0.050 | active (0.25) | desired state `[-1, +1]` (`>0` close, `<=0` open) | center crop |
| `pour_manner` | `pour_manner/pour_tea` | Process | 0.050 | active (0.25) | desired state `[-1, +1]` (`>0` close, `<=0` open) | center crop |
| `coloring` | `coloring/basic`, `coloring/advanced` | Result | 0.050 | active (0.25) | desired state `[-1, +1]` (`>0` close, `<=0` open) | center crop |
| `block_build` | `block_build/bridge`, `block_build/castle` | Result | 0.050 | active (0.25) | desired state `[-1, +1]` (continuous opening) | center crop |
| `bookcase_shelves` | `bookcase_shelves/basic`, `bookcase_shelves/advanced` | Result | 0.050 | **inert** | suction latch (`>0.5` ON, `<-0.5` OFF, else hold) | full frame (AREA) |
| `box_modules` | `box_modules/basic`, `box_modules/advanced` | Result | 0.050 | **inert** | gripper latch (`>0.5` close, `<-0.5` open, else hold) | full frame (AREA) |
| `desk_lamp` | `desk_lamp/basic`, `desk_lamp/advanced` | Result | 0.050 | **inert** | **inert** (contact pointer ball; `arm_qpos` is 0) | full frame (AREA) |
| `paper_cut` | `paper_cut/basic`, `paper_cut/advanced` | Result | 0.050 | **active** (0.25, world-frame left-composed) | suction latch (`>0.5` ON, `<-0.5` OFF, else hold) | full frame (AREA) |

## 5. HTTP `vif-policy/1` Wire Protocol

Standard HTTP/1.1 + JSON (zero simulator dependencies on the server side; reference server in `vifbench/interface/remote.py` and `examples/policy_server.py`).

| Route | Request | Response (`200 OK`) |
|---|---|---|
| `GET /health` | — | `{"protocol": "vif-policy/1", "model": {...}, "capabilities": {"state_schema": "vif_full_proprio_v1", "max_chunk": 4096, "max_sessions": 64, "deterministic": false}}` |
| `HEAD /clips/<sha256>` | — | `200` if clip cached, else `404` |
| `PUT /clips/<sha256>` | Raw `uint8` bytes + header `X-VIF-Shape: T,224,224,3` | `{"ok": true}` |
| `POST /reset` | `{"session": "<32-hex>", "clip_sha256": "<64-hex>", "shape": [T,224,224,3], "fps": 20.0, "step_budget": N, "control_dt": 0.05, "action_contract": {...}, "state_schema": "vif_full_proprio_v1", "seed": int}` *(text mode sends `"text"` instead of clip fields)* | `{"ok": true}` |
| `POST /act` | `{"session": "<32-hex>", "request_id": 1..N, "control_index": int, "remaining": int, "front_png": "<base64 224x224 PNG>", "state": [24 floats]}` | `{"actions": [[7 floats], ...], "execute": int, "stop_at": int\|null, "timing_s": float}` |
| `POST /close` | `{"session": "<32-hex>"}` | `{"ok": true}` |

Error semantics: HTTP `422` on `/act` -> `action_invalid` (scored fail); connection/timeout/5xx -> `transport_error`/`transport_timeout` (unscored, retried from reset on `--resume`).

## 6. Copy-Paste Smoke Commands

```bash
# In-process smoke (generated case; --cases-dir is optional with --allow-generated)
robovif-eval --policy examples.adapters.custom_policy_adapter:CustomAdapterPolicy \
    --families touch_in_order/object --splits heldout_scene --cases 1 --rollout-seeds 0 \
    --allow-generated --out /tmp/robovif_inproc_smoke

# Minimal PyTorch GPU/CPU policy adapter smoke
robovif-eval --policy examples.adapters.minimal_pytorch_policy:MinimalPyTorchPolicy \
    --families touch_in_order/object --splits heldout_scene --cases 1 --rollout-seeds 0 \
    --allow-generated --out /tmp/robovif_torch_smoke

# Cross-process HTTP vif-policy/1 smoke
python examples/policy_server.py --policy examples.random_policy:RandomPolicy --port 8710 &
SERVER_PID=$!
sleep 1
robovif-eval --server http://127.0.0.1:8710 \
    --families touch_in_order/object --splits heldout_scene --cases 1 --rollout-seeds 0 \
    --allow-generated --out /tmp/robovif_http_smoke
kill $SERVER_PID

# Inspect any of the 22 families without rendering
python examples/show_case.py paper_cut/advanced heldout_scene 14000
```
