# The policy interface: `vif-policy/1` and `robovif-eval`

The benchmark owns the test cases, the step budget and the cross-scored evaluation. The policy receives one whole
video clip per rollout, then camera images and robot state, and returns action chunks with an explicit execute
count. Frame selection, memory and inference stay on the policy's side, and simulated time stands still while the
policy computes. The same contract runs in-process (a Python object) or across a network (`vif-policy/1` over HTTP).

```text
 frozen or generated test case                        your process, or another machine
          |
 +- evaluation harness ------------------+        +- policy ----------------------+
 | simulator -> evaluator -> results     |  clip  | frame selection               |
 | owns: step budget, seeds, judging     | -----> | model, normalization          |
 |                                       | image, | action decoding               |
 | never sends: mission, case id,        | state  | memory within the rollout     |
 | sibling, env. seed, object poses      | <----- |                               |
 +---------------------------------------+ chunk  +-------------------------------+
```

## Python policies

```python
from vifbench.interface import ActionChunk, Instruction, Observation

class MyPolicy:
    def reset(self, instruction: Instruction, seed: int) -> None: ...
    def act(self, obs: Observation) -> ActionChunk: ...
    # optional: close(self) -> None; optional attribute: identity (a JSON-able dict, recorded in run.json)
```

A rollout is one `reset` followed by `act` calls. `vif-eval --policy pkg.module:factory --policy-arg k=v ...`
calls `factory(**kwargs)` once at start-up to read the policy's `identity` (then closes that instance), and once per
rollout in the process that owns the rollout.

**Instruction** (once per rollout, before the first observation):

| Field | Meaning |
|---|---|
| `frames` | `uint8[T,224,224,3]` RGB, the whole clip, one frame per 0.05 s, read-only. Pixels only: no actions, no proprioception |
| `fps`, `timestamps_s` | 20.0 and `float64[T]` |
| `step_budget`, `control_dt` | controls in this rollout (the same for all siblings), and 0.05 s |
| `action_contract` | machine-readable dict stating the executing robot's unified action law (published for all 22 subfamilies: Tabletop contracts for the 14 tabletop subfamilies and `furniture_world_setpoint_v1` for the 8 furniture subfamilies) |
| `state_schema` | `vif_full_proprio_v1` |
| `text` | `None` in the main benchmark; filled only in the language side benchmark, where `frames` is `None` |

**Observation** (before each decision):

| Field | Meaning |
|---|---|
| `image` | `uint8[224,224,3]` front camera in the subfamily's policy view ([tasks](tasks/README.md)). Most environments render it on first read (`lazy_image` passes the unrendered frame along, so a decision that does not look costs no render); Box Modules renders every frame |
| `state` | `float32[24]`: tool position (0:3), tool quaternion wxyz (3:7), finger joints (7:9), arm joints (9:16), controller command target position (16:19) and quaternion (19:23), gripper command (23) |
| `control_index`, `remaining` | controls done and left |

**ActionChunk**: `actions float32[L,7]`, `execute` (1 to L, required), `stop_at` (`None`, or a row index up to
`execute`).

- A row is a world-frame translation delta (metres per control), a world-frame left-composed rotation vector (radians per
  control) and one tool channel.
- Rows are added to the remembered end-effector setpoint, not to the measured pose. Every subfamily caps each row at
  `0.05 m` translation and `0.25 rad` rotation. All 14 tabletop subfamilies keep the setpoint within `0.10 m` and
  `0.50 rad` of the measured pose; the 8 furniture subfamilies (`furniture_world_setpoint_v1`) apply no such windup
  guard (`desk_lamp` integrates relative to the measured pointer ball).
- The harness applies rows `0 .. execute-1`, then asks again; the rest of the chunk is discarded. A chunk longer than
  the remaining budget is cut at the budget.
- `stop_at = k` applies the rows before `k` and stops; the remaining controls hold zero deltas with the last tool
  command. `ActionChunk.stop_now()` stops immediately.
- Finite values inside [-1.5, 1.5] are clipped to [-1, 1]. A wrong shape, a non-finite value or a value beyond 1.5 is
  `action_invalid`, scored fail.

Two uniform contracts cover all 22 subfamilies (no family-specific policy decoders are needed):

| Domain / Subfamilies | Rotation `a[3:6]` | Tool channel `a[6]` |
|---|---|---|
| Tabletop — Touch Object, Touch Spatial | world-frame left-composed (`0.25 rad` cap) | inert (ignored; fingers stay closed) |
| Tabletop — Organize, Pour Manner, Coloring, Train Cargo, Wandwork, Jump Start, Block Build | world-frame left-composed (`0.25 rad` cap) | **desired tool state** in `[-1, +1]` (`-1` open, `+1` closed); plant-side actuation runs inside each environment (`> 0` closed / `<= 0` open in native Panda plants, `±0.2/step` slew in Organize, continuous opening in Block Build) |
| Furniture — Paper Cut | world-frame left-composed (`0.25 rad` cap) | suction latch (`> 0.5` on, `< -0.5` off, neutral holds) |
| Furniture — Bookcase Shelves, Box Modules | inert (ignored) | tool latch (`> 0.5` on/close, `< -0.5` off/open, neutral holds) |
| Furniture — Desk Lamp | inert (ignored) | inert (ignored; pointer ball nudges the lamp) |

Always inspect `instruction.action_contract` at runtime for the machine-readable schema.

**Reading the clip is the policy's business.** The harness delivers the whole clip and records nothing about how it
is sampled; state the sampler in the policy identity. Reference samplers: `vifbench.interface.sampling.uniform(frames,
n)` (n indices including both end frames) and `all_frames(frames)`.

**Seeds.** `reset` receives one integer, `sha256("vif-policy-v1:{root_seed}:{rollout_seed}")[:8] mod 2**63`,
independent of case, environment and sibling, so the siblings share noise. A policy that samples must use only this
seed.

## `vif-policy/1` over HTTP

HTTP and JSON on the Python standard library. One rollout is one session; requests within a session are strictly
sequential, and concurrent sessions come from concurrent harness workers.

| Request | Body | Reply |
|---|---|---|
| `GET /health` | | `protocol` (`"vif-policy/1"`), `model` (the policy's identity), `capabilities {state_schema, max_chunk, max_sessions, deterministic}` |
| `HEAD /clips/<sha256>` | | 200 if the server holds the clip, else 404 |
| `PUT /clips/<sha256>` | raw `uint8` frames, header `X-VIF-Shape: T,224,224,3` | `{ok}`; the server checks the hash |
| `POST /reset` | `session` (128 random bits, hex), `clip_sha256`, `shape` (`[T,224,224,3]`), `fps`, `step_budget`, `control_dt`, `action_contract`, `state_schema`, `seed`; the language side benchmark sends `text` instead of `clip_sha256`, `shape` and `fps` | `{ok}` |
| `POST /act` | `session`, `request_id` (1, 2, ...), `control_index`, `remaining`, `front_png` (base64 PNG), `state` (24 numbers) | `{actions, execute, stop_at, timing_s}` |
| `POST /close` | `session` | `{ok}` |

Clips are addressed by content, so a clip uploaded for an earlier rollout seed is not sent again. `/health` is read
before any instruction is touched; a wrong protocol or state schema refuses the whole run. A connection error,
timeout, 5xx or unparsable reply makes that rollout unscored (`transport_error`, `transport_timeout`); it is rerun
from reset, never resumed, and the client never retries within a rollout, so a chunk is never executed twice. A
well-formed reply with a wrong shape or bad values is `action_invalid`, scored fail.

A reference server wraps any Python policy factory:

```bash
python -m vifbench.interface.remote --policy examples.random_policy:RandomPolicy --port 8710 [--deterministic]
```

`examples/policy_server.py` is a template for serving your own model. The server runs each session on its own
thread, so a policy with shared mutable state must lock. Measured on loopback with a policy that does nothing: about
20 ms per decision for a worst-case noise image and under 0.2 s to upload a 232-frame clip.

**The pi0.5 baseline** runs as an ordinary policy:
`--policy baselines.pi05_openpi.policy:Pi05Policy` ([baselines/pi05_openpi/](../baselines/pi05_openpi/README.md)).

## `robovif-eval` (alias `vif-eval`)

```text
robovif-eval (--server URL | --policy pkg.module:factory [--policy-arg k=v ...])
             (--subfamilies FAMILY/SUBFAMILY ... | --suite {all,tabletop,furniture,lite} | --all-subfamilies)
             (--splits heldout_scene heldout_mission unseen_combination [--cases 50] | --quick)
             [--rollout-seeds 0 1 2] [--training-seed 0] [--root-seed 20320261025]
             [--cases-dir DIR] [--allow-generated] [--case-seeds S ...] [--workers N]
             --out DIR [--resume] [--save-traces] [--condition video|text] [--uncertified-runtime]
```

- `--suite` selects a preset: `all` (22 subfamilies), `tabletop` (14), `furniture` (8), or `lite` (the 6-subfamily
  **RoboVIF-Lite** preset: `touch_in_order/object`, `organize/copy_placement`, `pour_manner/pour_tea`,
  `wandwork/route`, `bookcase_shelves/basic`, `paper_cut/basic`). `--all-subfamilies` is equivalent to `--suite all`;
  all 22 keys are listed in [tasks](tasks/README.md).
- `--cases-dir` points at the frozen test sets ([splits.md](splits.md)). Required unless `--allow-generated` is given,
  in which case it defaults to `~/.cache/robovif/test_cases`. Without `--allow-generated`, a missing case refuses the
  run before any rollout. With it, a missing case is generated from its environment seed and its clip rendered live;
  such rows have `case_source: "generated"` and the summary is not headline-eligible.
- `--workers N` runs N rollouts in parallel processes (spawned; each worker builds its own policy).
- `--resume` continues an interrupted run in the same `--out`; unscored rows are retried, scored rows are kept.
- `--save-traces` also writes each rollout's executed commands and sparse states to `OUT/traces/`.
- `--uncertified-runtime` runs outside the certified image: a step budget whose recorded runtime differs warns
  instead of refusing, and every row is stamped `"certified_runtime": false` with `uncertified_reasons`
  ([reproducibility.md](reproducibility.md)). For `block_build`, host C toolchain hash mismatches outside the official
  Docker image default to warning and stamping `"certified_runtime": false` automatically (set
  `VIF_STRICT_TOOLCHAIN_RECEIPT=1` to require an identical host C toolchain).
- **Fast evaluation flags** (zero physics or pixel changes):
  - `--suite lite` runs the 6-subfamily **RoboVIF-Lite** subset for rapid iteration.
  - `VIFBENCH_INSTRUCTION_CACHE_DIR=/path/to/cache` enables the content-addressed lossless `.mp4` disk cache
    (`vifbench/eval/instruction_cache.py`) so live-materialized instruction clips are decoded bit-identically in ~1 s
    instead of re-running the oracle.
  - `VIFBENCH_VLA_IMAGE_TRANSPORT=shm|raw_binary` selects zero-PNG shared-memory (`shm`, same host) or raw binary
    (`raw_binary`, cross-host) RGB frame transport for `vifbench.eval.vla_client` HTTP servers (default `png_b64`).
- `vif-eval` sets `OPENBLAS_CORETYPE=Haswell`, turns off numpy's AVX-512 dispatch (re-executing itself if needed) and
  raises the rollout wall-clock limit to 10,800 s; see [reproducibility.md](reproducibility.md).

One result row, with illustrative values:

```json
{"key": "touch_in_order/object", "family": "touch_in_order", "subfamily": "object", "split": "heldout_scene", "scene_seed": 11000,
 "case_uid": "cada9073ea1b172f", "sibling": 0, "rollout_seed": 0, "training_seed": 0,
 "status": "budget_exhausted", "outcome": "success", "fulfilled": [true, false, false], "progress": 1.0,
 "controls_used": 884, "step_budget": 884, "policy_decisions": 89, "case_source": "frozen",
 "clip_sha256": "...", "initial_state_sha256": "...", "final_state_sha256": "...",
 "versions": {"code": "<commit>", "render_contract": {"shared": 81, "touch_in_order": 23}, "mujoco": "3.3.2",
              "protocol": "vif-policy/1", "schema": "vif.results.v1"},
 "certified_runtime": true, "wall_s": 412.0, "policy_s": 96.0}
```

`outcome` is null for an unscored rollout, with the reason in `status`. `versions.code` is the git commit of the
checked-out repository; outside a git checkout set `VIF_SOURCE_COMMIT` to record it.

## Rendering and parity

`vif-eval` renders with OSMesa unless `MUJOCO_GL` is set. Under OSMesa a repeated run reproduces each rollout's
executed commands exactly. EGL rendering is faster on a GPU but not byte-deterministic, even on one machine, and can
change a verdict; use OSMesa for any comparison across runs. `run.json` records the renderer.

## Training data binding

The training datasets bind field for field: `observation.images.front` is the observation `image`,
`observation.state` is `state`, `action` is one action row, and `instruction.video_reference` is the instruction
`frames`, at the same 20 fps and 224 px ([data.md](data.md)).
