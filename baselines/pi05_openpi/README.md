# pi0.5 baseline (openpi)

A reference pi0.5 policy for RoboVIF: the upstream [openpi](https://github.com/Physical-Intelligence/openpi) JAX
implementation, fully fine-tuned from `pi05_base` on one family, served over openpi's websocket protocol and
evaluated with `robovif-eval` (alias `vif-eval`). Nothing in openpi is edited; `pi05.py` adds three things at run time:
a configurable list of image slots (openpi fixes three cameras), optional pooling of instruction-frame tokens, and a
data loader for the arrays written by `build_dataset.py`.

| File | Runs in | What |
|---|---|---|
| `build_dataset.py` | benchmark environment | one released dataset split (LeRobot v3.0) to flat arrays: front frames, state, actions, K uniform instruction frames per episode, mission sentences |
| `pi05.py` | openpi environment | `stats` (normalisation), `train`, `serve` |
| `pi05_data.py` | openpi environment | the training dataset and input/output transforms (imported by `pi05.py`) |
| `policy.py` | benchmark environment | the `robovif-eval` policy that talks to the server |
| `smoke.sh` | both | end-to-end check with a tiny random model, CPU only |

## How the policy reads the instruction

- **video** (main benchmark): prompt = the release's one neutral sentence, "Do the task shown in the video
  instruction."; images = the live front camera plus 8 frames of the instruction clip, chosen with
  `vifbench.interface.sampling.uniform_indices` (both ends included) once per rollout. Every frame is one more
  SigLIP image. Instruction-frame tokens are 2x2 average-pooled (256 to 64 tokens per frame), and no vision
  gradient flows back through them; the live frame keeps 256 tokens and trains the vision encoder. Without pooling,
  training is about 3x slower.
- **text** (language side benchmark): prompt = the episode's `mission_text`; one image. This is plain pi0.5 usage and
  a quick check that data, normalisation and action execution are right.

Both use the `pi05_libero` settings of openpi: 10 actions predicted per call (the client executes 5, then asks again),
quantile normalisation, no robot-state input, AdamW with lr 5e-5 after a 1,000-step warmup, EMA 0.999.

## Setup

```bash
# 1. benchmark environment: the repository README, "Installation"
# 2. openpi, pinned to the commit this baseline was tested with (needs Python 3.11; uv fetches it)
git clone https://github.com/Physical-Intelligence/openpi.git && cd openpi
git checkout 215abfb217dbac7d5f1273282331b9b1866c0479
GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
# 3. the websocket client, into the benchmark environment
uv pip install --python <vif>/.venv/bin/python -e packages/openpi-client
```

The base weights (`gs://openpi-assets/checkpoints/pi05_base/params`, 12 GB) and the PaliGemma tokenizer
(`gs://big_vision/paligemma_tokenizer.model`) download on first use. To use a local copy, pass `--base <dir>/params`
and put the tokenizer at `~/.cache/openpi/big_vision/paligemma_tokenizer.model`.

> **License & model weight terms:** Upstream `openpi` is licensed under Apache-2.0, whereas the PaliGemma / Gemma base
> weights and tokenizer (`pi05_base`, `paligemma_tokenizer.model`) are governed by **Google's Gemma Terms of Use** (not
> MIT or Apache-2.0). Review and comply with the Gemma Terms of Use before downloading or deploying those weights (see
> also [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)).

Check the whole path first (CPU only, about 15 minutes on 16 cores; downloads only the tokenizer). Pass a local
snapshot directory of `robovif/touch_in_order-object` (see [docs/data.md](../../docs/data.md)):

```bash
OPENPI=/path/to/openpi bash baselines/pi05_openpi/smoke.sh <snapshot>/touch_in_order-object /tmp/pi05_smoke
```

## Train, serve, evaluate (Touch Object)

> **Recipe vs. paper runs:** The commands below are an illustrative quick recipe on Touch Object (`6,000` steps ×
> `batch 64`, `8` instruction frames) for verifying the full pipeline. The arXiv paper's Table 1 $\pi_{0.5}$ runs use
> `6,875` updates (~640k examples) and evaluate the last saved checkpoint (see [docs/evaluation.md](../../docs/evaluation.md)).

```bash
# Local snapshot of Hugging Face repo robovif/touch_in_order-object (training split)
D=<snapshot>/touch_in_order-object; W=/path/to/work/pi05_touch          # W needs about 65 GB per Touch-size split
.venv/bin/python baselines/pi05_openpi/build_dataset.py build $D $W/data --instr-frames 8
cd baselines/pi05_openpi; PY=<openpi>/.venv/bin/python
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
$PY pi05.py stats --data $W/data --assets $W/assets
# four 80 GB GPUs: two FSDP groups of two, batch 64 (about 1.7 s per step on 80 GB GPUs)
$PY pi05.py train --data $W/data --assets $W/assets --cond video --exp touch --fsdp 2 --batch 64 --steps 6000 \
    --ckpt-dir $W/ckpt
# serve a checkpoint (one 80 GB GPU holds three servers at XLA_PYTHON_CLIENT_MEM_FRACTION=0.3)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 $PY pi05.py serve --data $W/data --assets $W/assets --cond video \
    --ckpt $W/ckpt/vif_video/touch/5999 --port 8000
```

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
robovif-eval --policy baselines.pi05_openpi.policy:Pi05Policy --policy-arg server=ws://127.0.0.1:8000 execute=5 \
    --families touch_in_order/object --splits validation --cases 30 --rollout-seeds 0 \
    --allow-generated --workers 4 --out results/pi05_touch_val
```

`train` and `serve` must get the same model options (`--cond`, `--frames`, `--pool`, `--instr-stopgrad`,
`--horizon`, `--max-tokens`). Full fine-tuning does not fit one 80 GB GPU; `--fsdp 2` shards it over two. Use a
device count divisible by `--fsdp`: three GPUs with `--fsdp 3` ran 2x slower per sample than two.

Pick the checkpoint on the `validation` split only. A server answers one request at a time (about 0.3 s for the video
model), so give each server about four `robovif-eval` workers; with more, the server is the bottleneck. The
`OPENBLAS_NUM_THREADS=1` setting keeps many workers from exhausting the machine's threads.
