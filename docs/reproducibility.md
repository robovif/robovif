# Reproducibility and determinism

## The environment

The benchmark runs in one CPU environment: Python 3.10.12, numpy 1.26.4, scipy 1.15.3, MuJoCo 3.3.2,
robosuite 1.5.2, mink 0.0.5, toppra 0.6.10, LeRobot 0.4.4 (reader only) and torch 2.6.0+cpu, pinned with hashes in
`env/requirements-bench.lock` (127 packages; `env/requirements-bench.in` lists the top-level pins and
`env/overrides-bench.txt` the three declared dependencies that are deliberately left out: rerun-sdk, which needs
numpy 2; torchcodec, so that LeRobot reads videos with PyAV; and the non-headless OpenCV).

```bash
uv venv --python 3.10 .venv && . .venv/bin/activate
uv pip sync env/requirements-bench.lock --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match
uv pip install --no-deps -e .
```

`env/Dockerfile` builds the certified environment: an image on Ubuntu 22.04 with the system packages pinned (Python,
gcc, binutils, libc, Mesa/OSMesa, ffmpeg) and the lock above as its Python layer. Policies with their own heavy dependencies (for example
CUDA builds of torch) should run in their own environment and talk to the benchmark over `vif-policy/1` or another
protocol; the pi0.5 baseline runs in openpi's own environment, pinned by commit
([baselines/pi05_openpi/](../baselines/pi05_openpi/README.md)).

## Settings that are part of the benchmark

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENBLAS_CORETYPE=Haswell
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
```

- **One thread per numeric library.** Every recording, budget measurement and test ran this way.
- **OpenBLAS kernel and numpy dispatch.** Physics depends on the CPU's numeric kernels. OpenBLAS picks a different
  kernel on different CPUs (Zen on AMD EPYC, SkylakeX on an AVX-512 Xeon), and numpy uses AVX-512 loops where the CPU
  has them. Between an AMD EPYC (Zen 2) machine and an Intel Xeon (Ice Lake) machine with identical binaries, open-loop
  replays of identical actions gave different final states from the first control in 100 of 100 runs, and 3 of 100
  verdicts flipped (all pour, under 1 mm action noise); test-case generation gave different case ids for bridge,
  castle and some desk-zones cases (positions differ by at most 2.2e-13 m, missions never). With
  `OPENBLAS_CORETYPE=Haswell` and numpy's AVX-512 dispatch off, the Xeon reproduced the AMD machine bit for bit: 740 of
  740 case ids, 36 of 36 replays, 24 of 24 oracle executions. `vif-eval` and `scripts/vif_freeze_cases.py` set these
  variables and the thread counts themselves, before numpy loads (they start again if one differs), and `vif-eval`
  records them in `run.json`. This was measured on these two CPU classes with one set of binaries; another
  operating system, numpy build or CPU vendor is not covered.
- **OSMesa rendering.** OSMesa frames were identical across the two CPU classes; EGL differs from OSMesa (37-48 dB
  PSNR) and is not byte-deterministic even on one machine, which can change a verdict. Use OSMesa for anything you
  compare.
- **Video encoding is not reproducible across CPUs** (one FFmpeg binary gave different bytes on the two CPU classes),
  but decoding is: four decoders gave identical pixels for one test clip. This is why test clips are encoded once and
  shipped, and why frozen test cases check both the file hash and the decoded-pixel hash.

## Frozen test sets

Because case ids and physics depend on the machine, the reported test cases will be shipped as files (case record,
admission record, one pre-rendered clip per sibling) rather than regenerated on each machine; see
[splits.md](splits.md). A prototype of 19 frozen cases loaded on both CPU classes gave identical case ids and rollout
seeds, also for cases whose regeneration on the Xeon gives other ids. Building the full sets is pending.

## Step budgets and source receipts

The published step budgets of organize, train_cargo, bridge, castle and Jump Start are loaded from receipts that
record the SHA-256 of the source files they were measured with; the train_cargo, block-building and Jump Start
receipts also record the runtime (Python and package versions, robot assets, and for block building the compiler
toolchain and the compiled collider). Two consequences:

- Install the repository in editable mode and do not edit the bound files. A receipt whose source hashes differ
  refuses to load; to change a bound file, re-measure the budget.
- In another runtime the runtime fields differ. Inside the image built from `env/Dockerfile` they match. Outside that
  image, if a `block_build` receipt differs only in the host C compiler/binutils/libc toolchain (while MuJoCo 3.3.2,
  Python, packages, C sources, headers and compiler flags all match), loading warns by default and stamps every result
  row `"certified_runtime": false` with `uncertified_reasons` (never headline-eligible); set
  `VIF_STRICT_TOOLCHAIN_RECEIPT=1` to require an identical host toolchain. Other runtime mismatches refuse to load
  unless `robovif-eval --uncertified-runtime` (or `VIF_UNCERTIFIED_RUNTIME=1`) is given; then the mismatch is reported
  once per receipt, the run continues, and every result row carries `"certified_runtime": false` and
  `uncertified_reasons`. Such results are never headline-eligible. Note that `train_cargo`, `jump_start`, and
  `block_build` all check the Python minor version (`3.10`) and pinned simulator package versions separately from the
  host C toolchain, so running `pytest` on another Python version (such as Python 3.12) requires
  `VIF_UNCERTIFIED_RUNTIME=1`. The block-building collider is compiled with the
  system `gcc` at first use and links against the MuJoCo 3.3.2 library itself, so Block Build needs Linux, a C11
  compiler and exactly MuJoCo 3.3.2 even with `--uncertified-runtime`; `scripts/measure_block_construction_budget.py`
  re-measures the bridge and castle budgets on another toolchain.

The source hashes in these receipts, in the split reference and in the render-contract lock were recomputed for this
repository. Its code was exported from the measured tree: comments and docstrings were rewritten (an AST comparison
checks that this step changes no code), and a listed set of edits changed code outside the simulation: message
strings, the runtime-certification hook above, a typed refusal for refused environment seeds, the Jump Start row of
the policy-view table (`vifbench/eval/policy_frames.py`), the render-contract module (moved to
`vifbench/render_contract.py`), test skips for parts not in this release, and the removal of families and modules
that are not part of the benchmark. Rendering, physics, generators, oracles and evaluators are those that were
measured.

## Wall clock

Simulated time does not depend on wall-clock time. Wall-clock limits only catch failures: 180 s per policy request and
10,800 s per rollout under `vif-eval` (an oracle pour took over 1,700 s on a loaded machine). Hitting a limit makes
the rollout unscored, never a fail.
