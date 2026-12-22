# syntax=docker/dockerfile:1.7
# RoboVIF benchmark image: generators, simulator, renderer, judge, evaluation runner, LeRobot reader and the
# test suite.
#
# Targets:
#   - cpu (default): certified byte-deterministic CPU OSMesa image (use for reported numbers and CI).
#   - gpu-egl:       optional GPU-EGL target for fast local development / GPU policy evaluation
#                    (EGL rendering is NOT byte-deterministic; use the default cpu OSMesa target for certified runs).
#
# Build certified CPU OSMesa image from the repository root:
#   docker build -f env/Dockerfile -t robovif .
# Run the tests (the image sets every environment variable below):
#   docker run --rm --ulimit nofile=65536:65536 robovif python -m pytest -q tests
#
# Build optional GPU-EGL development/eval image:
#   docker build -f env/Dockerfile --target gpu-egl -t robovif-gpu .
#   docker run --rm --gpus all --ulimit nofile=65536:65536 robovif-gpu python -m vifbench.render_backend
#
# Hugging Face Hub offline mode is NOT forced by default so datasets and frozen test sets can be downloaded
# inside the container. Pass `-e HF_HUB_OFFLINE=1` at `docker run` time for air-gapped runs.

FROM ubuntu:22.04 AS base

ARG DEBIAN_FRONTEND=noninteractive
# The apt archive is pinned to one snapshot so the build resolves the same .deb files every time. block_build's box
# collider is compiled at run time, and construction_step_budget.json binds the SHA-256 of gcc-11, cc1, as, ld,
# libc.so.6, libm.so.6 and the C headers: a different build of any of them makes the construction budget refuse to
# load until it is re-measured in this image (scripts/measure_block_construction_budget.py). If apt cannot satisfy a pin
# from this snapshot, choose the snapshot that does.
ARG UBUNTU_SNAPSHOT=20250115T000000Z
RUN sed -i "s#http://archive.ubuntu.com/ubuntu/#http://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#; \
            s#http://security.ubuntu.com/ubuntu/#http://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#" \
        /etc/apt/sources.list \
 && apt-get -o Acquire::Check-Valid-Until=false update \
 && apt-get install -y --no-install-recommends \
        ca-certificates git \
        python3.10=3.10.12-1~22.04.7 libpython3.10=3.10.12-1~22.04.7 python3.10-dev=3.10.12-1~22.04.7 \
        python3.10-venv=3.10.12-1~22.04.7 \
        gcc=4:11.2.0-1ubuntu1 gcc-11=11.4.0-1ubuntu1~22.04 cpp-11=11.4.0-1ubuntu1~22.04 libgcc-11-dev=11.4.0-1ubuntu1~22.04 \
        binutils=2.38-4ubuntu2.6 binutils-x86-64-linux-gnu=2.38-4ubuntu2.6 libbinutils=2.38-4ubuntu2.6 \
        libc6=2.35-0ubuntu3.8 libc6-dev=2.35-0ubuntu3.8 linux-libc-dev=5.15.0-130.140 \
        libosmesa6=23.2.1-1ubuntu3.1~22.04.3 libgl1-mesa-dri=23.2.1-1ubuntu3.1~22.04.3 \
        libglapi-mesa=23.2.1-1ubuntu3.1~22.04.3 libllvm15=1:15.0.7-0ubuntu0.22.04.3 \
        libglx-mesa0=23.2.1-1ubuntu3.1~22.04.3 libgl1=1.4.0-1 libglvnd0=1.4.0-1 libglx0=1.4.0-1 \
        libglib2.0-0=2.72.4-0ubuntu2.4 \
        libegl1=1.4.0-1 libopengl0=1.4.0-1 \
        ffmpeg=7:4.4.2-0ubuntu0.22.04.1 \
 && rm -rf /var/lib/apt/lists/*

# Python environment from the hashed lock (CPython 3.10.12; numpy 1.26.4; mujoco 3.3.2; robosuite 1.5.2;
# lerobot 0.4.4 without rerun-sdk and torchcodec; torch 2.6.0+cpu). See env/overrides-bench.txt for why three
# declared dependencies are left out.
COPY env/requirements-bench.lock /opt/vif/requirements-bench.lock
RUN python3.10 -m venv /opt/vif/venv \
 && /opt/vif/venv/bin/python -m pip install --no-cache-dir --upgrade pip==26.2.1 \
 && /opt/vif/venv/bin/python -m pip install --no-cache-dir --require-hashes --no-deps \
        --extra-index-url https://download.pytorch.org/whl/cpu -r /opt/vif/requirements-bench.lock

# Numerics and rendering. These are part of the benchmark contract, not tuning (docs/reproducibility.md):
# - one thread per numeric library;
# - OpenBLAS kernel fixed to Haswell and NumPy's AVX-512 dispatch switched off, so Intel and AMD machines run the same
#   AVX2/FMA3 code paths and simulate the same physics;
# - torch and its bundled MKL held to AVX2 code paths;
# - OSMesa is the byte-checked renderer; EGL needs the host's NVIDIA libraries and is not byte-deterministic.
# robovif-eval / vif-eval sets the same kernel pins when they are missing (vifbench/interface/cli.py).
ENV PATH=/opt/vif/venv/bin:$PATH \
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    OPENBLAS_CORETYPE=Haswell \
    NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL" \
    ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 \
    XDG_CACHE_HOME=/opt/vif/cache MPLCONFIGDIR=/opt/vif/cache/matplotlib HF_HOME=/opt/vif/cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/vif/src

# The source tree, installed in editable mode so the step-budget receipts find their source files and the
# robovif-eval / robovif-eval-report / vif-eval / vif-eval-report commands exist.
COPY . /opt/vif/src
WORKDIR /opt/vif/src
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation -e .

# Compile block_build's box collider once, at build time, against this image's MuJoCo and toolchain.
RUN mkdir -p /opt/vif/cache/matplotlib /opt/vif/cache/huggingface \
 && python -c "from vifbench.families.block_build.collision import binding; binding()" \
 && python -m vifbench.render_backend

# ------------------------------------------------------------------------------
# Optional GPU-EGL stage (build with `--target gpu-egl`, run with `--gpus all`).
# Intended for fast development and GPU-accelerated evaluation; NOT byte-deterministic.
# For certified headline numbers and CI, use the default `cpu` (OSMesa) target below.
# ------------------------------------------------------------------------------
FROM base AS gpu-egl

LABEL org.opencontainers.image.title="RoboVIF (GPU-EGL development/eval)" \
      org.opencontainers.image.description="Fast GPU-EGL target; non-byte-deterministic. Use default cpu OSMesa target for certified runs."

# Register NVIDIA's GLVND EGL ICD so NVIDIA Container Toolkit (`--gpus all`) exposes headless EGL inside the container.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d \
 && printf '{\n  "file_format_version": "1.0.0",\n  "ICD": {\n    "library_path": "libEGL_nvidia.so.0"\n  }\n}\n' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

ENV MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility

# ------------------------------------------------------------------------------
# Default certified CPU OSMesa stage (byte-deterministic CI & reported results).
# ------------------------------------------------------------------------------
FROM base AS cpu

LABEL org.opencontainers.image.title="RoboVIF (Certified CPU OSMesa)" \
      org.opencontainers.image.description="Byte-deterministic CPU OSMesa RoboVIF benchmark environment."
