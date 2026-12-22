"""Render backend selection and preflight (vifbench.render_backend)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from vifbench import render_backend as rb

ROOT = Path(__file__).resolve().parents[1]


def test_default_is_osmesa():
    env = {}
    assert rb.configure(env) == "osmesa"
    assert env == {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}


def test_egl_completes_platform_and_device():
    env = {"MUJOCO_GL": "EGL"}
    assert rb.configure(env) == "egl"
    assert env["PYOPENGL_PLATFORM"] == "egl" and env["MUJOCO_EGL_DEVICE_ID"] == "0"
    env = {"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "2"}
    rb.configure(env)
    assert env["MUJOCO_EGL_DEVICE_ID"] == "2"
    env = {}
    assert rb.configure(env, backend="egl") == "egl" and env["MUJOCO_GL"] == "egl"


@pytest.mark.parametrize("env,backend", [
    ({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "osmesa"}, None),
    ({"MUJOCO_GL": "osmesa"}, "egl"),
    ({"MUJOCO_GL": "glfw"}, None),
    ({}, "glx"),
])
def test_contradictions_are_errors(env, backend):
    with pytest.raises(rb.RenderBackendError):
        rb.configure(dict(env), backend=backend)


def test_entry_point_setdefault_keeps_an_exported_backend():
    # what every script does before importing mujoco
    env = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}
    env.setdefault("MUJOCO_GL", "osmesa")
    env.setdefault("PYOPENGL_PLATFORM", "osmesa")
    assert rb.configure(env) == "egl"


def test_contract_backend_has_no_device_id():
    assert rb.contract_backend({"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "0"}) ==\
        rb.contract_backend({"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "1"}) == "egl"
    assert rb.contract_backend({}) == "osmesa"


@pytest.mark.parametrize("name,software", [
    ("llvmpipe (LLVM 15.0.7, 256 bits)", True),
    ("softpipe", True),
    ("Mesa swrast", True),
    ("NVIDIA A800-SXM4-80GB/PCIe/SSE2", False),
])
def test_software_detection(name, software):
    assert rb.is_software_renderer(name) is software


def test_check_refuses_software_egl():
    llvmpipe = "llvmpipe (LLVM 15.0.7, 256 bits)"
    with pytest.raises(rb.RenderBackendError):
        rb.check_renderer(llvmpipe, {"MUJOCO_GL": "egl"})
    rb.check_renderer(llvmpipe, {"MUJOCO_GL": "egl", "VIF_EGL_ALLOW_SOFTWARE": "1"})
    rb.check_renderer("NVIDIA A800", {"MUJOCO_GL": "egl"})
    rb.check_renderer(llvmpipe, {"MUJOCO_GL": "osmesa"})


def test_preflight_cli_reports_the_backend():
    env = dict(os.environ)
    out = subprocess.run([sys.executable, "-m", "vifbench.render_backend"], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    line = out.stdout.strip().splitlines()[-1]
    assert f"backend={env.get('MUJOCO_GL', 'osmesa')}" in line and "nonblank=True" in line
    if env.get("MUJOCO_GL") == "egl":
        assert "llvmpipe" not in line.lower(), line
