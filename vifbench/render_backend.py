"""MuJoCo offscreen render backend: osmesa (CPU, the default) or EGL (NVIDIA GPU).

The switch is MuJoCo's own ``MUJOCO_GL``, read when ``mujoco`` is imported. Every
vif-bench entry point only ``setdefault``s it to ``osmesa``, so exporting

    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0

before launching selects EGL everywhere, with no code change. This module is
import-light on purpose (``os`` only) and adds what the bare variables do not:

* :func:`configure` validates and completes the variables. ``PYOPENGL_PLATFORM`` must
  agree with ``MUJOCO_GL``, and under EGL ``MUJOCO_EGL_DEVICE_ID`` defaults to 0.
  Without a device id MuJoCo takes the first EGL device that initializes, which
  on our machines can be Mesa's software device (llvmpipe through EGL).
* ``python -m vifbench.render_backend`` is the preflight. It renders one frame and
  prints the backend and ``GL_RENDERER``, and it exits 1 when EGL landed on a software
  rasterizer. Run it once per a simulator machine / launch script before a bulk job.
* :func:`contract_backend` is the backend name a render contract binds.

The backend is part of the render contract: EGL and osmesa rasterize the same
scene with small per-pixel differences, and EGL is not byte-deterministic
(docs/reproducibility.md). The media fingerprint
(``vifbench.eval.audit_evidence._render_settings``) already records ``MUJOCO_GL``.
"""
from __future__ import annotations

import os
import sys

RENDER_BACKENDS = ("osmesa", "egl")
DEFAULT_BACKEND = "osmesa"
_SOFTWARE_MARKERS = ("llvmpipe", "softpipe", "swrast", "software rasterizer")


class RenderBackendError(RuntimeError):
    """Inconsistent or unusable render backend configuration."""


def contract_backend(env=None) -> str:
    """``osmesa`` / ``egl``: the backend a render contract should bind. Carries no
    device id, so EGL workers on several GPUs share one contract."""
    env = os.environ if env is None else env
    backend = (env.get("MUJOCO_GL") or DEFAULT_BACKEND).strip().lower()
    if backend not in RENDER_BACKENDS:
        raise RenderBackendError(f"MUJOCO_GL={backend!r}: vif-bench supports {RENDER_BACKENDS}")
    return backend


def configure(env=None, backend: str | None = None) -> str:
    """Resolve the backend (``backend`` argument, else ``MUJOCO_GL``, else osmesa),
    export ``MUJOCO_GL`` / ``PYOPENGL_PLATFORM`` (and the EGL device id), return it.

    Call before ``mujoco`` is imported; raises on contradicting variables."""
    env = os.environ if env is None else env
    current = (env.get("MUJOCO_GL") or "").strip().lower()
    if backend is not None:
        backend = backend.strip().lower()
        if current and current != backend:
            raise RenderBackendError(f"requested backend {backend!r} but MUJOCO_GL={current!r}")
    else:
        backend = current or DEFAULT_BACKEND
    if backend not in RENDER_BACKENDS:
        raise RenderBackendError(f"render backend {backend!r}: vif-bench supports {RENDER_BACKENDS}")
    platform = (env.get("PYOPENGL_PLATFORM") or "").strip().lower()
    if platform and platform != backend:
        raise RenderBackendError(f"PYOPENGL_PLATFORM={platform!r} contradicts MUJOCO_GL={backend!r}")
    env["MUJOCO_GL"] = backend
    env["PYOPENGL_PLATFORM"] = backend
    if backend == "egl" and not env.get("MUJOCO_EGL_DEVICE_ID"):
        env["MUJOCO_EGL_DEVICE_ID"] = "0"
    return backend


def is_software_renderer(renderer: str) -> bool:
    text = renderer.lower()
    return any(marker in text for marker in _SOFTWARE_MARKERS)


def current_gl_renderer() -> str | None:
    """``GL_RENDERER`` of the current GL context (None when PyOpenGL cannot answer)."""
    try:
        from OpenGL import GL

        value = GL.glGetString(GL.GL_RENDERER)
    except Exception:  # noqa: BLE001 - no context / no PyOpenGL
        return None
    if value is None:
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


def check_renderer(renderer: str | None, env=None) -> None:
    """Raise when EGL was requested but ``renderer`` is a software rasterizer
    (``VIF_EGL_ALLOW_SOFTWARE=1`` permits it)."""
    env = os.environ if env is None else env
    if contract_backend(env) != "egl" or not renderer:
        return
    if is_software_renderer(renderer) and env.get("VIF_EGL_ALLOW_SOFTWARE") != "1":
        raise RenderBackendError(
            f"MUJOCO_GL=egl rendered with a software device ({renderer!r}, "
            f"MUJOCO_EGL_DEVICE_ID={env.get('MUJOCO_EGL_DEVICE_ID')!r}); "
            "select the NVIDIA EGL device (docs/reproducibility.md)")


def preflight() -> dict:
    """Render one frame with the configured backend; return backend + GL_RENDERER."""
    backend = configure()
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><light pos='0 0 2'/><geom type='box' size='.1 .1 .1'/></worldbody></mujoco>")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=48, width=64)
    try:
        renderer.update_scene(data)
        image = renderer.render()
        name = current_gl_renderer()
    finally:
        renderer.close()
    check_renderer(name)
    return {"backend": backend, "gl_renderer": name, "egl_device": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
            "nonblank": bool(image.max() > 0)}


def main() -> int:
    try:
        info = preflight()
    except RenderBackendError as exc:
        print(f"render backend preflight FAILED: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - e.g. MuJoCo cannot create the EGL display
        hint = (" (is libnvidia-gpucomp on LD_LIBRARY_PATH?)"
                if os.environ.get("MUJOCO_GL") == "egl" else "")
        print(f"render backend preflight FAILED: {type(exc).__name__}: {exc}{hint}", file=sys.stderr)
        return 1
    print(" ".join(f"{k}={v}" for k, v in info.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RENDER_BACKENDS",
    "DEFAULT_BACKEND",
    "RenderBackendError",
    "check_renderer",
    "configure",
    "contract_backend",
    "current_gl_renderer",
    "is_software_renderer",
    "preflight",
]
