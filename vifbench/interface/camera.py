"""The policy camera: what a policy sees of each family, in live instructions and in rollouts.

Every family's policy frame is 224 x 224 RGB, made the way that family's training data was made
(``suite.policy_view``):

* ``center_crop`` families render natively at 224 x 224 with the same vertical field of view;
* ``full_frame_area`` and ``full_frame_box`` families render at their native size (640 x 512) and the whole frame is
  resized to 224 x 224 (``suite.to_policy_frame``), aspect not kept.

The scene camera itself (pose, field of view, lighting) is the family group's and is never changed here.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from types import MethodType

import numpy as np

from . import suite


def environment():
    """Default to OSMesa, which is byte-deterministic; set MUJOCO_GL=egl yourself for speed on a GPU."""
    for key, value in (("MUJOCO_GL", "osmesa"), ("VIF_SUPERSAMPLE", "1")):
        os.environ.setdefault(key, value)
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])


def _configured_supersample():
    raw = os.environ.get("VIF_SUPERSAMPLE", "1")
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def public_camera(env, key, size=224):
    """Prepare a live environment of family ``key`` to render policy frames."""
    if hasattr(env, "lazy_policy_frames"):
        env.lazy_policy_frames = True
    if not suite.renders_policy_size(key):
        return env
    env.camera_width = env.camera_height = size
    if hasattr(env, "_supersample") and getattr(env, "_mj_renderer", None) is None:
        target = _configured_supersample()
        if target is not None:
            env._supersample = target
    if type(env).__module__.startswith("vifbench.families.coloring"):
        env.native_render_size = (size, size)
    if type(env).__module__.startswith("vifbench.families.pour_manner"):
        env._render_state = MethodType(_pour_frame, env)
    return env


class PolicyFrame:
    """A lazily rendered native frame, converted to the family's 224 x 224 policy frame on first read."""
    __slots__ = ("_source", "_key", "_value")

    def __init__(self, source, key):
        self._source, self._key, self._value = source, key, None

    def __array__(self, dtype=None, copy=None):
        if self._value is None:
            frame = np.asarray(self._source)
            if frame.shape[:2] != (224, 224):
                frame = suite.to_policy_frame(self._key, frame)
            self._value = np.ascontiguousarray(frame, dtype=np.uint8)
        return self._value if dtype is None else self._value.astype(dtype)


def policy_image(key, image):
    return image if suite.renders_policy_size(key) else PolicyFrame(image, key)


def _pour_frame(env, model, physics):
    mj = env._mj
    scratch = mj.MjData(model)
    mj.mj_setState(model, scratch, physics, mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_forward(model, scratch)
    temporary = model is not env.model
    renderer = None if temporary else env._renderer
    if renderer is None:
        renderer = mj.Renderer(model, height=env.camera_height, width=env.camera_width)
        if not temporary:
            env._renderer = renderer
    try:
        renderer.update_scene(scratch, camera=env.camera_name, scene_option=env._native_scene_option)
        env._augment_tea_scene(renderer, model, scratch)
        return renderer.render().copy()
    finally:
        if temporary:
            renderer.close()


@contextmanager
def policy_camera(key):
    """Instruction recordings of a center_crop family render at 224 x 224; other families keep their native size."""
    from vifbench.eval.instruction_cache import instruction_render_profile

    view = suite.policy_view(key)
    if not suite.renders_policy_size(key):
        with instruction_render_profile(f"policy:{view}", "native"):
            yield
        return
    from vifbench.eval.runner import robot_env_class_for_family
    import mujoco

    family = suite.FAMILIES[key]["family"]
    cls = robot_env_class_for_family(family, "gripper")
    if cls is None:
        raise ValueError(f"no robot instruction materializer for {family}")
    original_renderer, original_init = mujoco.Renderer, cls.__init__

    class AdmissionRenderer(original_renderer):
        def __init__(self, model, *args, **kwargs):
            height = kwargs.get("height", args[0] if args else 240)
            width = kwargs.get("width", args[1] if len(args) > 1 else 320)
            model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
            model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))
            super().__init__(model, *args, **kwargs)

    def init(env, *args, **kwargs):
        target = _configured_supersample()
        if "supersample" in kwargs and target is not None:
            kwargs["supersample"] = target
        original_init(env, *args, **kwargs)
        public_camera(env, key)

    cls.__init__, mujoco.Renderer = init, AdmissionRenderer
    try:
        with instruction_render_profile(f"policy:{view}", (224, 224)):
            yield
    finally:
        cls.__init__, mujoco.Renderer = original_init, original_renderer


def materialize_live(case, index, key):
    """The video instruction of sibling ``index``, as uint8 [T, 224, 224, 3] policy frames."""
    from vifbench.eval.runner import _materialize_one_instruction_timed
    from vifbench.core.instruction import Instruction

    task = case.tasks[index]
    if task.cell.c == "c1_text":
        return Instruction(c=task.cell.c, text=task.instruction_spec["text"])
    saved = os.environ.get("VIFBENCH_RENDER_TIMEOUT_SECONDS")
    if suite.FAMILIES[key]["family"] == "pour_manner" and saved is None:
        os.environ["VIFBENCH_RENDER_TIMEOUT_SECONDS"] = "3600"  # one pour clip can take over 20 minutes on one core
    try:
        with policy_camera(key):
            # Public instructions use the policy-frame cache after this conversion.
            instruction = _materialize_one_instruction_timed(case, index, render=True, instruction_cache_dir="")
    finally:
        if saved is None:
            os.environ.pop("VIFBENCH_RENDER_TIMEOUT_SECONDS", None)
    if len(instruction.videos) != 1:
        raise ValueError("one native video instruction required")
    frames = np.asarray(instruction.videos[0])
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"materializer returned {frames.dtype} {frames.shape}")
    if frames.shape[1:3] != (224, 224):
        frames = np.stack([suite.to_policy_frame(key, frame) for frame in frames])
    return Instruction(c=task.cell.c, text=None, videos=[frames],
                       meta={"source": "runtime materializer", "policy_view": suite.policy_view(key)})


@contextmanager
def capture_environments(key, on_env):
    from vifbench.eval import family_registry, runner

    original_make, original_env = family_registry.make_env, runner._env
    attached = []

    def attach(env):
        if not any(item is env for item in attached):
            public_camera(env, key)
            attached.append(env)
            on_env(env)
        return env

    def make(*args, **kwargs):
        return attach(original_make(*args, **kwargs))

    def direct(*args, **kwargs):
        return attach(original_env(*args, **kwargs))

    family_registry.make_env, runner._env = make, direct
    try:
        yield
    finally:
        family_registry.make_env, runner._env = original_make, original_env
