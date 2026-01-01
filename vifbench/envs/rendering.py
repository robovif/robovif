"""Shared deterministic RGB rendering and supersampling helpers."""

from __future__ import annotations

import os

import importlib
from numbers import Integral
from types import TracebackType
from typing import Any, Callable

import numpy as np


# Recording/eval hosts can drop to 1 for throughput (training frames are
# resized downstream); galleries/stills use 2-4 for quality.
DEFAULT_SUPERSAMPLE = int(os.environ.get("VIF_SUPERSAMPLE", "2"))


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def area_downsample_rgb(
    image: np.ndarray,
    *,
    width: int,
    height: int,
    supersample: int,
) -> np.ndarray:
    """Return an exact integer area average with round-half-up quantization."""

    output_width = _positive_int(width, "width")
    output_height = _positive_int(height, "height")
    scale = _positive_int(supersample, "supersample")
    pixels = np.asarray(image)
    if pixels.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    expected_shape = (output_height * scale, output_width * scale, 3)
    if pixels.shape != expected_shape:
        raise ValueError(
            f"image must have shape {expected_shape}, got {pixels.shape}"
        )
    if scale == 1:
        return np.array(pixels, dtype=np.uint8, order="C", copy=True)

    # Integer sum of the scale x scale samples via strided adds (bit-identical to
    # blocks.sum(axis=(1, 3)), ~15x faster: at 1280x1024 x2 the reshape+reduce took
    # 72 ms/frame and was the largest cost of an EGL touch replay).
    sample_count = scale * scale
    half = sample_count // 2
    accumulator = np.uint16 if sample_count * 255 + half <= np.iinfo(np.uint16).max else np.uint32
    sums = np.zeros((output_height, output_width, 3), dtype=accumulator)
    for dy in range(scale):
        for dx in range(scale):
            sums += pixels[dy::scale, dx::scale]
    sums += half
    if sample_count & (sample_count - 1) == 0:
        sums >>= sample_count.bit_length() - 1
    else:
        sums //= sample_count
    return np.ascontiguousarray(sums.astype(np.uint8))


def _integration_state_snapshot(
    mujoco_module: Any,
    model: Any,
    data: Any,
) -> np.ndarray:
    state_spec = mujoco_module.mjtState.mjSTATE_INTEGRATION
    state = np.empty(
        mujoco_module.mj_stateSize(model, state_spec),
        dtype=np.float64,
    )
    mujoco_module.mj_getState(model, data, state, state_spec)
    return state


class SupersampledRenderer:
    """Persistent MuJoCo RGB renderer with deterministic area downsampling."""

    def __init__(
        self,
        model: Any,
        *,
        width: int,
        height: int,
        supersample: int = DEFAULT_SUPERSAMPLE,
        mujoco_module: Any | None = None,
    ) -> None:
        self.width = _positive_int(width, "width")
        self.height = _positive_int(height, "height")
        self.supersample = _positive_int(supersample, "supersample")
        self._model = model
        self._mujoco = (
            importlib.import_module("mujoco")
            if mujoco_module is None
            else mujoco_module
        )
        self._plate_well_geoms = frozenset(
            i for i in range(getattr(model, "ngeom", 0))
            if model.geom(i).name.startswith(("slot_plate_well_", "vif_slot_plate_well_"))
        )
        self._renderer: Any | None = None

        render_width = self.width * self.supersample
        render_height = self.height * self.supersample
        global_visual = model.vis.global_
        global_visual.offwidth = max(int(global_visual.offwidth), render_width)
        global_visual.offheight = max(int(global_visual.offheight), render_height)
        self._renderer = self._mujoco.Renderer(
            model,
            height=render_height,
            width=render_width,
        )

    def render(
        self,
        data: Any,
        *,
        camera: str | int,
        scene_option: Any | None = None,
        scene_transform: Callable[[Any, Any], None] | None = None,
    ) -> np.ndarray:
        """Render one frame without changing MuJoCo's integration state."""

        if self._renderer is None:
            raise RuntimeError("renderer is closed")
        before = _integration_state_snapshot(self._mujoco, self._model, data)
        try:
            self._renderer.update_scene(
                data,
                camera=camera,
                scene_option=scene_option,
            )
            if scene_transform is not None:
                scene_transform(self._renderer.scene, data)
            # Flat plate wells self-shadow (shadow acne). DECOR skips casting
            # but still receives object shadows; bases and rims keep casting.
            if self._plate_well_geoms:
                for geom in self._renderer.scene.geoms[:self._renderer.scene.ngeom]:
                    if (geom.objtype == self._mujoco.mjtObj.mjOBJ_GEOM
                            and geom.objid in self._plate_well_geoms):
                        geom.category = self._mujoco.mjtCatBit.mjCAT_DECOR
            high_resolution = self._renderer.render()
        finally:
            after = _integration_state_snapshot(self._mujoco, self._model, data)
            if not np.array_equal(after, before):
                raise AssertionError("render mutated MuJoCo integration state")
        return area_downsample_rgb(
            high_resolution,
            width=self.width,
            height=self.height,
            supersample=self.supersample,
        )

    def close(self) -> None:
        renderer = self._renderer
        self._renderer = None
        if renderer is not None:
            renderer.close()

    def __enter__(self) -> SupersampledRenderer:
        if self._renderer is None:
            raise RuntimeError("renderer is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()


__all__ = [
    "DEFAULT_SUPERSAMPLE",
    "SupersampledRenderer",
    "area_downsample_rgb",
]
