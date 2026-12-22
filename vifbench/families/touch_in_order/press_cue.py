"""Render-only press-cue modes for Touch in Order instruction videos.

``vifbench.envs.touch_toys`` styles each toy geom through ``apply_press_cue(geom, lit, kind)``,
called from ``ToyPressSync.deform_scene`` on each fresh ``MjvScene``. Inside
``press_cue_render_mode(mode)``, that callback is temporarily replaced with:

* ``"glow"``: default press-glow lighting when a touch is accepted.
* ``"off"``:  no-glow control — every toy keeps its unlit (frosted) appearance even
  after an accepted touch (calls the original function with ``lit=False``).
* ``"mask"``: flat magenta cue-carrying parts (diagnostic toy mask).

Only rendered geoms change: accepted-touch latching, squash deformation, physics,
and evaluation remain untouched.
"""
from __future__ import annotations

from typing import Any

from vifbench.envs import touch_toys

MODES = ("glow", "off", "mask")
MASK_RGB = (1.0, 0.0, 1.0)
_ORIGINAL = touch_toys.apply_press_cue


def _is_marking(geom: Any) -> bool:
    import numpy as np

    rgba = geom.rgba
    luminance = 0.3 * float(rgba[0]) + 0.59 * float(rgba[1]) + 0.11 * float(rgba[2])
    return luminance < touch_toys.TOY_MARKING_LUMINANCE or float(np.max(geom.size)) < touch_toys.TOY_MARKING_SIZE


def _off(geom: Any, lit: bool, kind: str = "") -> None:
    _ORIGINAL(geom, False, kind)


def _mask(geom: Any, lit: bool, kind: str = "") -> None:
    if _is_marking(geom):
        return
    geom.rgba[:3] = MASK_RGB
    geom.emission = 1.0
    geom.specular = 0.0
    geom.shininess = 0.0


_FUNCTIONS = {"glow": _ORIGINAL, "off": _off, "mask": _mask}


def current_mode() -> str:
    fn = touch_toys.apply_press_cue
    return next((mode for mode, func in _FUNCTIONS.items() if func is fn), "unknown")


class press_cue_render_mode:
    """Context manager: render Touch in Order toys with the given press-cue mode."""

    def __init__(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown press-cue mode {mode!r}; expected one of {MODES}")
        self.mode = mode
        self._previous: Any = None

    def __enter__(self) -> press_cue_render_mode:
        self._previous = touch_toys.apply_press_cue
        touch_toys.apply_press_cue = _FUNCTIONS[self.mode]
        return self

    def __exit__(self, *exc: Any) -> None:
        touch_toys.apply_press_cue = self._previous


__all__ = ["MASK_RGB", "MODES", "current_mode", "press_cue_render_mode"]
