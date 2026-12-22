"""Unified helpers for alternative instruction formats studied in the RoboVIF paper.

The published Hugging Face datasets provide standard 20 fps video instructions
and ordinary-language sentences for all 22 families. This module exposes clean,
consistent Python helpers for the additional instruction formats analyzed in the
paper:

1. **Goal images** (14 Result families): single final frame from an HF video clip
   or rendered directly via ``materialize_goal_image``.
2. **Technical language** (11 families): exact coordinate / color / angle text via
   ``technical_text(task)``, abstracting over per-family spec keys.
3. **Schematics** (``touch_in_order/spatial``): deterministic 224 x 224 top-down
   2D drawings via ``render_touch_spatial_schematic(task)`` (no MuJoCo needed).
4. **Pointer & no-glow videos**: human-hand (``a2h_human``) rendering for the
   furniture families, kinematic human-hand press/pointing for Touch in Order via
   ``render_touch_human_hand``, and render-only no-glow control via
   ``press_cue_render_mode("off")`` or ``press_glow=False``.
5. **Multimodal (video + language)**: paired video + text or additive ``c4a``
   multimodal cases (e.g., ``wandwork/circling`` with K=4).
"""
from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from vifbench.families.touch_in_order.human_hand import render_human_hand_instruction as render_touch_human_hand
from vifbench.families.touch_in_order.press_cue import press_cue_render_mode
from vifbench.families.touch_in_order.schematic import (
    render_schematic as render_touch_spatial_schematic,
    render_schematic_from_poses,
)
from vifbench.interface.suite import FAMILIES, PROCESS_FAMILIES, RESULT_FAMILIES, to_policy_frame

TECHNICAL_LANGUAGE_FAMILIES: tuple[str, ...] = (
    "touch_in_order/spatial",
    "pour_manner/pour_tea",
    "coloring/basic",
    "coloring/advanced",
    "train_cargo/load",
    "wandwork/route",
    "wandwork/circling",
    "desk_lamp/basic",
    "desk_lamp/advanced",
    "paper_cut/basic",
    "paper_cut/advanced",
)

HUMAN_POINTER_FAMILIES: tuple[str, ...] = (
    "bookcase_shelves/basic",
    "box_modules/basic",
    "box_modules/advanced",
    "desk_lamp/basic",
    "desk_lamp/advanced",
    "paper_cut/basic",
    "paper_cut/advanced",
)


def ordinary_text(task: Any) -> str:
    """Return the ordinary-language instruction sentence for any of the 22 families."""
    spec = getattr(task, "instruction_spec", None) or {}
    for key in ("ordinary_text", "ordinary_language_text", "instruction_text", "text"):
        value = spec.get(key)
        if isinstance(value, str) and value.strip():
            return value
    mission = getattr(task, "mission", None) or {}
    family = mission.get("family")
    if family == "train_cargo" and "parameters" in mission:
        from vifbench.families.train_cargo import design as train_design

        return str(train_design.instruction(mission["parameters"]))
    raise ValueError(
        "ordinary language text is absent on this task; generate the case with "
        "condition='text' (or read 'mission_text' from the Hugging Face dataset)"
    )


def technical_text(task: Any) -> str:
    """Return the exact technical-language instruction for the 11 families that define one.

    Abstracts over family-specific ``instruction_spec`` keys
    (``technical_text`` vs ``technical_language_text``).
    """
    spec = getattr(task, "instruction_spec", None) or {}
    for key in ("technical_text", "technical_language_text"):
        value = spec.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError(
        "this family does not define a separate technical-language channel "
        "(its ordinary language is already exact; technical language applies to "
        f"the 11 families in TECHNICAL_LANGUAGE_FAMILIES: {', '.join(TECHNICAL_LANGUAGE_FAMILIES)})"
    )


def goal_image_from_video(frames: np.ndarray) -> np.ndarray:
    """Extract the final settled goal frame ``uint8[H, W, 3]`` from a video clip ``[T, H, W, 3]``."""
    arr = np.asarray(frames, dtype=np.uint8)
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[-1] != 3:
        raise ValueError(f"expected non-empty THW3 uint8 video array, got shape {arr.shape}")
    return arr[-1].copy()


def materialize_goal_image(key: str, task: Any, *, policy_frame: bool = True, **kwargs: Any) -> np.ndarray:
    """Render a single final goal image for any of the 14 Result families.

    Calls the family's ``materialize_instruction(task, goal_image_only=True)``
    and, when ``policy_frame=True`` (default), converts the frame to the family's
    canonical ``224 x 224`` RGB policy view.
    """
    if key not in FAMILIES:
        raise ValueError(f"unknown family {key!r}; valid keys: {', '.join(FAMILIES)}")
    if key not in RESULT_FAMILIES:
        raise ValueError(
            f"goal images only identify Result families, not Process family {key!r} "
            f"(valid Result families: {', '.join(RESULT_FAMILIES)})"
        )
    group = FAMILIES[key]["family"]
    materialize = importlib.import_module(f"vifbench.families.{group}").materialize_instruction
    instruction = materialize(task, goal_image_only=True, **kwargs)
    if instruction.videos and len(instruction.videos[0]):
        frame = np.asarray(instruction.videos[0][-1], dtype=np.uint8)
    elif instruction.images:
        frame = np.asarray(instruction.images[-1], dtype=np.uint8)
    else:
        raise RuntimeError(f"materialize_instruction({key!r}, goal_image_only=True) returned no frames")
    return to_policy_frame(key, frame) if policy_frame else frame


__all__ = [
    "HUMAN_POINTER_FAMILIES",
    "PROCESS_FAMILIES",
    "RESULT_FAMILIES",
    "TECHNICAL_LANGUAGE_FAMILIES",
    "goal_image_from_video",
    "materialize_goal_image",
    "ordinary_text",
    "press_cue_render_mode",
    "render_schematic_from_poses",
    "render_touch_human_hand",
    "render_touch_spatial_schematic",
    "technical_text",
]
