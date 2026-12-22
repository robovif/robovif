"""Metadata-free diagnostic transforms over public instruction views."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from vifbench.core.instruction import Instruction


STANDARD_TRANSFORMS = (
    "no_instruction",
    "text_only",
    "video_only",
    "goal_image",
    "frame_shuffle",
    "frame_reverse",
    "mismatched",
)


def _view(instruction: Instruction | Mapping[str, Any]) -> dict[str, Any]:
    public = instruction.policy_view() if isinstance(instruction, Instruction) else instruction
    allowed = {"c", "videos", "images", "text"}
    unknown = set(public).difference(allowed)
    if unknown:
        raise ValueError(f"public instruction view has unknown keys: {sorted(unknown)}")
    return {
        "c": public.get("c"),
        "videos": [np.array(video, copy=True) for video in public.get("videos", ())],
        "images": [np.array(image, copy=True) for image in public.get("images", ())],
        "text": public.get("text"),
    }


def no_instruction(instruction: Instruction) -> tuple[dict[str, Any], bool]:
    return {"c": instruction.c, "videos": [], "images": [], "text": None}, True


def text_only(instruction: Instruction) -> tuple[dict[str, Any], bool]:
    view = _view(instruction)
    applicable = bool(view["text"])
    view["videos"] = []
    view["images"] = []
    return view, applicable


def video_only(instruction: Instruction) -> tuple[dict[str, Any], bool]:
    view = _view(instruction)
    applicable = bool(view["videos"] or view["images"])
    view["text"] = None
    return view, applicable


def goal_image(instruction: Instruction) -> tuple[dict[str, Any], bool]:
    view = _view(instruction)
    view["videos"] = [video[-1:].copy() for video in view["videos"] if len(video)]
    return view, bool(view["videos"])


def frame_shuffle(instruction: Instruction) -> tuple[dict[str, Any], bool]:
    view = _view(instruction)
    transformed: list[np.ndarray] = []
    applicable = False
    for index, video in enumerate(view["videos"]):
        if len(video) <= 1:
            transformed.append(video)
            continue
        order = np.random.default_rng(index).permutation(len(video))
        if np.array_equal(order, np.arange(len(video))):
            order = np.roll(order, 1)
        transformed.append(video[order].copy())
        applicable = True
    view["videos"] = transformed
    return view, applicable


def frame_reverse(instruction: Instruction) -> tuple[dict[str, Any], bool]:
    view = _view(instruction)
    applicable = any(len(video) > 1 for video in view["videos"])
    view["videos"] = [video[::-1].copy() for video in view["videos"]]
    return view, applicable


def mismatched(
    instruction_or_instructions: Instruction | Sequence[Instruction],
    replacement_or_i: Instruction | int,
    j: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Return another matched task's view.

    Both ``mismatched(instruction_i, instruction_j)`` and the index-oriented
    ``mismatched(instructions, i, j)`` spelling are accepted.  The first instruction (or
    index ``i``) is deliberately unused except to make the replacement
    relationship explicit at the call site.
    """

    if j is None:
        if not isinstance(instruction_or_instructions, Instruction) or not isinstance(
            replacement_or_i, Instruction
        ):
            raise TypeError("mismatched expects two instructions, or instructions plus i, j")
        replacement = replacement_or_i
    else:
        if isinstance(instruction_or_instructions, Instruction) or not isinstance(replacement_or_i, int):
            raise TypeError("index-oriented mismatched expects (instructions, i, j)")
        instructions = list(instruction_or_instructions)
        i = replacement_or_i
        if not 0 <= i < len(instructions) or not 0 <= j < len(instructions):
            raise IndexError("mismatched instruction index is out of range")
        replacement = instructions[j]
    return _view(replacement), True


def transform_instruction(
    instruction: Instruction,
    mode: str,
    *,
    replacement: Instruction | None = None,
) -> tuple[dict[str, Any], bool]:
    if mode == "mismatched":
        if replacement is None:
            raise ValueError("mismatched transform requires a replacement instruction")
        return mismatched(instruction, replacement)
    transforms = {
        "no_instruction": no_instruction,
        "text_only": text_only,
        "video_only": video_only,
        "goal_image": goal_image,
        "frame_shuffle": frame_shuffle,
        "frame_reverse": frame_reverse,
    }
    try:
        transform = transforms[mode]
    except KeyError as exc:
        raise ValueError(f"unknown diagnostic transform: {mode!r}") from exc
    return transform(instruction)


__all__ = [
    "STANDARD_TRANSFORMS",
    "goal_image",
    "frame_reverse",
    "frame_shuffle",
    "mismatched",
    "no_instruction",
    "text_only",
    "transform_instruction",
    "video_only",
]
