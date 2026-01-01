"""The 224 x 224 frame a learned policy was trained on, from the evaluator's frame.

The evaluator renders native 640 x 512 frames (query frames and materialized video instructions). The training
episodes store 224 x 224 frames, made in one of three ways:

* ``center_crop``: a native 224 x 224 render with the same vertical field of view, i.e. the central 512 x 512 square
  resized to 224 (touch, organize, pour, coloring, block_build, train_cargo);
* ``full_frame_area``: the whole 640 x 512 frame resized to 224 x 224 with ``cv2.INTER_AREA``, aspect not kept (the
  furniture families bookcase_shelves, box_modules, desk_lamp and paper_cut, and jump_start);
* ``full_frame_box``: the whole frame resized to 224 x 224 with PIL's BOX filter, aspect not kept (wandwork).

Both Coloring basic (key ``coloring_easy``) and Coloring advanced use the unified ``center_crop`` view. Level keys
such as ``coloring_easy`` and the family's level variable (``VIF_COLORING_LEVEL``, as the coloring generator reads it)
remain accepted for lookup compatibility.

Measured on the first frame of training environments replayed through the evaluator: every family matches its
training export at 26-31 dB PSNR with its own transform and at 13-18 dB with the other one. A client that applies the
wrong transform shows the policy a different camera than the one it was trained on.
"""
from __future__ import annotations

import os

import numpy as np

CENTER_CROP = "center_crop"
FULL_FRAME_AREA = "full_frame_area"
FULL_FRAME_BOX = "full_frame_box"

TRAINING_FRAME_TRANSFORM = {
    "touch_in_order": CENTER_CROP,
    "organize": CENTER_CROP,
    "pour_manner": CENTER_CROP,
    "coloring": CENTER_CROP,
    "block_build": CENTER_CROP,
    "train_cargo": CENTER_CROP,
    # wandwork's training exports keep the full frame, resized with PIL BOX.
    "wandwork": FULL_FRAME_BOX,
    # Furniture keeps the whole 640 x 512 frame resized to 224 x 224: the central
    # square would cut the lamp shade and carried boxes out of view.
    "bookcase_shelves": FULL_FRAME_AREA,
    "box_modules": FULL_FRAME_AREA,
    "desk_lamp": FULL_FRAME_AREA,
    "paper_cut": FULL_FRAME_AREA,
    # Jump Start recordings resize the 640 x 512 frame to 224 x 224 with cv2.INTER_AREA.
    "jump_start": FULL_FRAME_AREA,
}

# (family, level) -> transform, where a level's export differs from its family's.
# Empty for v1.0 release: Coloring basic (coloring_easy) unified to center_crop.
LEVEL_FRAME_TRANSFORM: dict[tuple[str, str | None], str] = {}
LEVEL_ENVIRONMENT = {"coloring": "VIF_COLORING_LEVEL"}
LEVEL_ROWS = {"coloring_easy": ("coloring", "easy")}


def frame_level(family: str, level: str | None = None) -> tuple[str, str | None]:
    """(family, level) for the view lookup; the level falls back to the family's level variable."""
    family, row_level = LEVEL_ROWS.get(family, (family, None))
    level = level if level is not None else row_level
    if level is None and family in LEVEL_ENVIRONMENT:
        level = os.environ.get(LEVEL_ENVIRONMENT[family], "").strip().lower() or None
    return family, level


def training_frame_transform(family: str, level: str | None = None) -> str:
    family, level = frame_level(family, level)
    if (family, level) in LEVEL_FRAME_TRANSFORM:
        return LEVEL_FRAME_TRANSFORM[family, level]
    try:
        return TRAINING_FRAME_TRANSFORM[family]
    except KeyError:
        raise KeyError(f"no measured training frame transform for {family!r}") from None


def policy_frame_224(family: str, frame, level: str | None = None) -> np.ndarray:
    """Map an evaluator RGB frame (H x W x 3, uint8) to the family's (or level's) training frame."""
    import cv2
    from PIL import Image

    frame = np.ascontiguousarray(np.asarray(frame))
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("expected an H x W x 3 uint8 frame")
    height, width = frame.shape[:2]
    if (height, width) == (224, 224):
        return frame
    transform = training_frame_transform(family, level)
    if transform == FULL_FRAME_AREA:
        return cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
    if transform == FULL_FRAME_BOX:
        return np.asarray(Image.fromarray(frame).resize((224, 224), Image.Resampling.BOX))
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = Image.fromarray(frame[top:top + side, left:left + side])
    return np.asarray(square.resize((224, 224), Image.Resampling.LANCZOS))
