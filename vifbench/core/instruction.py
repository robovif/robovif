from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .axes import (
    c1_text,
    c2_video,
    c3_redundant,
    c4a_additive,
    c4b_disambiguating,
    c4c_corrective,
)
from .scene import canonicalize


@dataclass
class Instruction:
    videos: list[np.ndarray] = field(default_factory=list)
    images: list[np.ndarray] = field(default_factory=list)
    text: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    c: str | None = None

    def __post_init__(self) -> None:
        if self.c is not None:
            self.validate()

    def validate(self, c: str | Any | None = None) -> None:
        if hasattr(c, "c"):
            c = c.c
        c = c or self.c
        if c is None:
            raise ValueError("instruction modality c is required")
        if c not in (
            c1_text,
            c2_video,
            c3_redundant,
            c4a_additive,
            c4b_disambiguating,
            c4c_corrective,
        ):
            raise ValueError(f"unsupported instruction modality: {c!r}")
        if not isinstance(self.videos, list) or not isinstance(self.images, list):
            raise TypeError("videos and images must be lists")
        for video in self.videos:
            if not isinstance(video, np.ndarray) or video.dtype != np.uint8:
                raise TypeError("videos must be uint8 numpy arrays")
            if video.ndim != 4 or video.shape[-1] != 3:
                raise ValueError("videos must use THW3 layout")
        for image in self.images:
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                raise TypeError("images must be uint8 numpy arrays")
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError("images must use HW3 layout")
        if self.text is not None and not isinstance(self.text, str):
            raise TypeError("text must be a string or None")
        if not isinstance(self.meta, dict):
            raise TypeError("meta must be a dictionary")
        canonicalize(self.meta, "instruction.meta")
        if c == c1_text:
            if self.videos or self.images:
                raise ValueError("c1 instructions must not contain videos or images")
            if not self.text:
                raise ValueError("c1 instructions require text")
        elif c == c2_video:
            if self.text is not None:
                raise ValueError("c2 instructions must not contain text")
            if not self.videos:
                raise ValueError("c2 instructions require video")
        elif c == c4a_additive:
            if self.images:
                raise ValueError("c4a instructions use text and video, without images")
            if not self.text or not self.text.strip() or not self.videos:
                raise ValueError("c4a instructions require both text and video")
        elif c in (c3_redundant, c4b_disambiguating, c4c_corrective):
            if not self.videos or not self.text:
                raise ValueError(f"{c} instructions require both text and video")
        self.c = c

    def policy_view(self) -> dict[str, Any]:
        return {
            "c": self.c,
            "videos": self.videos,
            "images": self.images,
            "text": self.text,
        }

