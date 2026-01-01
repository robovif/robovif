"""Reference instruction samplers. Choosing frames is the policy's business (docs/interface.md)."""
from __future__ import annotations

import numpy as np


def uniform_indices(length: int, count: int = 16) -> np.ndarray:
    """count indices including both end frames: the selection of the ICRT and pi0.5 baselines."""
    if length < 1 or count < 1:
        raise ValueError("positive clip length and frame count required")
    return np.rint(np.linspace(0, length - 1, count)).astype(int)


def uniform(frames: np.ndarray, count: int = 16) -> tuple[np.ndarray, np.ndarray]:
    indices = uniform_indices(len(frames), count)
    return np.asarray(frames)[indices], indices


def all_frames(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(frames), np.arange(len(frames))
