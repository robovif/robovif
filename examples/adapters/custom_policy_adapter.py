"""Runnable adapter template wrapping an external model behind vifbench.interface.Policy.

Replace `_predict_chunk` with your own model or RPC client. Supports both video (`instruction.frames`)
and language (`instruction.text`) conditions, inspects `instruction.action_contract` for tool-channel
semantics, and works both in-process (`robovif-eval --policy ...`) and behind `examples/policy_server.py`.
"""
from __future__ import annotations

import numpy as np

from vifbench.interface import ActionChunk, Instruction, Observation, uniform


class CustomAdapterPolicy:
    """Minimal contract-compliant adapter template."""

    def __init__(self, num_frames: int = 16, chunk: int = 16, execute: int = 8):
        if num_frames < 1 or chunk < 1 or not 1 <= execute <= chunk:
            raise ValueError("num_frames >= 1 and 1 <= execute <= chunk required")
        self.num_frames = int(num_frames)
        self.chunk = int(chunk)
        self.execute = int(execute)
        self.identity = {
            "name": "custom-adapter-template",
            "sampler": f"uniform_with_ends:{self.num_frames}",
            "chunk": self.chunk,
            "execute": self.execute,
        }
        self._context = None
        self._text = None
        self._contract = None
        self._rng = np.random.default_rng(0)

    def reset(self, instruction: Instruction, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._contract = instruction.action_contract or {}
        if instruction.frames is not None:
            frames, _ = uniform(instruction.frames, self.num_frames)
            self._context = frames.astype(np.float32) / 255.0
            self._text = None
        else:
            self._context = None
            self._text = instruction.text

    def _predict_chunk(self, image: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Replace this method with your model forward pass. Returns float32 [chunk, 7]."""
        _ = (image, state, self._context, self._text)
        actions = np.zeros((self.chunk, 7), dtype=np.float32)
        aux = (self._contract or {}).get("auxiliary", {})
        if aux.get("kind") == "unused":
            actions[:, 6] = 0.0
        return actions

    def act(self, obs: Observation) -> ActionChunk:
        image = obs.image  # uint8 [224, 224, 3]
        state = obs.state  # float32 [24]
        actions = self._predict_chunk(image, state)
        return ActionChunk(np.clip(actions, -1.0, 1.0).astype(np.float32), execute=self.execute)
