"""Small reference policies that use only the public policy input."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import threading

import numpy as np

from .contracts import ACTION_DIM, ActionChunk, Instruction, Observation

_TABLES: dict[Path, dict[str, np.ndarray]] = {}
_TABLES_LOCK = threading.Lock()


def _load_table(path: Path) -> dict[str, np.ndarray]:
    with _TABLES_LOCK:
        if path not in _TABLES:
            with np.load(path, allow_pickle=False) as archive:
                table = {}
                for key in archive.files:
                    actions = archive[key]
                    if re.fullmatch(r"[0-9a-f]{64}", key) is None:
                        raise ValueError(f"invalid clip sha256: {key!r}")
                    if actions.dtype != np.float32 or actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
                        raise ValueError(f"recorded actions must be float32 [N,{ACTION_DIM}]: {key}")
                    actions.flags.writeable = False
                    table[key] = actions
            _TABLES[path] = table
        return _TABLES[path]


class HoldPolicy:
    def reset(self, instruction: Instruction, seed: int) -> None:
        pass

    def act(self, obs: Observation) -> ActionChunk:
        return ActionChunk.stop_now()


class RecordedActions:
    def __init__(self, table, chunk: int = 16, execute: int = 10):
        if type(chunk) is not int or type(execute) is not int or not 1 <= execute <= chunk:
            raise ValueError("chunk and execute must be integers with 1 <= execute <= chunk")
        self.table = _load_table(Path(table).expanduser().resolve())
        self.chunk, self.execute = chunk, execute
        self.actions: np.ndarray | None = None
        self.position = 0

    def reset(self, instruction: Instruction, seed: int) -> None:
        self.actions = None
        self.position = 0
        if instruction.frames is None:
            raise ValueError("RecordedActions requires a video instruction")
        key = hashlib.sha256(instruction.frames.tobytes()).hexdigest()
        self.actions = self.table[key]

    def act(self, obs: Observation) -> ActionChunk:
        _ = obs.image
        if self.actions is None:
            raise RuntimeError("reset must precede act")
        remaining = len(self.actions) - self.position
        if not remaining:
            return ActionChunk.stop_now()
        rows = self.actions[self.position:self.position + self.chunk].copy()
        execute = min(self.execute, len(rows))
        stop_at = remaining if remaining < self.execute else None
        self.position += execute
        return ActionChunk(rows, execute, stop_at)
