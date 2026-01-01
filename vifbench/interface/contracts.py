"""The public policy boundary of vif-full. No simulator imports belong in this module."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

STATE_SCHEMA = "vif_full_proprio_v1"
STATE_DIM = 24
IMAGE_SHAPE = (224, 224, 3)
FPS = 20.0
CONTROL_DT = 0.05
ACTION_DIM = 7
# Today's check in vifbench.eval.vla_client: beyond +-1.5 is invalid, inside it is clipped to +-1.
ACTION_LIMIT = 1.0
ACTION_TOLERANCE = 0.5


class PolicyOutputInvalid(ValueError):
    """A completed reply that breaks the contract: a scored fail, never an unscored rollout."""
    vif_status = "action_invalid"


@dataclass(frozen=True)
class Instruction:
    """Delivered once per rollout, before the first observation."""
    frames: np.ndarray | None
    step_budget: int
    action_contract: Mapping[str, Any] | None
    timestamps_s: np.ndarray | None = None
    fps: float = FPS
    control_dt: float = CONTROL_DT
    state_schema: str = STATE_SCHEMA
    text: str | None = None

    def __post_init__(self) -> None:
        if (self.frames is None) == (self.text is None):
            raise ValueError("an instruction carries a video clip or text, not both")
        if self.frames is not None:
            frames = np.asarray(self.frames)
            if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != IMAGE_SHAPE or not len(frames):
                raise ValueError(f"instruction clip must be uint8 [T,224,224,3], got {frames.dtype} {frames.shape}")
            frames = frames.view()
            frames.flags.writeable = False
            object.__setattr__(self, "frames", frames)
            if self.timestamps_s is None:
                object.__setattr__(self, "timestamps_s", np.arange(len(frames), dtype=np.float64) / self.fps)
        if type(self.step_budget) is not int or self.step_budget < 1:
            raise ValueError("step_budget must be a positive integer")


class Observation:
    """Pre-action public observation. The image renders on first read."""
    __slots__ = ("lazy_image", "state", "control_index", "remaining", "command_memory")

    def __init__(self, image: Any, state: Any, control_index: int, remaining: int,
                 command_memory: Mapping[str, Any] | None = None) -> None:
        state = np.array(state, dtype=np.float32, copy=True)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError(f"observation state must be finite float32[{STATE_DIM}], got {state.shape}")
        state.flags.writeable = False
        self.lazy_image, self.state = image, state
        self.control_index, self.remaining = control_index, remaining
        self.command_memory = command_memory

    @property
    def image(self) -> np.ndarray:
        image = np.asarray(self.lazy_image)
        if image.dtype != np.uint8 or image.shape != IMAGE_SHAPE:
            raise ValueError(f"front camera must be uint8 [224,224,3], got {image.dtype} {image.shape}")
        return image


@dataclass(frozen=True)
class ActionChunk:
    """Rows 0..execute-1 run, then the policy is asked again. stop_at=k runs rows before k and stops."""
    actions: np.ndarray
    execute: int
    stop_at: int | None = None

    @classmethod
    def stop_now(cls) -> "ActionChunk":
        return cls(np.zeros((1, ACTION_DIM), np.float32), execute=1, stop_at=0)


def validate_chunk(chunk: Any, max_chunk: int = 4096) -> tuple[np.ndarray, int, int | None]:
    """Return (clipped float32 rows to run, clipped value count, stop_at), or raise PolicyOutputInvalid."""
    if not isinstance(chunk, ActionChunk):
        raise PolicyOutputInvalid(f"policy.act must return an ActionChunk, got {type(chunk).__name__}")
    try:
        actions = np.asarray(chunk.actions, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PolicyOutputInvalid(f"actions are not numeric: {exc}") from exc
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or not 1 <= len(actions) <= max_chunk:
        raise PolicyOutputInvalid(f"actions must be [L,{ACTION_DIM}] with 1 <= L <= {max_chunk}, got {actions.shape}")
    if not np.isfinite(actions).all():
        raise PolicyOutputInvalid("actions must be finite")
    if np.any(np.abs(actions) > ACTION_LIMIT + ACTION_TOLERANCE):
        raise PolicyOutputInvalid(f"action value beyond +-{ACTION_LIMIT + ACTION_TOLERANCE:g}")
    if type(chunk.execute) is not int or not 1 <= chunk.execute <= len(actions):
        raise PolicyOutputInvalid(f"execute must be an integer in 1..{len(actions)}, got {chunk.execute!r}")
    stop_at = chunk.stop_at
    if stop_at is not None and (type(stop_at) is not int or not 0 <= stop_at <= chunk.execute):
        raise PolicyOutputInvalid(f"stop_at must be null or an integer in 0..{chunk.execute}, got {stop_at!r}")
    clipped = np.clip(actions, -ACTION_LIMIT, ACTION_LIMIT)
    count = int(np.count_nonzero(clipped != actions))
    last = chunk.execute if stop_at is None else stop_at
    return clipped[:last], count, stop_at


@runtime_checkable
class Policy(Protocol):
    """In-process and remote policies implement this. close is optional."""
    def reset(self, instruction: Instruction, seed: int) -> None: ...
    def act(self, obs: Observation) -> ActionChunk: ...
