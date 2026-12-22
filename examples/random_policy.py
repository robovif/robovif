"""An instruction-blind random policy: the smallest thing `robovif-eval` can evaluate.

It never looks at the video instruction or the camera. Each decision draws a chunk of small random end-effector
moves around the starting position and a random tool command, from a generator seeded by the rollout seed, so a
rollout is reproducible. Its expected success rate is near zero; it exists to exercise the harness.

    robovif-eval --policy examples.random_policy:RandomPolicy --policy-arg scale=0.005 ...
"""
from __future__ import annotations

import numpy as np

from vifbench.interface import ActionChunk, Instruction, Observation


class RandomPolicy:
    """Small random moves around the starting hand position, and a random tool command per chunk.

    A row moves the end-effector setpoint by a translation in metres and a rotation vector in radians per 0.05 s
    control. A plain random walk lets the setpoint drift until the controller has to jump to catch up, and a control
    that moves the hand more than 0.05 m is physically invalid (the rollout then ends as a fail). So each row adds noise
    of at most `scale` metres to a pull of `pull` times the distance back to where the setpoint was at the first
    decision. The policy never reads the instruction or the image.
    """

    def __init__(self, scale: float = 0.005, pull: float = 0.1, chunk: int = 10):
        if not 0 <= scale <= 0.05 or not 0 <= pull <= 1 or chunk < 1:
            raise ValueError("scale must be in [0, 0.05], pull in [0, 1] and chunk positive")
        self.scale, self.pull, self.chunk = float(scale), float(pull), int(chunk)
        self.identity = {"name": f"random-{self.scale:g}", "scale": self.scale, "pull": self.pull,
                         "chunk": self.chunk, "reads_instruction": False}
        self.rng = np.random.default_rng(0)
        self.anchor = None

    def reset(self, instruction: Instruction, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.anchor = None

    def act(self, obs: Observation) -> ActionChunk:
        target = np.asarray(obs.state[16:19], dtype=np.float64)  # the controller's current setpoint position
        if self.anchor is None:
            self.anchor = target.copy()
        rows = np.zeros((self.chunk, 7), np.float32)
        for row in rows:
            step = self.pull * (self.anchor - target) + self.rng.uniform(-self.scale, self.scale, 3)
            row[:3] = step
            target = target + step
        rows[:, 6] = self.rng.choice([-1.0, 1.0])
        return ActionChunk(rows, execute=self.chunk)


class StillPolicy:
    """Stops at once: the rollout holds still for the whole budget. A lower bound on what any policy can do."""

    identity = {"name": "still", "reads_instruction": False}

    def reset(self, instruction: Instruction, seed: int) -> None:
        pass

    def act(self, obs: Observation) -> ActionChunk:
        return ActionChunk.stop_now()
