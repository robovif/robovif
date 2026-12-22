"""Minimal PyTorch GPU policy adapter for RoboVIF (`vifbench.interface`).

Plug in your own `nn.Module` in `__init__` (or load a checkpoint via `--policy-arg checkpoint=...`)
and run either in-process (`robovif-eval --policy examples.adapters.minimal_pytorch_policy:MinimalPyTorchPolicy`)
or behind `examples/policy_server.py`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from vifbench.interface import ActionChunk, Instruction, Observation, uniform


class _TinyPolicyNet(nn.Module):
    """Stand-in network: pools live image + instruction frames + 24-D state into a [chunk, 7] chunk."""

    def __init__(self, chunk: int):
        super().__init__()
        self.chunk = chunk
        self.head = nn.Sequential(nn.Linear(3 + 3 + 24, 64), nn.ReLU(), nn.Linear(64, chunk * 7), nn.Tanh())

    def forward(self, image: torch.Tensor, state: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        live_rgb = image.mean(dim=(-2, -1))             # [B, 3]
        ctx_rgb = context.mean(dim=(1, -2, -1))         # [B, 3]
        return self.head(torch.cat([live_rgb, ctx_rgb, state], dim=-1)).view(-1, self.chunk, 7)


class MinimalPyTorchPolicy:
    """Contract-compliant local PyTorch GPU (with automatic CPU fallback) policy adapter."""

    def __init__(self, num_frames: int = 8, chunk: int = 16, execute: int = 8, device: str = "auto"):
        if num_frames < 1 or chunk < 1 or not 1 <= execute <= chunk:
            raise ValueError("num_frames >= 1 and 1 <= execute <= chunk required")
        self.num_frames, self.chunk, self.execute = int(num_frames), int(chunk), int(execute)
        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = torch.device(resolved)
        self.model = _TinyPolicyNet(self.chunk).to(self.device).eval()
        self.identity = {
            "name": "minimal-pytorch-policy",
            "sampler": f"uniform_with_ends:{self.num_frames}",
            "chunk": self.chunk,
            "execute": self.execute,
            "device": str(self.device),
        }
        self._context: torch.Tensor | None = None

    def reset(self, instruction: Instruction, seed: int) -> None:
        torch.manual_seed(seed)
        if instruction.frames is not None:
            frames, _ = uniform(instruction.frames, self.num_frames)  # uint8 [K, 224, 224, 3]
            ctx = torch.from_numpy(np.array(frames, dtype=np.uint8, copy=True)).permute(0, 3, 1, 2).float() / 255.0
        else:
            ctx = torch.zeros((self.num_frames, 3, 224, 224), dtype=torch.float32)
        self._context = ctx.unsqueeze(0).to(self.device)              # [1, K, 3, 224, 224]

    @torch.inference_mode()
    def act(self, obs: Observation) -> ActionChunk:
        img = torch.from_numpy(np.array(obs.image, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        state = torch.from_numpy(np.array(obs.state, dtype=np.float32, copy=True)).unsqueeze(0)
        actions = self.model(img.to(self.device), state.to(self.device), self._context)[0].cpu().numpy()
        return ActionChunk(np.clip(actions, -1.0, 1.0).astype(np.float32), execute=self.execute)
