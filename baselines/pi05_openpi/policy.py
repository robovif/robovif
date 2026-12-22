"""robovif-eval policy that forwards to a pi0.5 server started with `pi05.py serve`.

    robovif-eval --policy baselines.pi05_openpi.policy:Pi05Policy --policy-arg server=ws://127.0.0.1:8000 execute=5 ...

Needs openpi-client in the benchmark environment (uv pip install -e <openpi>/packages/openpi-client).

The server's metadata says the condition (text / video) and how many instruction frames it was trained with; the
client samples that many uniform frames (both ends included) from the clip once per rollout.
"""
from __future__ import annotations

import numpy as np
from openpi_client import websocket_client_policy

from vifbench.interface import ActionChunk
from vifbench.interface.sampling import uniform_indices

NEUTRAL = "Do the task shown in the video instruction."


class Pi05Policy:
    def __init__(self, server: str = "ws://127.0.0.1:8000", execute: int | str = 5):
        host, port = server.removeprefix("ws://").rsplit(":", 1)
        self.client = websocket_client_policy.WebsocketClientPolicy(host=host, port=int(port))
        meta = self.client.get_server_metadata()
        self.cond, self.k, self.horizon = meta["cond"], int(meta["frames"]), int(meta["horizon"])
        self.execute = min(int(execute), self.horizon)
        self.identity = dict(meta, execute=self.execute, sampler=f"uniform({self.k}, both ends)")

    def reset(self, instruction, seed):
        if self.cond == "text":
            if instruction.text is None:
                raise ValueError("text checkpoint needs --condition text")
            self.extra = {"prompt": instruction.text}
        else:
            if instruction.frames is None:
                raise ValueError("video checkpoint needs a video instruction")
            idx = uniform_indices(len(instruction.frames), self.k)
            # the release's one neutral task sentence, as in every training episode
            self.extra = {"instr": np.ascontiguousarray(instruction.frames[idx]), "prompt": NEUTRAL}

    def act(self, obs):
        request = {"image": obs.image, "state": np.asarray(obs.state, np.float32), **self.extra}
        actions = np.asarray(self.client.infer(request)["actions"], np.float32)
        return ActionChunk(actions, execute=self.execute)

    def close(self):
        close = getattr(self.client, "close", None)
        if callable(close):
            close()
            return
        ws = getattr(self.client, "_ws", None)
        if ws is not None and callable(getattr(ws, "close", None)):
            ws.close()
